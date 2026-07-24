#!/usr/bin/env python3
"""Drop-папка -> Gemini-транскрипция в два шага.

Структура (всё относительно корня проекта, где лежит этот скрипт):
    drop/                       — сюда кидаются аудиофайлы
    transcriptions/<имя>/       — рабочая папка на каждый файл
        speakers.md             — шаблон: участники + языки (заполнить вручную)
        orig/                   — оригинальный файл
        chunks/                 — куски по <=30 минут
        transcribe/             — результаты транскрипции (по куску)
    transcriptions/state.json   — состояние процесса по папкам

Шаг 1 (забор): файл из drop/ -> папка, нарезка на куски, шаблон speakers.md.
После этого скрипт ОСТАНАВЛИВАЕТСЯ — надо заполнить speakers.md.

Шаг 2 (следующий запуск): папки со статусом awaiting_speakers и заполненным
speakers.md транскрибируются кусок за куском (таймкоды сквозные), статус -> done.

Использование:
    python gemini_drop_transcribe.py [--model ...] [--chunk-minutes 30] [--key ...]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone

from gemini_transcribe import read_key, upload, transcribe, render_md

ROOT = os.path.dirname(os.path.abspath(__file__))
DROP_DIR = os.path.join(ROOT, "drop")
WORK_DIR = os.path.join(ROOT, "transcriptions")
STATE_PATH = os.path.join(WORK_DIR, "state.json")

AUDIO_EXT = {".mp3", ".m4a", ".wav", ".aac", ".ogg", ".flac", ".opus", ".wma"}
# 30 мин — лимит Gemini UI, но реальный потолок ниже: на 30-минутном куске
# thinking у gemini-3.1-pro съедает весь общий бюджет 65536 (thinking+ответ)
# и транскрипт обрывается по MAX_TOKENS. 15 минут проверено-безопасно,
# 20 минут — выбранный компромисс (при MAX_TOKENS уменьшить --chunk-minutes).
DEFAULT_CHUNK_MINUTES = 20

SPEAKERS_TEMPLATE = """# {name}

Заполните списки и перезапустите скрипт (`just run`).

## Участники
<!-- по одному на строку: - Имя (роль) -->
-
-

## Языки
<!-- напр.: - русский -->
-
"""


# ---------- состояние ----------

def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state):
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ---------- ffmpeg ----------

def ffprobe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"[ffprobe] ошибка на {path}:\n{out.stderr}")
    return float(out.stdout.strip())


def split_audio(src, chunks_dir, chunk_seconds):
    """Режет src в chunks_dir на куски по chunk_seconds без перекодирования."""
    duration = ffprobe_duration(src)
    base, ext = os.path.splitext(os.path.basename(src))
    if duration <= chunk_seconds:
        dst = os.path.join(chunks_dir, f"{base}.part00{ext}")
        shutil.copy2(src, dst)
        print(f"[split] {duration/60:.1f} мин <= {chunk_seconds/60:.0f} мин — один кусок")
        return 1

    pattern = os.path.join(chunks_dir, f"{base}.part%02d{ext}")
    print(f"[split] {duration/60:.1f} мин -> куски по {chunk_seconds/60:.0f} мин ...",
          flush=True)
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
         "-f", "segment", "-segment_time", str(chunk_seconds),
         "-c", "copy", pattern],
        capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"[ffmpeg] ошибка нарезки:\n{res.stderr}")
    n = len(list_chunks(chunks_dir))
    print(f"[split] кусков: {n}")
    return n


def list_chunks(chunks_dir):
    return sorted(
        os.path.join(chunks_dir, f) for f in os.listdir(chunks_dir)
        if os.path.splitext(f)[1].lower() in AUDIO_EXT)


# ---------- speakers.md ----------

def parse_speakers_md(path):
    """-> (speakers_str | None, languages_str | None)"""
    speakers, languages = [], []
    section = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("#"):
                low = s.lower()
                if "участник" in low or "speaker" in low:
                    section = "spk"
                elif "язык" in low or "language" in low:
                    section = "lang"
                else:
                    section = None
            elif s.startswith("-") and section:
                val = s.lstrip("-").strip()
                if val and not val.startswith("<!--"):
                    (speakers if section == "spk" else languages).append(val)
    return (", ".join(speakers) or None,
            ", ".join(languages) or None)


# ---------- шаг 1: забор из drop ----------

def intake(state, chunk_seconds):
    files = sorted(
        os.path.join(DROP_DIR, f) for f in os.listdir(DROP_DIR)
        if os.path.isfile(os.path.join(DROP_DIR, f))
        and os.path.splitext(f)[1].lower() in AUDIO_EXT)
    taken = 0
    for src in files:
        name = os.path.splitext(os.path.basename(src))[0]
        folder = os.path.join(WORK_DIR, name)
        if name in state or os.path.exists(folder):
            print(f"[drop] {name}: папка уже существует — пропускаю "
                  f"(переименуйте файл)", file=sys.stderr)
            continue

        print(f"\n=== забор: {os.path.basename(src)} ===")
        orig_dir = os.path.join(folder, "orig")
        chunks_dir = os.path.join(folder, "chunks")
        out_dir = os.path.join(folder, "transcribe")
        for d in (orig_dir, chunks_dir, out_dir):
            os.makedirs(d)

        moved = os.path.join(orig_dir, os.path.basename(src))
        shutil.move(src, moved)
        n = split_audio(moved, chunks_dir, chunk_seconds)

        speakers_md = os.path.join(folder, "speakers.md")
        with open(speakers_md, "w", encoding="utf-8") as f:
            f.write(SPEAKERS_TEMPLATE.format(name=name))

        state[name] = {"status": "awaiting_speakers", "chunks": n,
                       "created": now_iso()}
        save_state(state)
        taken += 1
        print(f"[drop] {name}: куски готовы, заполните {speakers_md}")
    return taken


# ---------- шаг 2: транскрипция готовых папок ----------

def transcribe_chunk(chunk, key, models, speakers, languages):
    """Лестница попыток (файл загружается один раз):
    основная модель @ temp=0 -> она же @ temp=0.7 (разбивает петлю thinking
    на сложном аудио: наложение разговоров, шум) -> запасные модели.

    Возвращает (метка_успешной_попытки, raw, parsed)."""
    file_uri, ctype = upload(chunk, key)
    attempts = [(models[0], 0), (models[0], 0.7)]
    attempts += [(m, 0) for m in models[1:]]
    last_err = None
    for m, temp in attempts:
        label = m if not temp else f"{m} (temp={temp})"
        try:
            raw, parsed = transcribe(file_uri, ctype, key, m,
                                     speakers=speakers, languages=languages,
                                     temperature=temp)
            return label, raw, parsed
        except SystemExit as e:
            print(f"[fallback] {label} не справилась: {e}", file=sys.stderr)
            last_err = e
    raise SystemExit(f"все попытки не справились: {last_err}")


def transcribe_folder(name, entry, key, models):
    folder = os.path.join(WORK_DIR, name)
    speakers, languages = parse_speakers_md(os.path.join(folder, "speakers.md"))
    if not speakers:
        print(f"[skip] {name}: speakers.md не заполнен")
        return False

    chunks = list_chunks(os.path.join(folder, "chunks"))
    if not chunks:
        raise SystemExit(f"[error] {name}: в chunks/ нет аудио")
    out_dir = os.path.join(folder, "transcribe")

    print(f"\n=== транскрипция: {name} ({len(chunks)} кусков) ===")
    print(f"[info] участники: {speakers}")
    print(f"[info] языки: {languages or 'не указаны'}")

    used_models = set()
    offset = 0.0
    for i, chunk in enumerate(chunks, 1):
        stem = os.path.splitext(os.path.basename(chunk))[0]
        md_path = os.path.join(out_dir, f"{stem}.transcript.md")
        json_path = os.path.join(out_dir, f"{stem}.transcript.json")
        chunk_offset = round(offset)
        offset += ffprobe_duration(chunk)  # офсет следующего — по факту

        if os.path.exists(md_path):
            print(f"[{i}/{len(chunks)}] {stem}: уже есть, пропускаю")
            continue

        print(f"\n[{i}/{len(chunks)}] {stem} "
              f"(офсет {chunk_offset//60:02d}:{chunk_offset%60:02d})")
        used, raw, parsed = transcribe_chunk(chunk, key, models,
                                             speakers, languages)
        used_models.add(used)
        segments = parsed.get("segments", [])
        if not segments:
            raise SystemExit(f"[error] {stem}: пустой результат")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"model": used, "source_chunk": os.path.basename(chunk),
                       "offset_seconds": chunk_offset, "speakers": speakers,
                       "languages": languages, "raw_response": raw,
                       "segments": segments}, f, ensure_ascii=False, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(render_md(os.path.basename(chunk), used, segments,
                              offset_seconds=chunk_offset))
        print(f"[out] {md_path}")

    entry["status"] = "done"
    entry["transcribed_at"] = now_iso()
    entry["model"] = ", ".join(sorted(used_models)) or models[0]
    print(f"[done] {name}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--fallback", default="gemini-3.6-flash",
                    help="запасные модели через запятую — используются, если "
                         "основная зациклилась в thinking (MAX_TOKENS); "
                         "пустая строка отключает фолбэк")
    ap.add_argument("--chunk-minutes", type=float, default=DEFAULT_CHUNK_MINUTES,
                    help="длина куска в минутах (по умолчанию 20)")
    ap.add_argument("--key", default=os.path.join(ROOT, "gemini.key"))
    args = ap.parse_args()
    models = [args.model] + [m.strip() for m in args.fallback.split(",") if m.strip()]

    os.makedirs(DROP_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    state = load_state()

    # Шаг 2: сперва дотранскрибировать папки с заполненными спикерами
    pending = {n: e for n, e in state.items()
               if e.get("status") == "awaiting_speakers"}
    done_any = False
    if pending:
        key = read_key(args.key)
        for name, entry in pending.items():
            try:
                if transcribe_folder(name, entry, key, models):
                    save_state(state)
                    done_any = True
            except SystemExit as e:
                # одна упавшая папка не должна блокировать остальные
                print(f"\n[fail] {name}: {e}\n", file=sys.stderr)

    # Шаг 1: забрать новые файлы из drop (после — остановка)
    taken = intake(state, int(args.chunk_minutes * 60))

    if not done_any and not taken and not pending:
        print("[idle] drop/ пуст, необработанных папок нет")
    elif taken:
        print(f"\n[stop] забрано файлов: {taken}. "
              "Заполните speakers.md и перезапустите (just run).")


if __name__ == "__main__":
    main()
