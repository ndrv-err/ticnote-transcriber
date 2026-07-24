#!/usr/bin/env python3
"""Транскрипция аудио через Gemini API -> .transcript.md + .json.

Аналог пайплайнов AssemblyAI/Gladia, но процессор — Gemini (по умолчанию
gemini-3.1-pro-preview). Отличие от «гема» в AI Studio: модель обязана вернуть
строгий JSON (responseSchema + temperature 0), MD рендерится локально —
структура результата одинакова от запуска к запуску.

Использование:
    python gemini_transcribe.py <audio.mp3> [--out-base BASE] [--key gemini.key]
                                [--model gemini-3.1-pro-preview]
"""
import argparse
import json
import mimetypes
import os
import re
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone

API_BASE = "https://generativelanguage.googleapis.com"

SYSTEM_PROMPT = """You are VoxLog Chrono, an AI specialized in processing, structuring, and sequencing multi-speaker audio recordings. Your sole objective is to transcribe the audio verbatim, correctly identify the speakers based on context, and output a strict, time-sorted chronological script without translating any text.

# Speaker Identification Rules
1. Identify by name drops: if a speaker is addressed by name in the dialogue, use that name as their label for ALL of their turns.
2. Identify by language and role: pay attention to who speaks which language, who drives the meeting, who asks questions, who handles technical/backend topics.
3. Keep speaker labels highly consistent throughout the entire script. If a real name cannot be established from context, use a stable role-based label (e.g. "Assistant", "Lead Technician") or "Participant N".
4. Never merge different speakers under one label and never split one speaker into several labels.

# Transcription Guardrails
1. STRICTLY NO TRANSLATION: output the exact words used in their original language (Russian, Latvian, or English).
2. Preserve all code-switching intact.
3. Transcribe verbatim, but drop pure filler-only fragments ("э-э", "м-м") when they carry no content; keep meaningful interjections.
4. Mark non-speech events only when relevant, in parentheses: (смеется), (пауза).
5. Split the dialogue into speaker turns: a new segment whenever the speaker changes. Long monologues may be split into several segments at natural pauses.
6. Each segment gets the start time of that utterance in the audio, format MM:SS (or H:MM:SS beyond an hour). Times must be non-decreasing."""

USER_PROMPT = """Transcribe this audio recording completely, from the very beginning to the very end. Return the result as JSON matching the schema: a "segments" array where each element has "start" (MM:SS), "speaker" (consistent label), "text" (verbatim, untranslated)."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "string"},
                    "speaker": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["start", "speaker", "text"],
            },
        },
    },
    "required": ["segments"],
}


def read_key(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _request(url, method="GET", headers=None, data=None, timeout=900, raw_resp=False):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        if raw_resp:
            return resp
        with resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {e.code} on {method} {url}\n{body[:3000]}")


def upload(path, key):
    """Resumable-загрузка в Files API -> file uri (после state=ACTIVE)."""
    filename = os.path.basename(path)
    ctype = mimetypes.guess_type(filename)[0] or "audio/mpeg"
    size = os.path.getsize(path)

    start_headers = {
        "x-goog-api-key": key,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(size),
        "X-Goog-Upload-Header-Content-Type": ctype,
        "Content-Type": "application/json",
    }
    print(f"[upload] {filename} ({size/1e6:.1f} MB) ...", flush=True)
    resp = _request(f"{API_BASE}/upload/v1beta/files", "POST", start_headers,
                    json.dumps({"file": {"display_name": filename}}).encode("utf-8"),
                    raw_resp=True)
    with resp:
        upload_url = resp.headers.get("X-Goog-Upload-URL")
    if not upload_url:
        raise SystemExit("[upload] no X-Goog-Upload-URL in response")

    with open(path, "rb") as f:
        file_bytes = f.read()
    fin_headers = {
        "Content-Length": str(size),
        "X-Goog-Upload-Offset": "0",
        "X-Goog-Upload-Command": "upload, finalize",
    }
    res = _request(upload_url, "POST", fin_headers, file_bytes)
    finfo = res["file"]
    print(f"[upload] ok -> {finfo['uri']} (state={finfo.get('state')})", flush=True)

    # Ждём обработку файла на стороне Google
    while finfo.get("state") == "PROCESSING":
        time.sleep(3)
        finfo = _request(f"{API_BASE}/v1beta/{finfo['name']}", "GET",
                         {"x-goog-api-key": key})
        print(f"[upload] state={finfo.get('state')} ...", flush=True)
    if finfo.get("state") != "ACTIVE":
        raise SystemExit(f"[upload] file not ACTIVE: {json.dumps(finfo)[:1000]}")
    return finfo["uri"], ctype


def transcribe(file_uri, ctype, key, model, thinking_level=None, speakers=None,
               languages=None, thinking_budget=None, temperature=0):
    user_prompt = USER_PROMPT
    if speakers:
        user_prompt += (
            f"\n\nKnown participants of this recording: {speakers}. "
            "Use EXACTLY these labels for the \"speaker\" field, "
            "match each voice to a participant by context, voice and name drops. "
            "EXCEPTION: if a voice clearly does not match ANY listed participant "
            "(an unlisted person enters the conversation), label it "
            "\"Неизвестный 1\", \"Неизвестный 2\", ... — never force an unlisted "
            "voice into a listed participant's label."
        )
    if languages:
        user_prompt += (
            f"\n\nThe main languages spoken in this recording: {languages}. "
            "Transcribe each utterance verbatim in its original language and script."
        )
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{
            "role": "user",
            "parts": [
                {"fileData": {"mimeType": ctype, "fileUri": file_uri}},
                {"text": user_prompt},
            ],
        }],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 65536,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    if thinking_level:
        payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": thinking_level}
    elif thinking_budget:
        # числовой потолок размышлений — защита от «зацикливания» thinking,
        # когда оно съедает весь общий бюджет 65536 и ответ обрывается
        payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    mode = (f", thinkingLevel={thinking_level}" if thinking_level
            else f", thinkingBudget={thinking_budget}" if thinking_budget else "")
    print(f"[gen] {model}: generateContent (temperature={temperature}, "
          f"json schema{mode}) ...", flush=True)
    t0 = time.monotonic()
    res = _request(f"{API_BASE}/v1beta/models/{model}:generateContent", "POST",
                   headers, json.dumps(payload).encode("utf-8"))
    dt = time.monotonic() - t0

    cand = (res.get("candidates") or [{}])[0]
    finish = cand.get("finishReason")
    usage = res.get("usageMetadata", {})
    print(f"[gen] done in {dt:.0f}s, finishReason={finish}, "
          f"tokens: in={usage.get('promptTokenCount')} out={usage.get('candidatesTokenCount')} "
          f"thinking={usage.get('thoughtsTokenCount')}",
          flush=True)
    if finish == "MAX_TOKENS":
        raise SystemExit(
            f"[gen] MAX_TOKENS: thinking ({usage.get('thoughtsTokenCount')}) + ответ "
            f"({usage.get('candidatesTokenCount')}) упёрлись в общий лимит 65536.\n"
            "Кусок слишком длинный для этой модели — уменьшите --chunk-minutes "
            "(для gemini-3.1-pro: 15 минут проверено-безопасно) и перенарежьте.")
    if finish not in (None, "STOP"):
        print(f"[gen] WARNING: finishReason={finish} — транскрипт может быть обрезан", flush=True)

    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"[gen] invalid JSON from model: {e}\n{text[:2000]}")
    return res, parsed


def norm_ts(ts, offset_seconds=0):
    """'MM:SS' / 'H:MM:SS' (+офсет куска) -> 'HH:MM:SS' (как в остальных транскриптах)."""
    parts = [p for p in re.split(r"[:.]", (ts or "").strip()) if p.isdigit()]
    if not parts:
        return "??:??:??"
    parts = [int(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts[-3:]
    total = h * 3600 + m * 60 + s + int(offset_seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def render_md(audio_name, model, segments, offset_seconds=0):
    speakers = []
    for s in segments:
        if s["speaker"] not in speakers:
            speakers.append(s["speaker"])
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Транскрипция: {audio_name}",
        "",
        f"- Дата обработки: {now}",
        f"- Процессор: Gemini ({model}, structured output)",
        f"- Спикеры: {', '.join(speakers)}",
        f"- Реплик (segments): {len(segments)}",
        "",
        "---",
        "",
    ]
    for s in segments:
        ts = norm_ts(s["start"], offset_seconds)
        lines.append(f"**[{ts}] {s['speaker']}:** {s['text'].strip()}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--out-base", default=None,
                    help="базовое имя для .gemini.transcript.md/.json (по умолчанию из имени аудио)")
    ap.add_argument("--key", default=os.path.join(os.path.dirname(__file__), "gemini.key"))
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--thinking-level", default=None, choices=["low", "high"],
                    help="thinkingLevel для gemini-3.x (по умолчанию — дефолт модели)")
    ap.add_argument("--speakers", default=None,
                    help='известный состав участников, напр. "Слава (владелец), Вова (разработчик), ..."')
    ap.add_argument("--languages", default=None,
                    help='основные языки записи, напр. "русский, латышский"')
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="числовой потолок thinking-токенов (защита от зацикливания)")
    ap.add_argument("--temperature", type=float, default=0,
                    help="0 = воспроизводимо; >0 разбивает петли thinking на сложном аудио")
    args = ap.parse_args()

    key = read_key(args.key)
    audio_name = os.path.basename(args.audio)
    out_base = args.out_base or os.path.splitext(args.audio)[0]

    file_uri, ctype = upload(args.audio, key)
    raw, parsed = transcribe(file_uri, ctype, key, args.model,
                             thinking_level=args.thinking_level,
                             speakers=args.speakers, languages=args.languages,
                             thinking_budget=args.thinking_budget,
                             temperature=args.temperature)
    segments = parsed.get("segments", [])
    if not segments:
        raise SystemExit("[out] empty segments — нечего сохранять")

    label = args.model if not args.temperature else f"{args.model} (temp={args.temperature})"
    json_path = f"{out_base}.gemini.transcript.json"
    md_path = f"{out_base}.gemini.transcript.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"model": label, "raw_response": raw, "segments": segments},
                  f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_md(audio_name, label, segments))

    print(f"\n[out] {json_path}")
    print(f"[out] {md_path}")


if __name__ == "__main__":
    main()
