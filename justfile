set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# по умолчанию — полный цикл
default: run

# транскрибировать готовые папки (speakers.md заполнен), затем забрать новое из drop/
run model="gemini-3.1-pro-preview":
    python "{{justfile_directory()}}/gemini_drop_transcribe.py" --model {{model}}

# то же на дешёвой модели
run-flash:
    python "{{justfile_directory()}}/gemini_drop_transcribe.py" --model gemini-3.6-flash

# состояние процесса по папкам
status:
    Get-Content "{{justfile_directory()}}/transcriptions/state.json" -ErrorAction SilentlyContinue
