@echo off
REM Build the Aegis Mark 3 portable .exe (requires: pyinstaller in the project venv)
cd /d "C:\Users\conta\Documents\DayToDayProjects\Portable Artificial Employee Mark 3\aegis"
.venv\Scripts\python.exe -m PyInstaller --noconfirm --onefile --windowed gui_entry.py
echo BUILD_DONE
