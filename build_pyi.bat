@echo off
REM Run the PyInstaller build in background and log output
cd /d "C:\Users\conta\Documents\DayToDayProjects\Portable Artificial Employee Mark 3\aegis"
start /B "" ".venv\Scripts\python.exe" -m PyInstaller --noconfirm --onefile --windowed gui_entry.py > "build_pyi.log" 2>&1
echo LAUNCHED
exit /b 0
