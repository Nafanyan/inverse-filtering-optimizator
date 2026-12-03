@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Сборка ИФК-сигнал.exe (x64, Windows 10 и новее).
rem Берётся x64 Python: сначала %LOCALAPPDATA%\restore-py311 (если есть),
rem иначе python из PATH. На ARM-компьютере python из PATH даст ARM64-exe,
rem который не запустится на обычных x64-компьютерах.

set "PYEXE=%LOCALAPPDATA%\restore-py311\tools\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"

echo === Установка зависимостей ===
"%PYEXE%" -m pip install -q --no-warn-script-location -r requirements.txt pyinstaller pytest || goto :err
echo === Тесты ===
"%PYEXE%" -m pytest -q -p no:cacheprovider tests || goto :err
echo === Сборка exe ===
"%PYEXE%" -m PyInstaller --noconfirm --clean --onefile --windowed --name "ИФК-сигнал" ^
  --distpath build\dist --workpath build\work --specpath build ^
  --exclude-module tkinter --exclude-module PyQt5 --exclude-module PyQt6 ^
  --exclude-module PySide2 ^
  --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtQml ^
  --exclude-module PySide6.QtQuick --exclude-module PySide6.Qt3DCore ^
  --exclude-module PySide6.QtMultimedia --exclude-module PySide6.QtPdf ^
  main.py || goto :err
copy /y "build\dist\ИФК-сигнал.exe" "ИФК-сигнал.exe" >nul || goto :err
echo === Готово: ИФК-сигнал.exe ===
goto :eof

:err
echo === ОШИБКА СБОРКИ ===
exit /b 1
