@echo off
cd /d "%~dp0"

REM ==== Prefer the standard launcher (log window + auto-dock, same as double-clicking the exe) ====
if exist "%~dp0CathayOCR ÂúÎÄ°æ.exe" (
    start "" "%~dp0CathayOCR ÂúÎÄ°æ.exe" %*
    exit /b 0
)

REM ==== Fallback: run the UI directly with the portable Python ====
set "PY=%CD%\portapython\python.exe"
if not exist "%PY%" (
    echo [ERROR] Portable Python not found: %PY%
    pause
    exit /b 1
)
start "" "%PY%" -u "%CD%\CathayOCR-MANCHU\umi_ocr_pdf_processor_ui.py" %*
exit /b 0
