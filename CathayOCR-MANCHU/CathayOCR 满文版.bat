@echo off
title CathayOCR бЗндв╗╟Ф v1.0 (Manchu Edition)
cd /d "%~dp0"
start "" "..\portapython\python.exe" -u "umi_ocr_pdf_processor_ui.py" %*
exit /b 0
