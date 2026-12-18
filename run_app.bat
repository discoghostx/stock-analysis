@echo off
REM Stock Analysis Platform - local launcher
REM เปิด http://localhost:8501 ; ถ้า port ถูกใช้ ให้เปลี่ยน PORT เป็น 8504
setlocal
cd /d "%~dp0"
set "PORT=8501"

REM ใช้ interpreter ที่มี streamlit ติดตั้งอยู่ (generic — ไม่ผูก path เครื่องใดเครื่องหนึ่ง)
where python >nul 2>nul && (set "PY=python") || (set "PY=py")

echo Starting Stock Analysis Platform on http://localhost:%PORT% ...
start "" "http://localhost:%PORT%"
"%PY%" -m streamlit run "src\app.py" --server.headless true --server.port %PORT%
echo.
echo Server stopped. Press any key to close.
pause >nul
