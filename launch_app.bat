@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"
set "PORT=8501"
set "URL=http://localhost:8501"
set "STREAMLIT_EXE="
set "PYTHON_EXE="
set "USE_PY_LAUNCHER=0"

REM ------------------------------------------------------------
REM 1) If port 8501 is already listening, reuse it and open app
REM ------------------------------------------------------------
netstat -ano | findstr :8501 | findstr LISTENING >nul 2>&1
if not errorlevel 1 (
    echo Stock Analysis App is already running on %URL%
    start "" "%URL%"
    exit /b 0
)

REM ------------------------------------------------------------
REM 2) Locate a working streamlit.exe or Python + streamlit
REM    (Never rely on the Windows Store python.exe alias)
REM ------------------------------------------------------------
call :find_streamlit
if defined STREAMLIT_EXE goto :launch_streamlit

call :find_python
if defined PYTHON_EXE goto :launch_python

call :find_py_launcher
if "%USE_PY_LAUNCHER%"=="1" goto :launch_py

echo [ERROR] Could not find a working Python/Streamlit installation.
echo Checked .venv, venv, LocalAppData Python, miniconda3, anaconda3,
echo C:\Python*, LocalAppData\hermes tools, and the py launcher.
pause
exit /b 1

:launch_streamlit
echo Starting Stock Analysis Server on %URL% ...
start "Stock Analysis Server" /min cmd /c ""%STREAMLIT_EXE%" run src/app.py --server.port 8501 --server.headless true"
goto :wait_ready

:launch_python
echo Starting Stock Analysis Server on %URL% ...
start "Stock Analysis Server" /min cmd /c ""%PYTHON_EXE%" -m streamlit run src/app.py --server.port 8501 --server.headless true"
goto :wait_ready

:launch_py
echo Starting Stock Analysis Server on %URL% ...
start "Stock Analysis Server" /min cmd /c "py -m streamlit run src/app.py --server.port 8501 --server.headless true"
goto :wait_ready

REM ------------------------------------------------------------
REM 3) Poll http://localhost:8501 until ready, then open browser
REM ------------------------------------------------------------
:wait_ready
set /a WAIT_COUNT=0
:wait_loop
set "CURL_EXE=%SystemRoot%\System32\curl.exe"
if not exist "%CURL_EXE%" set "CURL_EXE=curl.exe"
"%CURL_EXE%" -s -o NUL --max-time 2 "%URL%/" >nul 2>&1
if not errorlevel 1 goto :open_browser
set /a WAIT_COUNT+=1
if %WAIT_COUNT% GEQ 60 (
    echo [ERROR] Timed out waiting for %URL%
    exit /b 1
)
ping -n 2 127.0.0.1 >nul
goto :wait_loop

:open_browser
echo Stock Analysis Server is ready: %URL%
start "" "%URL%"
exit /b 0

REM ============================================================
REM Subroutines: candidate discovery
REM ============================================================
:find_streamlit
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" --version >nul 2>&1
    if not errorlevel 1 (
        set "STREAMLIT_EXE=%CD%\.venv\Scripts\streamlit.exe"
        exit /b 0
    )
)
if exist "venv\Scripts\streamlit.exe" (
    "venv\Scripts\streamlit.exe" --version >nul 2>&1
    if not errorlevel 1 (
        set "STREAMLIT_EXE=%CD%\venv\Scripts\streamlit.exe"
        exit /b 0
    )
)
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python*") do (
    if exist "%%~D\Scripts\streamlit.exe" (
        "%%~D\Scripts\streamlit.exe" --version >nul 2>&1
        if not errorlevel 1 (
            set "STREAMLIT_EXE=%%~D\Scripts\streamlit.exe"
            exit /b 0
        )
    )
)
for /d %%D in ("%LOCALAPPDATA%\Python\*") do (
    if exist "%%~D\Scripts\streamlit.exe" (
        "%%~D\Scripts\streamlit.exe" --version >nul 2>&1
        if not errorlevel 1 (
            set "STREAMLIT_EXE=%%~D\Scripts\streamlit.exe"
            exit /b 0
        )
    )
)
for /d %%D in ("%USERPROFILE%\miniconda3\envs\*") do (
    if exist "%%~D\Scripts\streamlit.exe" (
        "%%~D\Scripts\streamlit.exe" --version >nul 2>&1
        if not errorlevel 1 (
            set "STREAMLIT_EXE=%%~D\Scripts\streamlit.exe"
            exit /b 0
        )
    )
)
if exist "%USERPROFILE%\miniconda3\Scripts\streamlit.exe" (
    "%USERPROFILE%\miniconda3\Scripts\streamlit.exe" --version >nul 2>&1
    if not errorlevel 1 (
        set "STREAMLIT_EXE=%USERPROFILE%\miniconda3\Scripts\streamlit.exe"
        exit /b 0
    )
)
for /d %%D in ("%USERPROFILE%\anaconda3\envs\*") do (
    if exist "%%~D\Scripts\streamlit.exe" (
        "%%~D\Scripts\streamlit.exe" --version >nul 2>&1
        if not errorlevel 1 (
            set "STREAMLIT_EXE=%%~D\Scripts\streamlit.exe"
            exit /b 0
        )
    )
)
if exist "%USERPROFILE%\anaconda3\Scripts\streamlit.exe" (
    "%USERPROFILE%\anaconda3\Scripts\streamlit.exe" --version >nul 2>&1
    if not errorlevel 1 (
        set "STREAMLIT_EXE=%USERPROFILE%\anaconda3\Scripts\streamlit.exe"
        exit /b 0
    )
)
for /d %%D in ("C:\Python*") do (
    if exist "%%~D\Scripts\streamlit.exe" (
        "%%~D\Scripts\streamlit.exe" --version >nul 2>&1
        if not errorlevel 1 (
            set "STREAMLIT_EXE=%%~D\Scripts\streamlit.exe"
            exit /b 0
        )
    )
)
for /d %%D in ("%LOCALAPPDATA%\hermes\tools\python-*") do (
    if exist "%%~D\Scripts\streamlit.exe" (
        "%%~D\Scripts\streamlit.exe" --version >nul 2>&1
        if not errorlevel 1 (
            set "STREAMLIT_EXE=%%~D\Scripts\streamlit.exe"
            exit /b 0
        )
    )
)
exit /b 0

:find_python
if exist "%CD%\.venv\Scripts\python.exe" (
    "%CD%\.venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
        exit /b 0
    )
)
if exist "%CD%\venv\Scripts\python.exe" (
    "%CD%\venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=%CD%\venv\Scripts\python.exe"
        exit /b 0
    )
)
if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
    "%LOCALAPPDATA%\Python\bin\python.exe" -c "import streamlit" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
        exit /b 0
    )
)
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=%%~D\python.exe"
            exit /b 0
        )
    )
)
for /d %%D in ("%LOCALAPPDATA%\Python\*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=%%~D\python.exe"
            exit /b 0
        )
    )
)
if exist "%USERPROFILE%\miniconda3\python.exe" (
    "%USERPROFILE%\miniconda3\python.exe" -c "import streamlit" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=%USERPROFILE%\miniconda3\python.exe"
        exit /b 0
    )
)
for /d %%D in ("%USERPROFILE%\miniconda3\envs\*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=%%~D\python.exe"
            exit /b 0
        )
    )
)
if exist "%USERPROFILE%\anaconda3\python.exe" (
    "%USERPROFILE%\anaconda3\python.exe" -c "import streamlit" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=%USERPROFILE%\anaconda3\python.exe"
        exit /b 0
    )
)
for /d %%D in ("%USERPROFILE%\anaconda3\envs\*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=%%~D\python.exe"
            exit /b 0
        )
    )
)
for /d %%D in ("C:\Python*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=%%~D\python.exe"
            exit /b 0
        )
    )
)
for /d %%D in ("%LOCALAPPDATA%\hermes\tools\python-*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=%%~D\python.exe"
            exit /b 0
        )
    )
)
exit /b 0

:find_py_launcher
where py >nul 2>&1
if errorlevel 1 exit /b 0
py -m streamlit --version >nul 2>&1
if errorlevel 1 exit /b 0
set "USE_PY_LAUNCHER=1"
exit /b 0
