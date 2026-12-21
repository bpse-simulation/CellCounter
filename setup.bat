@echo off
rem ============================================================
rem  CellCounter setup
rem  Double-click to prepare a Python environment for CellCounter.
rem  If a working environment (cellpose + PySide6) already exists,
rem  nothing is installed or changed.
rem    setup.bat              normal setup
rem    setup.bat check        show which Python CellCounter.bat uses
rem    setup.bat use PATH     use this Python (writes python_path.txt)
rem    setup.bat repair       rebuild .venv only (asks first)
rem  The work is done by tools\setup_env.py (messages in Japanese).
rem ============================================================
setlocal
chcp 65001 >nul
set "HERE=%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PY="

rem Any Python 3 can run the setup script. Prefer ones CellCounter.bat also uses.
call :try "%HERE%.venv\Scripts\python.exe"
if not defined PY call :try "%USERPROFILE%\miniconda3\envs\cellpose\python.exe"
if not defined PY call :try "%USERPROFILE%\anaconda3\envs\cellpose\python.exe"
if not defined PY call :try "%LOCALAPPDATA%\miniconda3\envs\cellpose\python.exe"
if not defined PY call :try "%ProgramData%\miniconda3\envs\cellpose\python.exe"
if not defined PY call :trycmd py -3
if not defined PY call :trycmd python
if not defined PY call :try "%USERPROFILE%\miniconda3\python.exe"
if not defined PY call :try "%USERPROFILE%\anaconda3\python.exe"

if not defined PY goto nopython

%PY% "%HERE%tools\setup_env.py" %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%

:try
if exist "%~1" set PY="%~1"
exit /b 0

:trycmd
where %1 >nul 2>nul || exit /b 0
for /f "delims=" %%p in ('where %1') do (echo %%p | find /i "WindowsApps" >nul && exit /b 0)
%* -c "import sys" >nul 2>nul && set "PY=%*"
exit /b 0

:nopython
echo.
echo Python が見つかりません。
echo python.org から Python 3.12 を入れてください（インストール時に「py launcher」も入れる）。
echo   https://www.python.org/downloads/windows/
echo そのあと、もう一度 setup.bat をダブルクリックしてください。
echo.
pause
exit /b 1
