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
rem  If no usable Python (3.10-3.13) exists, asks, then gets Python 3.12 with uv.
rem  uv is used only for that. Packages are installed with pip.
rem  Keep this file ASCII only: cmd can misread lines with Japanese text.
rem  Japanese messages are in tools\setup_text.
rem ============================================================
setlocal
chcp 65001 >nul
set "HERE=%~dp0"
set "PYTHONIOENCODING=utf-8"
set "TEXT=%HERE%tools\setup_text"
set "PY="
set "UV="
set "UVTRIED="
set "NOINSTALL="
set "YES="
call :args %*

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

:run
%PY% "%HERE%tools\setup_env.py" %*
set "RC=%ERRORLEVEL%"
rem 3 = setup_env.py found no Python 3.10-3.13 to build .venv with
if "%RC%"=="3" goto nopython
echo.
pause
exit /b %RC%

rem check / use / --dry-run must not install anything
:args
if "%~1"=="" exit /b 0
if /i "%~1"=="check" set "NOINSTALL=1"
if /i "%~1"=="use" set "NOINSTALL=1"
if /i "%~1"=="--dry-run" set "NOINSTALL=1"
if /i "%~1"=="--yes" set "YES=1"
shift
goto args

:try
if exist "%~1" set PY="%~1"
exit /b 0

:trycmd
where %1 >nul 2>nul || exit /b 0
for /f "delims=" %%p in ('where %1') do (echo %%p | find /i "WindowsApps" >nul && exit /b 0)
%* -c "import sys" >nul 2>nul && set "PY=%*"
exit /b 0

rem ---- no usable Python: get Python 3.12 with uv ----------------
:nopython
type "%TEXT%\no_python.txt"
if defined NOINSTALL goto guide
if defined UVTRIED goto guide
set "UVTRIED=1"
call :finduv
type "%TEXT%\offer_uv.txt"
if defined YES goto getpython
set "ANS="
set /p "ANS=[Y/N] "
if /i "%ANS%"=="y" goto getpython
if /i "%ANS%"=="yes" goto getpython
goto guide

:getpython
if defined UV goto havuv
echo.
echo Installing uv ...
rem Official installer. Do not touch PATH; :finduv looks in the install folder.
set "UV_INSTALL_DIR=%USERPROFILE%\.local\bin"
set "UV_NO_MODIFY_PATH=1"
powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
call :finduv
if not defined UV goto uvfailed

:havuv
echo.
echo Preparing Python 3.12 ...
"%UV%" python install 3.12 --no-bin --no-registry
if errorlevel 1 goto uvfailed
set "PY="
for /f "usebackq delims=" %%p in (`"%UV%" python find 3.12 --managed-python --system --no-project`) do set PY="%%p"
if not defined PY goto uvfailed
echo.
goto run

:finduv
set "UV="
for /f "delims=" %%p in ('where uv.exe 2^>nul') do if not defined UV set "UV=%%p"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
exit /b 0

:uvfailed
type "%TEXT%\uv_failed.txt"

:guide
type "%TEXT%\manual_python.txt"
echo.
pause
exit /b 1
