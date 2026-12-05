@echo off
setlocal
cd /d "%~dp0"
if not "%~1"=="" goto console
where pythonw.exe >nul 2>nul
if errorlevel 1 goto console
start "" pythonw.exe "%~dp0desktop\hsrl_live.py"
exit /b %errorlevel%
:console
where python.exe >nul 2>nul
if not errorlevel 1 goto python
py.exe -3 "%~dp0desktop\hsrl_live.py" %*
goto done
:python
python.exe "%~dp0desktop\hsrl_live.py" %*
:done
set "HSRL_LIVE_STATUS=%errorlevel%"
if not "%HSRL_LIVE_STATUS%"=="0" pause
exit /b %HSRL_LIVE_STATUS%
