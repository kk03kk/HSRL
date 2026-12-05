@echo off
setlocal
cd /d "%~dp0"
where python.exe >nul 2>nul
if not errorlevel 1 goto run_python
where py.exe >nul 2>nul
if not errorlevel 1 goto run_py
echo HSRL Play requires Python 3.10 or newer with Tk.
pause
exit /b 1

:run_python
python.exe "%~dp0hsrl_play.py" %*
set "HSRL_PLAY_STATUS=%errorlevel%"
goto done

:run_py
py.exe -3 "%~dp0hsrl_play.py" %*
set "HSRL_PLAY_STATUS=%errorlevel%"

:done
if not "%HSRL_PLAY_STATUS%"=="0" pause
exit /b %HSRL_PLAY_STATUS%
