@echo off
rem Starts the viewer in WSL and the camera sender in Windows, then opens the page.
rem   start_demo.bat                      depth viewer, camera 0
rem   start_demo.bat map                  depth viewer with the map (needs camera.yaml)
rem   start_demo.bat map --source 1       everything after the mode goes to camera_sender.py
rem Extra viewer flags:  set VIEWER_ARGS=--record   before calling this file.
setlocal
cd /d "%~dp0"
if not defined ENVS set "ENVS=..\..\envs"
if not defined DISTRO set "DISTRO=Ubuntu-22.04"
set "ENVS_WSL=%ENVS:\=/%"
set "SENDER_PY=%ENVS%\win_cam\Scripts\python.exe"

set "SCRIPT=live_depth_viewer.py"
set "SETUP=true"
if /i "%~1"=="map" (
    set "SCRIPT=live_map.py"
    set "SETUP=source %ENVS_WSL%/mono_eval/env.sh"
    shift
) else if /i "%~1"=="depth" shift

set "SENDER_ARGS="
:collect
if "%~1"=="" goto start
set SENDER_ARGS=%SENDER_ARGS% "%~1"
shift
goto collect

:start
if not exist "%SENDER_PY%" (
    echo Not found: %SENDER_PY%
    echo Set ENVS to the folder that holds win_cam, mono_eval and mono_eval_depth.
    pause
    exit /b 1
)
start "viewer" wsl -d %DISTRO% --cd "%CD%" -- bash -c "%SETUP%; %ENVS_WSL%/mono_eval_depth/bin/python %SCRIPT% %VIEWER_ARGS%; echo; read -p 'viewer stopped, press Enter'"
start "camera sender" cmd /k ""%SENDER_PY%" camera_sender.py%SENDER_ARGS%"

echo Waiting for the viewer. The first start after a reboot can take two minutes.
set /a TRIES=0
:wait
curl -s -o nul --max-time 2 http://localhost:8250/status && goto ready
set /a TRIES+=1
if %TRIES% geq 120 (
    echo The viewer did not start. Look at its window for the error.
    pause
    exit /b 1
)
ping -n 3 127.0.0.1 >nul
goto wait
:ready
start "" http://localhost:8250
