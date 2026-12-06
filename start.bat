@echo off
rem z-image-consumer: the web UI on Windows, by double-click.
rem Starts the local server and opens the page (http://127.0.0.1:7860, reachable only
rem from this computer). Close this window to stop it. Arguments are passed on, for
rem example from a shortcut or a terminal: start.bat --port 7861
setlocal
rem pushd, not cd: it also works from a network folder (it maps a drive letter).
pushd "%~dp0" || goto :failed
if not exist pyproject.toml (
    echo The program's files are not beside start.bat. Extract the whole folder first, then run it from there.
    goto :failed
)
set PYTHONIOENCODING=utf-8
title z-image-consumer

where uv >nul 2>nul
if errorlevel 1 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo uv is not installed: run install.bat first.
        goto :failed
    )
)
if not exist models\Z-Image-Turbo\CONVERSION.json (
    echo The weights are not there: run install.bat first.
    goto :failed
)
if not exist profile.json (
    echo This computer has not been measured yet: run install.bat first.
    goto :failed
)

echo Starting z-image-consumer. The page opens in the browser; close this window to stop.
echo.
uv run python -m zimage_consumer serve --open %*
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
pause
exit /b 1
