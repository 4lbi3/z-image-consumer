@echo off
rem z-image-consumer: installation on Windows, by double-click.
rem The program and its page only: uv, the Python environment, the check of this GPU.
rem The models are downloaded from the page, per mode (docs/models.md), and this computer
rem is measured there after the first download. Run it again at any time.
setlocal
rem pushd, not cd: it also works from a network folder (it maps a drive letter).
pushd "%~dp0" || goto :failed
if not exist pyproject.toml (
    echo The program's files are not beside install.bat. Extract the whole folder first, then run it from there.
    goto :failed
)
set PYTHONIOENCODING=utf-8
title z-image-consumer - installation

echo.
echo === 1/3  uv (installs Python and the packages)
call :find_uv
if errorlevel 1 (
    echo uv is not installed. It will be installed from https://astral.sh/uv
    choice /c YN /m "Install uv now"
    if errorlevel 2 goto :failed
    powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    call :find_uv
    if errorlevel 1 (
        echo uv was not found after its installation. Open a new window and run install.bat again.
        goto :failed
    )
)

echo.
echo === 2/3  Python environment (about 5.5 GB the first time)
rem --inexact keeps Triton, which the page installs for ConvRot outside the lock (docs/models.md).
uv sync --inexact
if errorlevel 1 goto :failed

echo.
echo === 3/3  Can this GPU run it?
uv run python -m zimage_consumer check --no-disk
if errorlevel 1 (
    echo Stopped: see the problems above.
    goto :failed
)

echo.
echo Installation complete. Start the program with start.bat, then download the models
echo of the mode you want from its Models panel (the page opens on it the first time).
pause
exit /b 0

:failed
echo.
echo Installation stopped. Read the messages above, then run install.bat again.
pause
exit /b 1

:find_uv
where uv >nul 2>nul && exit /b 0
if exist "%USERPROFILE%\.local\bin\uv.exe" (
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    exit /b 0
)
exit /b 1
