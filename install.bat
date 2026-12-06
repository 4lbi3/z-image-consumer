@echo off
rem z-image-consumer: installation on Windows, by double-click.
rem The steps of the README's Installation section: uv, the Python environment, the check
rem of this computer, the weights (about 33 GB), the measure of this computer, and
rem optionally the FP8 weights. Run it again at any time: what is done is kept, an
rem interrupted download resumes.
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
echo === 1/5  uv (installs Python and the packages)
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
echo === 2/5  Python environment (about 5.5 GB the first time)
uv sync
if errorlevel 1 goto :failed

echo.
echo === 3/5  Can this computer run it?
uv run python -m zimage_consumer check
if errorlevel 1 (
    echo Stopped before the download: see the problems above.
    goto :failed
)

echo.
echo === 4/5  Weights: about 33 GB from Hugging Face, checked and converted
echo If it stops, run install.bat again: what is complete is kept.
uv run python tools/fetch_weights.py models/Z-Image-Turbo --skip-check
if errorlevel 1 goto :failed

echo.
echo === 5/5  Measure this computer (about two minutes)
if exist profile.json (
    echo profile.json is there already. To measure again, delete it and run install.bat.
) else (
    uv run python tools/calibrate.py models/Z-Image-Turbo profile.json
    if errorlevel 1 goto :failed
)

echo.
if exist models\Z-Image-Turbo-fp8\transformer\CONVERSION_FP8.json if exist models\Z-Image-Turbo-fp8\text_encoder\CONVERSION_FP8.json goto :done
echo Optional: FP8 weights for the performance mode (10 GB more on disk).
echo The exact mode does not need them.
choice /c YN /m "Convert the FP8 weights now"
if errorlevel 2 goto :done
if not exist models\Z-Image-Turbo-fp8\transformer\CONVERSION_FP8.json (
    uv run python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component transformer
    if errorlevel 1 goto :failed
)
if not exist models\Z-Image-Turbo-fp8\text_encoder\CONVERSION_FP8.json (
    uv run python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component text_encoder
    if errorlevel 1 goto :failed
)

:done
echo.
echo Installation complete. Start the program with start.bat.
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
