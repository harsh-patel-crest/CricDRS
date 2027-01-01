@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%" || exit /b 1

set "PS_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%PS_EXE%" (
    for %%I in (powershell.exe) do set "PS_EXE=%%~$PATH:I"
)
if not defined PS_EXE (
    echo [ERROR] Windows PowerShell was not found.
    if not defined NO_PAUSE pause
    exit /b 1
)

"%PS_EXE%" -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%bootstrap_batch.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [DONE] Finished with exit code 0.
) else (
    echo [FAILED] Exited with code %EXIT_CODE%.
)
if "%~1"=="" if not defined NO_PAUSE pause
exit /b %EXIT_CODE%
