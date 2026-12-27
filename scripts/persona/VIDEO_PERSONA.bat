@echo off
rem Dai video di una persona al video 4D: trascina qui sopra la cartella della ripresa.
rem   VIDEO_PERSONA.bat <cartella> [--veloce] [--come altra_ripresa] [--da passo]
setlocal
if "%~1"=="" ( echo Serve la cartella della ripresa & pause & exit /b 1 )
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if "%MISTER_VENV%"=="" set "MISTER_VENV=%ROOT%\.venv"
if not exist "%MISTER_VENV%\Scripts\python.exe" ( echo Non trovo Python in %MISTER_VENV% & exit /b 1 )
set "PYTHONUTF8=1"
"%MISTER_VENV%\Scripts\python.exe" "%~dp0persona.py" %*
exit /b %errorlevel%
