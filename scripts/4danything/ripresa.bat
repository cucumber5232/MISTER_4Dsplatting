@echo off
rem Ricostruzione di una ripresa con l'aiuto di 4DAnything (docs\4DANYTHING.md).
rem   ripresa.bat <cartella sessione> <camera di verifica> <fase> [quanti fotogrammi]
rem Fasi:
rem   1 = maschere, geometria, training SENZA prior (il termine di paragone), clip per 4DAnything
rem   2 = 4DAnything in WSL, poi training CON prior e misura
rem Legge work\take01 e work\calibration.json della sessione e scrive in <sessione>\4danything.
rem Si puo' rilanciare: i passi finiti vengono saltati.
setlocal
set "ROOT=%~dp0..\..\"
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "S=%~f1"
set "HOLD=%~2"
set "FASE=%~3"
set "QUANTI=%~4"
if "%FASE%"=="" ( echo Uso: ripresa.bat ^<sessione^> ^<camera di verifica^> ^<1 o 2^> [fotogrammi] & exit /b 1 )
if "%MISTER_VENV%"=="" set "MISTER_VENV=%ROOT%.venv"
if not exist "%MISTER_VENV%\Scripts\python.exe" ( echo Non trovo Python in %MISTER_VENV% & exit /b 1 )
set "PYTHONPATH=%ROOT%src"
set "PYTHONUNBUFFERED=1"
set "PYTHONUTF8=1"
rem altra distribuzione o altro utente: set "WSL_A4D=wsl -d Ubuntu-24.04 -u root"
if "%WSL_A4D%"=="" set "WSL_A4D=wsl"
set "OUT=%S%\4danything"
set "NOME=intera"
set "TAGLIO="
if not "%QUANTI%"=="" ( set "NOME=prova%QUANTI%" & set "TAGLIO=--max-frames %QUANTI%" )
set "D=%OUT%\%NOME%"
if not exist "%D%" mkdir "%D%"
set "LOG=%D%\registro.txt"
set "FATTI=%D%\fatti"
if not exist "%FATTI%" mkdir "%FATTI%"
set "COMUNI=--holdout %HOLD% --config "%ROOT%configs\default.yaml" --set "learn_camera_colors=true""
if "%FASE%"=="2" goto fase2

rem SAM 2 ha bisogno di due librerie in piu': stanno in un ambiente loro, che vede quello esistente
rem senza modificarlo.
set "VSAM=%ROOT%.venv-sam2"
if not exist "%VSAM%\pronto" (
  echo Preparo SAM 2 ...
  "%MISTER_VENV%\Scripts\python.exe" -m venv "%VSAM%" || exit /b 1
  > "%VSAM%\Lib\site-packages\mister4d_ambiente.pth" echo %MISTER_VENV%\Lib\site-packages
  "%VSAM%\Scripts\python.exe" -m pip install torchvision==0.19.1 --no-deps --index-url https://download.pytorch.org/whl/cu124 >> "%LOG%" 2>&1 || goto errore
  "%VSAM%\Scripts\python.exe" -m pip install "transformers>=4.56,<5" pillow >> "%LOG%" 2>&1 || goto errore
  echo ok> "%VSAM%\pronto"
)
set "PY=%MISTER_VENV%\Scripts\python.exe"
call :passo prepara   prepare "%S%\work\take01" --calibration "%S%\work\calibration.json" --empty "%S%\work\empty" --out "%D%\data" --downscale 2 %TAGLIO% || exit /b 1
set "PY=%VSAM%\Scripts\python.exe"
call :passo maschere  masks "%D%\data" --sam2 || exit /b 1
set "PY=%MISTER_VENV%\Scripts\python.exe"
call :passo geometria init "%D%\data" --exclude %HOLD% --min-views 2 --body-radius 0.3 || exit /b 1
call :passo senza     train "%D%\data" --out "%D%\senza_prior" %COMUNI% || exit /b 1
call :passo senza_eval eval "%D%\senza_prior" || exit /b 1
call :passo senza_video render "%D%\senza_prior" --out "%D%\senza_prior\orbita.mp4" || exit /b 1
call :passo clip      prior export "%D%\data" --exclude %HOLD% || exit /b 1
echo.
echo Fase 1 finita. Controlla %D%\data\masks_preview.jpg prima della fase 2.
exit /b 0

:fase2
set "PY=%MISTER_VENV%\Scripts\python.exe"
if not exist "%FATTI%\clip" ( echo Prima va fatta la fase 1. & exit /b 1 )
if not exist "%FATTI%\modello" (
  echo [%time%] 4DAnything ...
  for /f "usebackq delims=" %%P in (`%WSL_A4D% wslpath -a "%ROOT:\=/%scripts/4danything/esegui.sh"`) do set "SH=%%P"
  for /f "usebackq delims=" %%P in (`%WSL_A4D% wslpath -a "%D:\=/%/data"`) do set "LDATA=%%P"
  call :modello || exit /b 1
)
call :passo importa   prior import "%D%\data" || exit /b 1
call :passo con       train "%D%\data" --out "%D%\con_prior" --prior %COMUNI% || exit /b 1
call :passo con_eval  eval "%D%\con_prior" || exit /b 1
call :passo con_video render "%D%\con_prior" --out "%D%\con_prior\orbita.mp4" || exit /b 1
call :passo player    export "%D%\con_prior" --format web --out "%D%\player" || exit /b 1
echo.
echo Finito. Player: %D%\player\index.html
echo Confronto: senza_prior\eval\summary.md e con_prior\eval\summary.md in %D%
exit /b 0

:modello
%WSL_A4D% bash "%SH%" "%LDATA%"
if not "%errorlevel%"=="0" ( echo ERRORE in 4DAnything, vedi sopra & exit /b 1 )
echo ok> "%FATTI%\modello"
exit /b 0

:passo
set "CHI=%~1"
if exist "%FATTI%\%CHI%" ( echo [gia' fatto] %CHI% & exit /b 0 )
set "ARGS="
:raccogli
shift
if "%~1"=="" goto esegui
set ARGS=%ARGS% %1
goto raccogli
:esegui
echo [%time%] %CHI% ...
echo ---- %CHI% %date% %time% :%ARGS% >> "%LOG%"
"%PY%" -c "import sys;from mister4d.cli import main;sys.exit(main())" %ARGS% >> "%LOG%" 2>&1
rem non "if errorlevel 1": un crash di Python da un codice negativo e passerebbe per buono
if not "%errorlevel%"=="0" goto errore
echo ok> "%FATTI%\%CHI%"
exit /b 0

:errore
echo ERRORE. Dettagli in %LOG%
exit /b 1
