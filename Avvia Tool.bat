@echo off
setlocal
cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"

where py >nul 2>nul
if %errorlevel%==0 (
    set "PY_LAUNCHER=py -3"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python 3 non trovato. Installa Python 3 e riprova.
        echo https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set "PY_LAUNCHER=python"
)

:: Verifica se l'ambiente virtuale esistente e' valido ed eseguibile
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" -c "import sys" >nul 2>nul
    if errorlevel 1 (
        echo Ambiente virtuale non valido o interprete base modificato.
        echo Ricreo l'ambiente virtuale...
        rmdir /s /q "%VENV_DIR%" 2>nul
    )
)

if not exist "%PYTHON_EXE%" (
    echo Creo l'ambiente virtuale del tool...
    %PY_LAUNCHER% -m venv --system-site-packages "%VENV_DIR%"
    if errorlevel 1 goto :error
    if exist "%APPDATA%\Python\Python311\site-packages" (
        echo %APPDATA%\Python\Python311\site-packages > "%VENV_DIR%\Lib\site-packages\user_site.pth"
    )
)

if not exist "%VENV_DIR%\Lib\site-packages\user_site.pth" (
    if exist "%APPDATA%\Python\Python311\site-packages" (
        echo %APPDATA%\Python\Python311\site-packages > "%VENV_DIR%\Lib\site-packages\user_site.pth"
    )
)

if not defined MPLCONFIGDIR (
    set "MPLCONFIGDIR=%TEMP%\mpl_agy"
)

if not exist "%VENV_DIR%\requirements-installed" (
    echo Controllo e installo le dipendenze...
    "%PYTHON_EXE%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 goto :error
    type nul > "%VENV_DIR%\requirements-installed"
)

echo Avvio Distix...
"%PYTHON_EXE%" "%~dp0main.py" %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Avvio non riuscito. Controlla il messaggio di errore qui sopra.
pause
exit /b 1
