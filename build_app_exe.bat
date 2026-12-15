@echo off
REM Builds the Squirrel Scanner app and its installer:
REM   dist\SquirrelScanner-Setup-<version>.exe   (the one file to share)
REM   dist\SquirrelScanner\SquirrelScanner.exe     (the app itself, for testing)
REM Needs Python 3.12 (64-bit) from python.org.
setlocal
cd /d "%~dp0"
REM Raise this each time you share a new build, so installs update cleanly.
set APPVERSION=1.1.0

echo.
echo === 1/5  Checking Python 3.12 ===
py -3.12 --version || (echo Python 3.12 not found. Install it from python.org first. & pause & exit /b 1)

echo.
echo === 2/5  Making a clean build environment (.venv-app) ===
if not exist .venv-app py -3.12 -m venv .venv-app
call .venv-app\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-app.txt pyinstaller || (echo Installing packages failed. & pause & exit /b 1)

echo.
echo === 3/5  Checking the app starts ===
if not exist models\*.onnx echo NOTE: no .onnx in the models folder. The app will ask for a model in Settings.
for %%f in (models\*.onnx models\*.zip) do echo Bundling model: %%f
python -c "import app.server, onnxruntime, cv2, webview; print('App code OK, ONNX Runtime', onnxruntime.__version__)" || (echo The app code failed to load. & pause & exit /b 1)

echo.
echo === 4/5  Building the .exe (a few minutes) ===
pyinstaller squirrel_scanner_app.spec --noconfirm --clean || (echo Build failed. & pause & exit /b 1)

echo.
echo === 5/5  Making the installer ===
REM Finds Inno Setup 7 or 6, installed for everyone or just for you.
set "ISCC="
for %%v in (7 6) do for %%d in ("%ProgramFiles%" "%ProgramFiles(x86)%" "%LOCALAPPDATA%\Programs") do (
  if not defined ISCC if exist "%%~d\Inno Setup %%v\ISCC.exe" set "ISCC=%%~d\Inno Setup %%v\ISCC.exe"
)
if not defined ISCC for /f "delims=" %%p in ('where ISCC.exe 2^>nul') do if not defined ISCC set "ISCC=%%p"
if not defined ISCC (
  echo Inno Setup isn't installed, so no installer was made.
  echo Get it free from https://jrsoftware.org/isdl.php , then run this file again.
  echo The app itself is ready in dist\SquirrelScanner\
  pause & exit /b 0
)
echo Using %ISCC%
"%ISCC%" /DAppVersion=%APPVERSION% installer\SquirrelScanner.iss || (echo Making the installer failed. & pause & exit /b 1)

echo.
echo Done.
echo   Share this one file:  dist\SquirrelScanner-Setup-%APPVERSION%.exe
echo   (the app on its own is in dist\SquirrelScanner\ if you want to test it first)
pause
