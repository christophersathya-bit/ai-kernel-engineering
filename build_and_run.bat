@echo off
rem Windows: compile and run every CUDA example. Needs the CUDA Toolkit and Visual Studio (C++).
setlocal
where cl >nul 2>nul
if errorlevel 1 for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath`) do call "%%i\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0cuda"
if not exist ..\bin mkdir ..\bin
for %%f in (*.cu) do (
  echo.
  echo === %%~nf
  nvcc -O2 -std=c++17 -o ..\bin\%%~nf.exe %%f -lcublas && ..\bin\%%~nf.exe
)
