@echo off
cd /d "%~dp0"
rem Any edition of Visual Studio 2017 or newer with the C++ tools; the usual Build Tools folder if the search finds none.
set "VSDIR=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
pushd "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer" 2>nul && (
  for /f "usebackq delims=" %%i in (`.\vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do set "VSDIR=%%i"
  popd
)
if not exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" echo Visual Studio with the C++ tools was not found.& exit /b 1
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat"
cd /d "%~dp0"
if "%EXT%"=="" set EXT=ext
if not exist out mkdir out
set O=%EXT%\oidn\oidn-2.3.3.x64.windows
cl /nologo /std:c++17 /EHsc /MD /O2 /Ob3 /arch:AVX512 /fp:fast /W0 /I%EXT%\embree\include /I%O%\include src\render.cpp /Fe:out\render.exe /Fo:out\ /link /LIBPATH:%EXT%\embree\lib /LIBPATH:%O%\lib embree4.lib OpenImageDenoise.lib tbb12.lib
