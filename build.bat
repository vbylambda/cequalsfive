@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d %~dp0
if "%EXT%"=="" set EXT=ext
if not exist out mkdir out
set O=%EXT%\oidn\oidn-2.3.3.x64.windows
cl /nologo /std:c++17 /EHsc /MD /O2 /Ob3 /arch:AVX512 /fp:fast /W0 /I%EXT%\embree\include /I%O%\include src\render.cpp /Fe:out\render.exe /Fo:out\ /link /LIBPATH:%EXT%\embree\lib /LIBPATH:%O%\lib embree4.lib OpenImageDenoise.lib tbb12.lib
