@echo off
rem builds test_transit.exe from the code of src\llama-moe-cache.cpp (CPU only); optional argument: a mutant name of extract.py, builds test_transit_<mutant>.exe
rem /EHs and not /EHsc: the fake device functions are extern "C" and throw to inject failures, /EHsc would assume they never throw and the catch blocks would not run
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set HERE=%~dp0
set SRC=%HERE%..\..
set OUT=%~1
if "%OUT%"=="" set OUT=%HERE%out
if not exist "%OUT%" mkdir "%OUT%"
set MUT=%~2
python -I "%HERE%extract.py" "%SRC%\src\llama-moe-cache.cpp" "%OUT%" %MUT%
if errorlevel 1 exit /b 1
set EXE=test_transit.exe
if not "%MUT%"=="" set EXE=test_transit_%MUT%.exe
cl /nologo /std:c++17 /EHs /O2 /Zi /I "%OUT%" /I "%HERE%." /I "%SRC%\src" /I "%SRC%\ggml\include" "%HERE%test_transit.cpp" /Fe:"%OUT%\%EXE%" /Fo:"%OUT%\\" /Fd:"%OUT%\\"
