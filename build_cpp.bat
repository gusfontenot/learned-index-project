@echo off
setlocal

set VCVARS="C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"

if not exist %VCVARS% (
    echo Error: Visual Studio vcvars64.bat not found at %VCVARS%
    exit /b 1
)

call %VCVARS%

if not exist build mkdir build

echo Compiling C++ baseline benchmark harness...
cl /nologo /O2 /std:c++17 /EHsc /W3 /I cpp\include cpp\src\benchmark_baselines.cpp /Fe:build\benchmark_baselines.exe

if %ERRORLEVEL% equ 0 (
    echo Compilation successful: build\benchmark_baselines.exe
) else (
    echo Compilation failed with code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)
