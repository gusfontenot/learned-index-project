@echo off
setlocal

set VCVARS="C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"

if not exist %VCVARS% (
    echo Error: Visual Studio vcvars64.bat not found at %VCVARS%
    exit /b 1
)

call %VCVARS%

if not exist build mkdir build

set CLFLAGS=/nologo /O2 /std:c++17 /EHsc /W3 /fp:precise /I cpp\include

for %%T in (benchmark_baselines benchmark_rmi test_rmi) do (
    echo Compiling %%T...
    cl %CLFLAGS% cpp\src\%%T.cpp /Fo:build\ /Fe:build\%%T.exe
    if errorlevel 1 (
        echo Compilation of %%T failed
        exit /b 1
    )
)

echo Build successful: build\benchmark_baselines.exe, build\benchmark_rmi.exe, build\test_rmi.exe
