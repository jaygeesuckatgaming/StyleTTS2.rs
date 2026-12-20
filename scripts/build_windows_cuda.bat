@echo off
rem Build styletts2-rs with CUDA on Windows.
rem nvcc needs cl.exe from a Visual Studio installation it supports in PATH.
rem CUDA 12.x supports VS 2017-2022; newer VS versions (e.g. VS 18) need VS 2022
rem (or NVCC_PREPEND_FLAGS=-allow-unsupported-compiler, at your own risk).
setlocal
set "VS_DIR="
for %%D in (
  "C:\Program Files\Microsoft Visual Studio\2022\Community"
  "C:\Program Files\Microsoft Visual Studio\2022\Professional"
  "C:\Program Files\Microsoft Visual Studio\2022\Enterprise"
  "C:\Program Files\Microsoft Visual Studio\2022\BuildTools"
  "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
) do (
  if not defined VS_DIR if exist "%%~D\VC\Auxiliary\Build\vcvars64.bat" set "VS_DIR=%%~D"
)
if not defined VS_DIR (
  echo Could not find a Visual Studio 2022 installation with C++ build tools.
  exit /b 1
)
call "%VS_DIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
if not defined LIBCLANG_PATH set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"
cd /d "%~dp0.."
cargo build --release -p styletts2-cli %*
