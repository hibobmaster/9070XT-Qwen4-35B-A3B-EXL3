@echo off
setlocal

REM === Qwen4-HIP engine - benchmark ===
REM Measures MTP speculative decoding throughput (tok/s).
REM ASCII-only on purpose: cmd.exe reads .bat as GBK, UTF-8 Chinese breaks it.

set "ROOT=E:\AI\9070XT-Qwen4-35B-A3B-EXL3"
set "MODEL=E:\AI\Models\Qwen4-35B-A3B-EXL3-v3-16GB"
set "PATH=%ROOT%\build;D:\ROCm\10.1.0\bin;%PATH%"

set "QWEN4_ENGRAM_RAM=sync"

echo ============================================
echo  Qwen4-HIP benchmark on RX 9070 XT
echo  Model: %MODEL%
echo ============================================
echo.

if not exist "%MODEL%\model-00001-of-00002.safetensors" goto MISSING
if not exist "%MODEL%\model-00002-of-00002.safetensors" goto MISSING
if not exist "%MODEL%\ngram_embedding.safetensors" goto MISSING
if not exist "%MODEL%\tokenizer.json" goto MISSING

"%ROOT%\build\qwen4_server.exe" ^
  --load-weights ^
  --model-dir "%MODEL%" ^
  --no-vision ^
  --benchmark ^
  --ctx 327680

echo.
echo [done] exit code = %ERRORLEVEL%
endlocal
pause
exit /b

:MISSING
echo [ERROR] Weights not complete. Need these files in the model dir:
echo   model-00001-of-00002.safetensors
echo   model-00002-of-00002.safetensors
echo   ngram_embedding.safetensors
echo   tokenizer.json
echo Current dir: %MODEL%
endlocal
pause
exit /b 1
