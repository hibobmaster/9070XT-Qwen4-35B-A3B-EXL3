@echo off
setlocal

REM === Qwen4-HIP engine - OpenAI-compatible HTTP server ===
REM Listens on 127.0.0.1:8080, OpenAI/Anthropic compatible API.
REM First start loads ~12 GiB weights + ~9.8 GiB Engram table (takes a while).
REM ASCII-only on purpose: cmd.exe reads .bat as GBK, UTF-8 Chinese breaks it.

set "ROOT=E:\AI\9070XT-Qwen4-35B-A3B-EXL3"
set "MODEL=E:\AI\Models\Qwen4-35B-A3B-EXL3-v3-16GB"
set "PATH=%ROOT%\build;D:\ROCm\10.1.0\bin;%PATH%"

REM Engram table resident in RAM for lowest latency.
REM If you run low on RAM, change sync -> s3fifo (NVMe cache fallback).
set "QWEN4_ENGRAM_RAM=sync"

REM --- API key: clients must send  Authorization: Bearer <key>  ---
REM Change the value below to whatever you like.
set "QWEN4_SESSION_KEY=dockylf"

echo ============================================
echo  Qwen4-HIP HTTP server on RX 9070 XT
echo  Model: %MODEL%
echo  Endpoint: http://127.0.0.1:8080/v1/chat/completions
echo  API key: %QWEN4_SESSION_KEY%
echo  Header:  Authorization: Bearer %QWEN4_SESSION_KEY%
echo ============================================
echo.

if not exist "%MODEL%\model-00001-of-00002.safetensors" goto MISSING
if not exist "%MODEL%\model-00002-of-00002.safetensors" goto MISSING
if not exist "%MODEL%\ngram_embedding.safetensors" goto MISSING
if not exist "%MODEL%\tokenizer.json" goto MISSING

"%ROOT%\build\qwen4_server.exe" ^
  --load-weights ^
  --model-dir "%MODEL%" ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --ctx 1048576 ^
  --max-output-tokens 65536 ^
  --effort high ^
  --kvmem ^
  --kv-int8 ^
  --open-stats

echo.
echo [server exited] code = %ERRORLEVEL%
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
