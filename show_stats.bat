@echo off
setlocal

REM === Qwen4-HIP server stats viewer ===
REM Reads GET /health and GET /v1/metrics with the API key.
REM Must match the QWEN4_SESSION_KEY set in run_server.bat.

set "KEY=dockylf"
set "BASE=http://127.0.0.1:8080"

curl -s --max-time 5 -H "Authorization: Bearer %KEY%" %BASE%/health  > "%TEMP%\q4_health.json"
curl -s --max-time 5 -H "Authorization: Bearer %KEY%" %BASE%/v1/metrics > "%TEMP%\q4_metrics.json"

echo ===== /health =====
where python >nul 2>nul
if errorlevel 1 goto RAW

python -m json.tool "%TEMP%\q4_health.json"
echo.
echo ===== /v1/metrics =====
python -m json.tool "%TEMP%\q4_metrics.json"
goto DONE

:RAW
type "%TEMP%\q4_health.json"
echo.
echo ===== /v1/metrics =====
type "%TEMP%\q4_metrics.json"
echo.

:DONE
echo.
pause
endlocal
