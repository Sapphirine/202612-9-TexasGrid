@echo off
cd /d "%~dp0"
if not exist "runtime\llama\llama-server.exe" (
  echo See THIRD_PARTY.md for the optional local model runtime.
  pause
  exit /b 1
)
"runtime\llama\llama-server.exe" -m "models\qwen2.5-1.5b-instruct-q4_k_m.gguf" -ngl 0 -t 4 -tb 4 -c 4096 --host 127.0.0.1 --port 8766 --no-webui
pause
