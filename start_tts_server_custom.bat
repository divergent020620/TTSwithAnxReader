@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting Qwen3-TTS CustomVoice server (vivian_low) on http://127.0.0.1:8000
echo Keep this window open while reading. Press Ctrl+C to stop.
env_fast\Scripts\python.exe tts_server_fast.py --port 8000 --model-dir models\Qwen3-TTS-12Hz-1.7B-CustomVoice --voices voices\voices_custom.json --voice vivian_low
pause
