@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting Qwen3-TTS clone server (my_voice) on http://127.0.0.1:8000
echo Keep this window open while reading. Press Ctrl+C to stop.
env_fast\Scripts\python.exe tts_server_fast.py --port 8000 --model-dir models\Qwen3-TTS-12Hz-1.7B-Base --voices voices\voices_clone.json --voice my_voice
pause
