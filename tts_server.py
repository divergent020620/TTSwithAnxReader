#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tts_server.py — 把 Qwen3-TTS Base 包装成 OpenAI 兼容的本地 TTS 服务。

端点:
  POST /v1/audio/speech   {"model":"qwen3-tts","input":"...","voice":"huihui","response_format":"mp3","speed":1.0}
  GET  /v1/audio/voices
  GET  /health

阅读器填法:
  Readest  -> Settings > TTS > Custom TTS Services, Base URL: http://127.0.0.1:8000/v1
  Anx      -> 设置 > 朗读 > TTS 服务 OpenAI, URL: http://127.0.0.1:8000/v1/audio/speech
  Koodo    -> 自定义 TTS 插件可调用同一 URL

启动:
  env\\python.exe tts_server.py --port 8000
"""
import argparse
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from qwen_tts import Qwen3TTSModel

from read_book import split_chunks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE_DIR, 'models', 'Qwen3-TTS-12Hz-1.7B-Base')
DEFAULT_VOICES = os.path.join(BASE_DIR, 'voices', 'voices.json')

MODEL = None
VOICES = {}
PROMPTS = {}
MODEL_TYPE = 'base'
TTS_LOCK = threading.RLock()
ARGS = None
DEFAULT_VOICE = None

app = FastAPI(title='qwen3-tts-openai')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


def log(msg):
    print(msg, flush=True)


def load_voices(path):
    cfg = json.load(open(path, encoding='utf-8'))
    for name, v in cfg.items():
        for key in ('ref_audio', 'ref_text_file'):
            if v.get(key) and not os.path.isabs(v[key]):
                v[key] = os.path.join(BASE_DIR, v[key])
    if not cfg:
        raise SystemExit(f'voices config is empty: {path}')
    return cfg


def get_prompt(voice):
    with TTS_LOCK:
        if voice in PROMPTS:
            return PROMPTS[voice]
        v = VOICES[voice]
        ref_text = ''
        if v.get('ref_text_file'):
            ref_text = open(v['ref_text_file'], encoding='utf-8').read().strip()
        elif v.get('ref_text'):
            ref_text = v['ref_text']
        t0 = time.time()
        if v.get('x_vector_only'):
            prompt = MODEL.create_voice_clone_prompt(
                ref_audio=v['ref_audio'], x_vector_only_mode=True)
        else:
            if not ref_text:
                raise RuntimeError(f'voice {voice}: ref_text required (or set x_vector_only)')
            prompt = MODEL.create_voice_clone_prompt(
                ref_audio=v['ref_audio'], ref_text=ref_text, x_vector_only_mode=False)
        PROMPTS[voice] = prompt
        log(f'[prompt] voice={voice} built in {time.time() - t0:.1f}s')
        return prompt


def synth(voice, text, language):
    v = VOICES[voice]
    with TTS_LOCK:
        t0 = time.time()
        if MODEL_TYPE == 'custom_voice':
            if not v.get('speaker'):
                raise RuntimeError(f'voice {voice}: speaker required for custom_voice model')
            wavs, sr = MODEL.generate_custom_voice(
                text=text, speaker=v['speaker'], language=language,
                instruct=v.get('instruct') or None)
        elif MODEL_TYPE == 'voice_design':
            if not v.get('instruct'):
                raise RuntimeError(f'voice {voice}: instruct required for voice_design model')
            wavs, sr = MODEL.generate_voice_design(
                text=text, instruct=v['instruct'], language=language)
        else:
            prompt = get_prompt(voice)
            wavs, sr = MODEL.generate_voice_clone(
                text=text, language=language, voice_clone_prompt=prompt)
    wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise RuntimeError('empty audio')
    log(f'[tts] voice={voice} chars={len(text)} audio={len(wav) / sr:.2f}s '
        f'rtf={(time.time() - t0) / (len(wav) / sr):.3f}')
    return wav, int(sr)


def encode(audio, sr, fmt, speed):
    fmt = (fmt or 'mp3').lower()
    if fmt not in ('mp3', 'wav', 'opus', 'aac', 'flac', 'pcm'):
        fmt = 'mp3'
    if fmt == 'pcm':
        pcm = np.clip(audio, -1.0, 1.0)
        return (pcm * 32767.0).astype('<i2').tobytes(), 'audio/pcm'

    codec = {
        'mp3': ['-codec:a', 'libmp3lame', '-b:a', '128k'],
        'opus': ['-codec:a', 'libopus', '-b:a', '64k'],
        'aac': ['-codec:a', 'aac', '-b:a', '128k'],
        'flac': ['-codec:a', 'flac'],
        'wav': ['-codec:a', 'pcm_s16le'],
    }[fmt]
    mime = {
        'mp3': 'audio/mpeg', 'wav': 'audio/wav', 'opus': 'audio/ogg',
        'aac': 'audio/aac', 'flac': 'audio/flac',
    }[fmt]
    speed = max(0.5, min(2.0, float(speed or 1.0)))
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, 'src.wav')
        out = os.path.join(d, f'out.{fmt}')
        sf.write(src, audio, sr)
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', src]
        if abs(speed - 1.0) > 1e-6:
            cmd += ['-filter:a', f'atempo={speed:.3f}']
        cmd += codec + [out]
        try:
            subprocess.run(cmd, check=True)
            data = open(out, 'rb').read()
            return data, mime
        except Exception as e:
            log(f'[warn] ffmpeg encode failed ({e}); returning wav')
            buf = io.BytesIO()
            sf.write(buf, audio, sr, format='WAV')
            return buf.getvalue(), 'audio/wav'


def voice_list():
    return {
        'voices': [
            {'id': name, 'name': name, 'language': v.get('language', 'Chinese')}
            for name, v in VOICES.items()
        ]
    }


@app.get('/')
def index():
    return {
        'service': 'qwen3-tts-openai',
        'model': ARGS.model_dir if ARGS else None,
        'voices': list(VOICES),
        'endpoints': ['/v1/audio/speech', '/v1/audio/voices', '/health'],
    }


@app.get('/health')
def health():
    return {'ok': MODEL is not None, 'model_type': MODEL_TYPE, 'voices': list(VOICES)}


@app.get('/v1/audio/voices')
@app.get('/audio/voices')
def voices():
    return voice_list()


@app.post('/v1/audio/speech')
@app.post('/audio/speech')
def speech(payload: dict = Body(...)):
    text = (payload.get('input') or '').strip()
    if not text:
        raise HTTPException(status_code=400, detail='input is empty')
    voice = payload.get('voice') or DEFAULT_VOICE
    if voice not in VOICES:
        if payload.get('voice'):
            log(f'[warn] unknown voice {payload.get("voice")!r}, fallback to {DEFAULT_VOICE}')
        voice = DEFAULT_VOICE
    language = payload.get('language') or VOICES[voice].get('language', 'Chinese')
    fmt = payload.get('response_format') or 'mp3'
    speed = float(payload.get('speed') or 1.0)
    instructions = str(payload.get('instructions') or '')
    if ARGS.use_instruction_speed:
        m = re.search(r'speed of\s*([0-9.]+)\s*x', instructions, re.I)
        if m:
            speed = float(m.group(1))
            log(f'[info] instructions speed -> {speed:.2f}x')
    elif instructions:
        log('[info] instructions ignored (use --use-instruction-speed to apply)')

    chunks = split_chunks(text, ARGS.max_chars)
    t0 = time.time()
    pieces, sr = [], None
    for ctext, _, _ in chunks:
        wav, sr = synth(voice, ctext, language)
        if pieces:
            pieces.append(np.zeros(int(sr * 0.15), dtype=np.float32))
        pieces.append(wav)
    audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    data, mime = encode(audio, sr, fmt, speed)
    log(f'[req] voice={voice} chars={len(text)} chunks={len(chunks)} '
        f'fmt={fmt} out={len(data) / 1024:.0f}KB total={time.time() - t0:.1f}s')
    return Response(content=data, media_type=mime)


def main():
    global MODEL, VOICES, ARGS, DEFAULT_VOICE, MODEL_TYPE
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', default=DEFAULT_MODEL)
    ap.add_argument('--voices', default=DEFAULT_VOICES)
    ap.add_argument('--voice', default='', help='default voice name')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--dtype', default='bf16', choices=['bf16', 'fp16', 'fp32'])
    ap.add_argument('--max-chars', type=int, default=500)
    ap.add_argument('--language', default='')
    ap.add_argument('--use-instruction-speed', action='store_true',
                    help='apply speed from instructions; Anx sends 0.60x by default, so off is recommended')
    args = ap.parse_args()
    ARGS = args

    VOICES = load_voices(args.voices)
    DEFAULT_VOICE = args.voice or next(iter(VOICES))
    if DEFAULT_VOICE not in VOICES:
        raise SystemExit(f'default voice not in config: {DEFAULT_VOICE}')

    device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        log('[warn] CUDA 不可用，退回 CPU')
        device = 'cpu'
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.dtype]
    if device == 'cpu' and dtype != torch.float32:
        dtype = torch.float32

    log(f'[load] {args.model_dir} device={device} dtype={args.dtype}')
    t0 = time.time()
    MODEL = Qwen3TTSModel.from_pretrained(args.model_dir, device_map=device, dtype=dtype)
    MODEL_TYPE = getattr(MODEL.model, 'tts_model_type', 'base')
    log(f'[load] done in {time.time() - t0:.1f}s model_type={MODEL_TYPE}')
    if MODEL_TYPE == 'base':
        get_prompt(DEFAULT_VOICE)
    log(f'[ready] http://{args.host}:{args.port}  default_voice={DEFAULT_VOICE} model_type={MODEL_TYPE}')
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
