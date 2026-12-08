#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tts_server_fast.py — FasterQwen3TTS (CUDA graphs) 的 OpenAI 兼容本地 TTS 服务。

启动:
  env_fast\\Scripts\\python.exe tts_server_fast.py --port 8000 ^
      --model-dir models\\Qwen3-TTS-12Hz-1.7B-CustomVoice ^
      --voices voices\\voices_custom.json --voice vivian_yujie

端点同 tts_server.py:
  POST /v1/audio/speech
  GET  /v1/audio/voices
  GET  /health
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
from collections import OrderedDict
from concurrent.futures import Future

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

# transformers 5.15's MimiModel exposes these as read-only deprecated properties;
# qwen-tts's encoder subclass assigns them in __init__. Shadow them before loading.
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Encoder
for _name in ('upsample', 'decoder_transformer'):
    if isinstance(getattr(Qwen3TTSTokenizerV2Encoder, _name, None), property):
        setattr(Qwen3TTSTokenizerV2Encoder, _name, None)

from faster_qwen3_tts import FasterQwen3TTS
from read_book import split_chunks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE_DIR, 'models', 'Qwen3-TTS-12Hz-1.7B-CustomVoice')
DEFAULT_VOICES = os.path.join(BASE_DIR, 'voices', 'voices_custom.json')

MODEL = None
VOICES = {}
MODEL_TYPE = 'base'
TTS_LOCK = threading.RLock()
ARGS = None
DEFAULT_VOICE = None

# Final encoded audio cache + in-flight dedup: Anx often retries/repeats the
# same sentence while it waits, which otherwise floods the single GPU lock.
CACHE = OrderedDict()
CACHE_LOCK = threading.Lock()
CACHE_MAX = 64
INFLIGHT = {}
PENDING = 0
STATE_LOCK = threading.Lock()
SPEAKABLE_RE = re.compile(r'[一-鿿A-Za-z0-9]')

app = FastAPI(title='qwen3-tts-openai-fast')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


def log(msg):
    print(msg, flush=True)


def detect_model_type(m):
    for path in (('model', 'model'), ('model',)):
        obj = m
        try:
            for attr in path:
                obj = getattr(obj, attr)
            val = getattr(obj, 'tts_model_type', None)
            if val:
                return val
        except AttributeError:
            pass
    return 'base'


def load_voices(path):
    cfg = json.load(open(path, encoding='utf-8'))
    for name, v in cfg.items():
        for key in ('ref_audio', 'ref_text_file'):
            if v.get(key) and not os.path.isabs(v[key]):
                v[key] = os.path.join(BASE_DIR, v[key])
    if not cfg:
        raise SystemExit(f'voices config is empty: {path}')
    return cfg


def synth(voice, text, language):
    v = VOICES[voice]
    # Scale the token cap with text length: a 1-char request must never run
    # to the full 2048-token budget and block the queue for ~170s.
    cap = max(32, min(ARGS.max_new_tokens, int(len(text) * 6) + 32))
    sampling = dict(temperature=ARGS.temperature, top_k=ARGS.top_k,
                    top_p=ARGS.top_p, repetition_penalty=ARGS.repetition_penalty)
    t_wait = time.time()
    with TTS_LOCK:
        waited = time.time() - t_wait
        t0 = time.time()
        if MODEL_TYPE == 'custom_voice':
            if not v.get('speaker'):
                raise RuntimeError(f'voice {voice}: speaker required for custom_voice model')
            audio_list, sr = MODEL.generate_custom_voice(
                text=text, speaker=v['speaker'], language=language,
                instruct=v.get('instruct') or None,
                max_new_tokens=cap, **sampling)
        elif MODEL_TYPE == 'voice_design':
            if not v.get('instruct'):
                raise RuntimeError(f'voice {voice}: instruct required for voice_design model')
            audio_list, sr = MODEL.generate_voice_design(
                text=text, instruct=v['instruct'], language=language,
                max_new_tokens=cap, **sampling)
        else:
            ref_text = ''
            if v.get('ref_text_file'):
                ref_text = open(v['ref_text_file'], encoding='utf-8').read().strip()
            elif v.get('ref_text'):
                ref_text = v['ref_text']
            audio_list, sr = MODEL.generate_voice_clone(
                text=text, language=language, ref_audio=v.get('ref_audio'),
                ref_text=ref_text, xvec_only=bool(v.get('x_vector_only')),
                max_new_tokens=cap, **sampling)
    wav = audio_list[0] if isinstance(audio_list, (list, tuple)) else audio_list
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise RuntimeError('empty audio')
    log(f'[tts] voice={voice} chars={len(text)} audio={len(wav) / sr:.2f}s '
        f'rtf={(time.time() - t0) / (len(wav) / sr):.3f} waited={waited:.1f}s')
    return wav, int(sr)


def apply_text_style(text, style):
    """Conservative pause styling: insert breath pauses between long clauses.

    Only changes punctuation, never words. Opt-in via --text-style breathy.
    """
    if style != 'breathy':
        return text
    out = []
    for part in re.split(r'(?<=[。！？；])', text):
        if len(part) > 15 and '，' in part:
            part = '，……'.join(part.split('，'))
        out.append(part)
    return ''.join(out)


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
            return open(out, 'rb').read(), mime
        except Exception as e:
            log(f'[warn] ffmpeg encode failed ({e}); returning wav')
            buf = io.BytesIO()
            sf.write(buf, audio, sr, format='WAV')
            return buf.getvalue(), 'audio/wav'


@app.get('/')
async def index():
    return {
        'service': 'qwen3-tts-openai-fast',
        'model': ARGS.model_dir if ARGS else None,
        'model_type': MODEL_TYPE,
        'voices': list(VOICES),
        'backend': 'faster-qwen3-tts/cuda-graph',
    }


@app.get('/health')
async def health():
    return {'ok': MODEL is not None, 'model_type': MODEL_TYPE,
            'backend': 'faster-qwen3-tts', 'voices': list(VOICES)}


@app.get('/v1/audio/voices')
@app.get('/audio/voices')
async def voices():
    return {
        'voices': [
            {'id': name, 'name': name, 'language': v.get('language', 'Chinese')}
            for name, v in VOICES.items()
        ]
    }


@app.post('/v1/audio/speech')
@app.post('/audio/speech')
def speech(payload: dict = Body(...)):
    global PENDING
    t_arrive = time.time()
    text = (payload.get('input') or '').strip()
    if text and ARGS.text_style != 'off':
        text = apply_text_style(text, ARGS.text_style)
    if not text:
        raise HTTPException(status_code=400, detail='input is empty')
    voice = payload.get('voice') or DEFAULT_VOICE
    if voice not in VOICES:
        if payload.get('voice'):
            log(f'[warn] unknown voice {payload.get("voice")!r}, fallback to {DEFAULT_VOICE}')
        voice = DEFAULT_VOICE
    language = payload.get('language') or VOICES[voice].get('language', 'Chinese')
    fmt = (payload.get('response_format') or 'mp3').lower()
    speed = float(payload.get('speed') or 1.0)
    instructions = str(payload.get('instructions') or '')
    if ARGS.use_instruction_speed:
        m = re.search(r'speed of\s*([0-9.]+)\s*x', instructions, re.I)
        if m:
            speed = float(m.group(1))
            log(f'[info] instructions speed -> {speed:.2f}x')
    elif instructions:
        log('[info] instructions ignored (use --use-instruction-speed to apply)')

    key = (voice, text, fmt, round(speed, 3), language)
    with STATE_LOCK:
        PENDING += 1
        pending = PENDING
    try:
        with CACHE_LOCK:
            hit = CACHE.get(key)
            if hit is not None:
                CACHE.move_to_end(key)
                log(f'[cache] hit voice={voice} chars={len(text)} pending={pending}')
                return Response(content=hit[0], media_type=hit[1])
            fut = INFLIGHT.get(key)
            if fut is None:
                fut = Future()
                INFLIGHT[key] = fut
                owner = True
            else:
                owner = False

        if not owner:
            try:
                data, mime = fut.result(timeout=300)
            except Exception as e:
                raise HTTPException(status_code=503, detail=f'upstream synthesis failed: {e}')
            log(f'[dedup] voice={voice} chars={len(text)} pending={pending}')
            return Response(content=data, media_type=mime)

        try:
            if not SPEAKABLE_RE.search(text):
                # Punctuation/whitespace-only requests are common from readers;
                # return a short pause instead of invoking the model.
                sr = 24000
                audio = np.zeros(int(sr * 0.2), dtype=np.float32)
                data, mime = encode(audio, sr, fmt, speed)
                log(f'[skip] non-speech chars={len(text)} pending={pending}')
            else:
                chunks = split_chunks(text, ARGS.max_chars)
                pieces, sr = [], None
                for ctext, _, _ in chunks:
                    wav, sr = synth(voice, ctext, language)
                    if pieces:
                        pieces.append(np.zeros(int(sr * 0.15), dtype=np.float32))
                    pieces.append(wav)
                audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
                data, mime = encode(audio, sr, fmt, speed)
                log(f'[req] voice={voice} chars={len(text)} chunks={len(chunks)} '
                    f'fmt={fmt} out={len(data) / 1024:.0f}KB pending={pending} '
                    f'elapsed={time.time() - t_arrive:.1f}s')

            with CACHE_LOCK:
                CACHE[key] = (data, mime)
                CACHE.move_to_end(key)
                while len(CACHE) > CACHE_MAX:
                    CACHE.popitem(last=False)
            fut.set_result((data, mime))
            return Response(content=data, media_type=mime)
        except Exception as e:
            fut.set_exception(e)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            with CACHE_LOCK:
                INFLIGHT.pop(key, None)
    finally:
        with STATE_LOCK:
            PENDING -= 1


def main():
    global MODEL, VOICES, ARGS, DEFAULT_VOICE, MODEL_TYPE
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', default=DEFAULT_MODEL)
    ap.add_argument('--voices', default=DEFAULT_VOICES)
    ap.add_argument('--voice', default='')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-chars', type=int, default=250)
    ap.add_argument('--max-new-tokens', type=int, default=2048)
    ap.add_argument('--temperature', type=float, default=0.9)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--repetition-penalty', type=float, default=1.05)
    ap.add_argument('--text-style', default='off', choices=['off', 'breathy'])
    ap.add_argument('--use-instruction-speed', action='store_true',
                    help='apply speed from instructions; Anx sends 0.60x by default, so off is recommended')
    args = ap.parse_args()
    ARGS = args

    VOICES = load_voices(args.voices)
    DEFAULT_VOICE = args.voice or next(iter(VOICES))
    if DEFAULT_VOICE not in VOICES:
        raise SystemExit(f'default voice not in config: {DEFAULT_VOICE}')

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        log('[warn] CUDA 不可用，退回 CPU')
        args.device = 'cpu'
    dtype = torch.bfloat16 if args.device.startswith('cuda') else torch.float32

    log(f'[load] {args.model_dir} device={args.device} backend=faster-qwen3-tts')
    t0 = time.time()
    MODEL = FasterQwen3TTS.from_pretrained(
        args.model_dir, device=args.device, dtype=dtype,
        attn_implementation='sdpa', max_seq_len=2048)
    MODEL_TYPE = detect_model_type(MODEL)
    log(f'[load] done in {time.time() - t0:.1f}s model_type={MODEL_TYPE}')

    # Warm up so the first real request doesn't pay graph/alloc overhead.
    try:
        v = VOICES[DEFAULT_VOICE]
        if MODEL_TYPE == 'custom_voice':
            MODEL.generate_custom_voice(
                text='你好。', speaker=v['speaker'], language='Chinese',
                instruct=v.get('instruct') or None, max_new_tokens=64)
        elif MODEL_TYPE == 'voice_design':
            MODEL.generate_voice_design(
                text='你好。', instruct=v['instruct'], language='Chinese', max_new_tokens=64)
        elif v.get('ref_audio'):
            MODEL.generate_voice_clone(
                text='你好。', language='Chinese', ref_audio=v['ref_audio'],
                ref_text=(open(v['ref_text_file'], encoding='utf-8').read().strip()
                          if v.get('ref_text_file') else v.get('ref_text', '')),
                xvec_only=bool(v.get('x_vector_only')), max_new_tokens=64)
        log('[warmup] done')
    except Exception as e:
        log(f'[warn] warmup failed: {e}')

    log(f'[ready] http://{args.host}:{args.port}  default_voice={DEFAULT_VOICE} model_type={MODEL_TYPE}')
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
