#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke test: load Qwen3-TTS Base, clone the reference voice, synthesize one sentence."""
import argparse
import os
import time

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', default=os.path.join(BASE_DIR, 'models', 'Qwen3-TTS-12Hz-1.7B-Base'))
    ap.add_argument('--ref-audio', default=os.path.join(BASE_DIR, 'voices', 'huihui_ref.wav'))
    ap.add_argument('--ref-text-file', default=os.path.join(BASE_DIR, 'voices', 'huihui_ref.txt'))
    ap.add_argument('--text', default='他把书合上，屋里安静得只剩下窗外的雨声。')
    ap.add_argument('--out', default=os.path.join(BASE_DIR, 'output', 'smoke_test.wav'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--dtype', default='bf16', choices=['bf16', 'fp16', 'fp32'])
    ap.add_argument('--language', default='Chinese')
    args = ap.parse_args()

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('[warn] CUDA 不可用，改用 CPU', flush=True)
        args.device = 'cpu'
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.dtype]
    if args.device == 'cpu' and dtype != torch.float32:
        dtype = torch.float32

    ref_text = open(args.ref_text_file, encoding='utf-8').read().strip()
    print(f'[load] {args.model_dir}', flush=True)
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(args.model_dir, device_map=args.device, dtype=dtype)
    print(f'[load] done in {time.time() - t0:.1f}s', flush=True)

    print('[prompt] building voice clone prompt', flush=True)
    prompt = model.create_voice_clone_prompt(
        ref_audio=args.ref_audio, ref_text=ref_text, x_vector_only_mode=False)

    print('[tts] synthesizing', flush=True)
    t0 = time.time()
    wavs, sr = model.generate_voice_clone(
        text=args.text, language=args.language, voice_clone_prompt=prompt)
    wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sf.write(args.out, wav, sr)
    print(f'[ok] {args.out} sr={sr} dur={len(wav) / sr:.2f}s rtf={(time.time() - t0) / (len(wav) / sr):.3f}', flush=True)
    try:
        print('[languages]', model.get_supported_languages(), flush=True)
    except Exception:
        pass


if __name__ == '__main__':
    main()
