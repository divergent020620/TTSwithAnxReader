#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose Qwen3-TTS speed: dtype/device placement, TF32, max_new_tokens caps."""
import os
import time

import torch
from qwen_tts import Qwen3TTSModel

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = BASE + r'\models\Qwen3-TTS-12Hz-0.6B-CustomVoice'
TEXT = '他把书合上，起身去倒了一杯温水。窗外的雨还在下，不紧不慢，像是要把整个夜晚拉长。他忽然觉得，这样的时刻很好。'
INSTRUCT = '用成熟御姐的语气朗读，中低音区，语速偏慢，略带沙哑和松弛感，慵懒而有掌控力。'


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print('tf32 matmul=', torch.backends.cuda.matmul.allow_tf32,
          'cudnn=', torch.backends.cudnn.allow_tf32, flush=True)
    print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)

    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map='cuda:0', dtype=torch.bfloat16)
    print('load', f'{time.time() - t0:.1f}s', flush=True)
    p = next(model.model.parameters())
    print('model param dtype=', p.dtype, 'device=', p.device, flush=True)

    st = getattr(model.model, 'speech_tokenizer', None)
    if st is not None:
        try:
            sp = next(st.parameters())
            print('speech_tokenizer dtype=', sp.dtype, 'device=', sp.device, flush=True)
        except Exception as e:
            print('speech_tokenizer inspect failed:', e, flush=True)

    print('vram allocated GB=', round(torch.cuda.memory_allocated() / 1e9, 2),
          'reserved GB=', round(torch.cuda.memory_reserved() / 1e9, 2), flush=True)
    torch.cuda.reset_peak_memory_stats()

    def run(tag, **kw):
        torch.cuda.synchronize()
        t0 = time.time()
        wavs, sr = model.generate_custom_voice(
            text=TEXT, speaker='Vivian', language='Chinese', instruct=INSTRUCT, **kw)
        torch.cuda.synchronize()
        dt = time.time() - t0
        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        dur = len(wav) / sr
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f'{tag}: audio={dur:.1f}s time={dt:.1f}s rtf={dt / dur:.2f} peak={peak:.1f}GB', flush=True)
        torch.cuda.reset_peak_memory_stats()

    run('warmup1_cap512', max_new_tokens=512)
    run('warmup2_cap512', max_new_tokens=512)
    run('default8192')
    run('cap512', max_new_tokens=512)
    run('cap256', max_new_tokens=256)
    run('cap384_rep110', max_new_tokens=384, repetition_penalty=1.1)
    run('cap512_no_sub_sample', max_new_tokens=512, subtalker_dosample=False)


if __name__ == '__main__':
    main()
