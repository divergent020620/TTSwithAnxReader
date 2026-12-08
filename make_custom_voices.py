#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate samples for Qwen3-TTS CustomVoice preset female speakers (Vivian / Serena)."""
import os
import time

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = BASE + r'\models\Qwen3-TTS-12Hz-1.7B-CustomVoice'
OUT = BASE + r'\voices\candidates'

TEXT = (
    '夜色渐深，街上的灯一盏一盏亮了起来。风从窗缝里吹进来，带着一点凉意。'
    '他合上书，听见楼下有人撑伞走过，雨点落在伞面上，声音细密而均匀。'
)

CANDIDATES = [
    ('Vivian_默认', 'Vivian', None),
    ('Vivian_御姐语气', 'Vivian', '用成熟御姐的语气朗读，中低音区，语速偏慢，略带沙哑和松弛感，慵懒而有掌控力。'),
    ('Serena_默认', 'Serena', None),
    ('Serena_温柔知性', 'Serena', '用温柔知性的语气朗读，语速偏慢，尾音柔和，像在耳边讲故事。'),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    print('loading', MODEL, flush=True)
    model = Qwen3TTSModel.from_pretrained(
        MODEL, device_map='cuda:0', dtype=torch.bfloat16)
    print('speakers', model.get_supported_speakers(), flush=True)
    print('languages', model.get_supported_languages(), flush=True)

    for name, speaker, instruct in CANDIDATES:
        t0 = time.time()
        wavs, sr = model.generate_custom_voice(
            text=TEXT, speaker=speaker, language='Chinese', instruct=instruct)
        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        path = os.path.join(OUT, f'{name}.wav')
        sf.write(path, wav, sr)
        print(f'{name}: {len(wav) / sr:.1f}s audio in {time.time() - t0:.1f}s -> {path}', flush=True)


if __name__ == '__main__':
    main()
