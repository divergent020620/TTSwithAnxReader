#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a set of mature Chinese female (御姐) voice candidates with Qwen3-TTS VoiceDesign."""
import os
import time

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = BASE + r'\models\Qwen3-TTS-12Hz-1.7B-VoiceDesign'
OUT = BASE + r'\voices\candidates'

TEXT = (
    '夜色渐深，街上的灯一盏一盏亮了起来。风从窗缝里吹进来，带着一点凉意。'
    '他合上书，听见楼下有人撑伞走过，雨点落在伞面上，声音细密而均匀。'
)

CANDIDATES = [
    ('A_成熟低哑', '三十岁左右的成熟女性，中低音区，声线略带沙哑与松弛感，语速偏慢，慵懒而不失掌控力，像深夜电台主播。'),
    ('B_知性磁性', '二十八到三十五岁的知性女性，低音磁性，吐字清晰，语气温柔克制，语速中等，适合长篇有声书旁白。'),
    ('C_冷艳疏离', '冷艳疏离的成熟女声，音色偏冷、偏低，吐字干净利落，情绪起伏小，带一点距离感，像悬疑小说旁白。'),
    ('D_温柔暖声', '温柔成熟的女性，暖声，带轻微笑意，语速偏慢，尾音柔和，像在耳边讲故事。'),
    ('E_慵懒气声', '慵懒低沉的女声，气声比例高，尾音松弛，语速慢，像刚睡醒或微醺状态，适合深夜情感电台。'),
    ('F_端庄大气', '端庄大气的成熟女声，低音，吐字清晰稳重，语速中等偏慢，适合正剧和历史题材旁白。'),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    print('loading', MODEL, flush=True)
    model = Qwen3TTSModel.from_pretrained(
        MODEL, device_map='cuda:0', dtype=torch.bfloat16)
    print('languages', model.get_supported_languages(), flush=True)

    lines = ['# 御姐音候选', '', '样本文本：' + TEXT, '']
    for name, instruct in CANDIDATES:
        t0 = time.time()
        wavs, sr = model.generate_voice_design(
            text=TEXT, language='Chinese', instruct=instruct)
        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        path = os.path.join(OUT, f'{name}.wav')
        sf.write(path, wav, sr)
        dur = len(wav) / sr
        print(f'{name}: {dur:.1f}s audio in {time.time() - t0:.1f}s -> {path}', flush=True)
        lines.append(f'- `{name}.wav` — {instruct}')

    with open(os.path.join(OUT, 'index.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('done ->', OUT, flush=True)


if __name__ == '__main__':
    main()
