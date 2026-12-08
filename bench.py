#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark Qwen3-TTS decode options on the local GPU."""
import os
import argparse
import time

import torch
from qwen_tts import Qwen3TTSModel

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = BASE + r'\models\Qwen3-TTS-12Hz-1.7B-Base'
REF = BASE + r'\voices\huihui_ref.wav'
REF_TXT = BASE + r'\voices\huihui_ref.txt'

TEXT = '夜里的风从窗缝里钻进来，带着一点潮湿的凉意。桌上的灯亮着，光落在摊开的书页上，纸面泛出柔和的黄色。他读到一半，停下来揉了揉眼睛。'
WARM = '你好。'


def main():
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), flush=True)
    model = Qwen3TTSModel.from_pretrained(
        MODEL, device_map='cuda:0', dtype=torch.bfloat16)
    print('attn_implementation =', getattr(model.model.config, '_attn_implementation', '?'), flush=True)
    ref_text = open(REF_TXT, encoding='utf-8').read().strip()
    prompt = model.create_voice_clone_prompt(ref_audio=REF, ref_text=ref_text, x_vector_only_mode=False)

    def run(name, warm=False, **kw):
        torch.cuda.synchronize()
        t0 = time.time()
        wavs, sr = model.generate_voice_clone(
            text=WARM if warm else TEXT, language='Chinese',
            voice_clone_prompt=prompt, **kw)
        torch.cuda.synchronize()
        dt = time.time() - t0
        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        dur = len(wav) / sr
        print(f'{name}: audio={dur:.1f}s time={dt:.1f}s rtf={dt / dur:.2f}', flush=True)

    run('warmup', warm=True)
    run('default')
    run('non_streaming', non_streaming_mode=True)
    run('non_stream+no_sub_sample', non_streaming_mode=True, subtalker_dosample=False)
    run('non_stream+greedy', non_streaming_mode=True, do_sample=False, subtalker_dosample=False)
    run('non_stream+no_sub_sample_2nd', non_streaming_mode=True, subtalker_dosample=False)


if __name__ == '__main__':
    main()
