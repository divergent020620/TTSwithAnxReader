#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare 0.6B CustomVoice (Vivian + instruct) vs 0.6B Base cloning the Vivian sample."""
import gc
import os
import time

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

BASE = os.path.dirname(os.path.abspath(__file__))
CUSTOM_MODEL = BASE + r'\models\Qwen3-TTS-12Hz-0.6B-CustomVoice'
BASE_MODEL = BASE + r'\models\Qwen3-TTS-12Hz-0.6B-Base'
REF_AUDIO = BASE + r'\voices\candidates\Vivian_御姐语气.wav'
REF_TXT = BASE + r'\voices\candidates\Vivian_御姐语气.txt'
OUT = BASE + r'\voices\candidates'
INSTRUCT = '用成熟御姐的语气朗读，中低音区，语速偏慢，略带沙哑和松弛感，慵懒而有掌控力。'
TEXT = '他把书合上，起身去倒了一杯温水。窗外的雨还在下，不紧不慢，像是要把整个夜晚拉长。他忽然觉得，这样的时刻很好。'


def report(name, wav, sr, dt, t_prompt=0.0):
    dur = len(wav) / sr
    path = os.path.join(OUT, name + '.wav')
    sf.write(path, wav, sr)
    print(f'{name}: audio={dur:.1f}s synth={dt:.1f}s prompt={t_prompt:.1f}s '
          f'rtf={dt / dur:.2f} -> {path}', flush=True)


def run_custom():
    print('--- 0.6B CustomVoice ---', flush=True)
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(CUSTOM_MODEL, device_map='cuda:0', dtype=torch.bfloat16)
    print('load', f'{time.time() - t0:.1f}s', 'speakers', model.get_supported_speakers(), flush=True)
    try:
        t0 = time.time()
        wavs, sr = model.generate_custom_voice(
            text=TEXT, speaker='Vivian', language='Chinese', instruct=INSTRUCT)
        report('06B_CustomVoice_Vivian_御姐', wavs[0], sr, time.time() - t0)
    except Exception as e:
        print('instruct failed:', e, '-> retry without instruct', flush=True)
        t0 = time.time()
        wavs, sr = model.generate_custom_voice(
            text=TEXT, speaker='Vivian', language='Chinese', instruct=None)
        report('06B_CustomVoice_Vivian_默认', wavs[0], sr, time.time() - t0)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def run_base():
    print('--- 0.6B Base clone ---', flush=True)
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(BASE_MODEL, device_map='cuda:0', dtype=torch.bfloat16)
    print('load', f'{time.time() - t0:.1f}s', flush=True)
    ref_text = open(REF_TXT, encoding='utf-8').read().strip()
    t0 = time.time()
    prompt = model.create_voice_clone_prompt(
        ref_audio=REF_AUDIO, ref_text=ref_text, x_vector_only_mode=False)
    t_prompt = time.time() - t0
    t0 = time.time()
    wavs, sr = model.generate_voice_clone(
        text=TEXT, language='Chinese', voice_clone_prompt=prompt)
    report('06B_Base_clone_Vivian_御姐', wavs[0], sr, time.time() - t0, t_prompt)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    run_custom()
    run_base()
    print('done', flush=True)


if __name__ == '__main__':
    main()
