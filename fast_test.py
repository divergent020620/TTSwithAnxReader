#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark FasterQwen3TTS (CUDA graphs) on 1.7B CustomVoice with Vivian + 御姐 instruct."""
import os
import time

import soundfile as sf
import torch

# transformers 5.24 makes MimiModel.upsample a read-only deprecated property;
# qwen-tts's encoder subclass assigns self.upsample=None in __init__. Shadow it.
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Encoder
for _name in ('upsample', 'decoder_transformer'):
    if isinstance(getattr(Qwen3TTSTokenizerV2Encoder, _name, None), property):
        setattr(Qwen3TTSTokenizerV2Encoder, _name, None)

from faster_qwen3_tts import FasterQwen3TTS

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = BASE + r'\models\Qwen3-TTS-12Hz-1.7B-CustomVoice'
OUT = BASE + r'\voices\candidates\fast_1.7B_Vivian_御姐.wav'
INSTRUCT = '用成熟御姐的语气朗读，中低音区，语速偏慢，略带沙哑和松弛感，慵懒而有掌控力。'
TEXT = '他把书合上，起身去倒了一杯温水。窗外的雨还在下，不紧不慢，像是要把整个夜晚拉长。他忽然觉得，这样的时刻很好。'


def main():
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
          torch.cuda.get_device_name(0), flush=True)
    t0 = time.time()
    model = FasterQwen3TTS.from_pretrained(
        MODEL, device='cuda', dtype=torch.bfloat16, max_seq_len=2048)
    print(f'load + graph capture: {time.time() - t0:.1f}s', flush=True)

    def run(tag, text, **kw):
        torch.cuda.synchronize()
        t0 = time.time()
        audio_list, sr = model.generate_custom_voice(
            text=text, speaker='Vivian', language='Chinese', instruct=INSTRUCT,
            max_new_tokens=512, **kw)
        torch.cuda.synchronize()
        dt = time.time() - t0
        audio = audio_list[0]
        dur = len(audio) / sr
        print(f'{tag}: audio={dur:.2f}s time={dt:.2f}s rtf={dt / dur:.2f} speed={dur / dt:.2f}x',
              flush=True)
        return audio, sr

    run('warmup1', '你好。')
    run('warmup2', '你好。')
    audio, sr = run('run1', TEXT)
    run('run2', TEXT)
    run('run3', TEXT)
    sf.write(OUT, audio, sr)
    print('saved', OUT, flush=True)


if __name__ == '__main__':
    main()
