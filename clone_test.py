#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clone the user's 9-23s reference clip with Qwen3-TTS 1.7B Base (x-vector mode)."""
import os
import time

import soundfile as sf
import torch

from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Encoder
for _name in ('upsample', 'decoder_transformer'):
    if isinstance(getattr(Qwen3TTSTokenizerV2Encoder, _name, None), property):
        setattr(Qwen3TTSTokenizerV2Encoder, _name, None)

from faster_qwen3_tts import FasterQwen3TTS

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = BASE + r'\models\Qwen3-TTS-12Hz-1.7B-Base'
REF = BASE + r'\voices\clones\1_00_23_norm.wav'
REF_TXT = BASE + r'\voices\clones\1_00_23.txt'
OUT = BASE + r'\output\clone_user_icl.wav'
TEXT = '他把书合上，屋里安静得只剩下窗外的雨声。'


def main():
    print('loading', MODEL, flush=True)
    t0 = time.time()
    model = FasterQwen3TTS.from_pretrained(
        MODEL, device='cuda', dtype=torch.bfloat16, max_seq_len=2048)
    print(f'load+graph {time.time() - t0:.1f}s', flush=True)
    ref_text = open(REF_TXT, encoding='utf-8').read().strip()
    print('ref_text:', ref_text, flush=True)
    t0 = time.time()
    audio_list, sr = model.generate_voice_clone(
        text=TEXT, language='Chinese', ref_audio=REF, ref_text=ref_text,
        xvec_only=False, max_new_tokens=512)
    wav = audio_list[0]
    dur = len(wav) / sr
    dt = time.time() - t0
    sf.write(OUT, wav, sr)
    print(f'clone: audio={dur:.2f}s synth={dt:.2f}s rtf={dt / dur:.3f} -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
