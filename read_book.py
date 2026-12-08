#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
read_book.py — 用 Qwen3-TTS Base 把中文 TXT 小说渲染成按章音频。

用法:
  env\\python.exe read_book.py --book books\\book.txt ^
      --ref-audio voices\\huihui_ref.wav --ref-text-file voices\\huihui_ref.txt ^
      --out output\\book --mp3

分块结果保存在 <out>/chunks，可断点续跑；加 --force 重跑选中章节。
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE_DIR, 'models', 'Qwen3-TTS-12Hz-1.7B-Base')
DEFAULT_REF = os.path.join(BASE_DIR, 'voices', 'huihui_ref.wav')
DEFAULT_REF_TXT = os.path.join(BASE_DIR, 'voices', 'huihui_ref.txt')

CHAPTER_RE = re.compile(
    r'^\s*(?:第\s*[0-9零〇一二三四五六七八九十百千万两]+\s*[章节回卷部集篇]'
    r'|楔子|序章|序言|前言|引子|尾声|终章|后记|番外).{0,30}$'
)
SENT_END = '。！？!?；;…\n'
_SAFE_RE = re.compile(r'[\\/:*?"<>|\r\n\t]+')


def log(msg):
    print(msg, flush=True)


def sha1_text(s):
    return hashlib.sha1(s.encode('utf-8')).hexdigest()


def sha1_file(path, block=1 << 20):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def read_text(path):
    raw = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'utf-8', 'gb18030', 'utf-16'):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if text.count('�') <= 5:
            return text
    raise SystemExit(f'无法识别文本编码: {path}')


def split_chapters(text):
    lines = text.splitlines()
    chapters, title, buf, found = [], '正文', [], False
    for line in lines:
        s = line.strip()
        if s and len(s) <= 40 and CHAPTER_RE.match(s):
            found = True
            if any(x.strip() for x in buf):
                chapters.append((title, '\n'.join(buf).strip()))
            title, buf = s, []
        else:
            buf.append(line)
    if any(x.strip() for x in buf):
        chapters.append((title, '\n'.join(buf).strip()))
    chapters = [(t, c) for t, c in chapters if c.strip()]

    if not found:
        # 没有章节标记：按段落聚合成约 8000 字的“部分”
        paras = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        parts, cur, n = [], [], 0
        for p in paras:
            if cur and n + len(p) > 8000:
                parts.append(('第%03d部分' % (len(parts) + 1), '\n\n'.join(cur)))
                cur, n = [], 0
            cur.append(p)
            n += len(p)
        if cur:
            parts.append(('第%03d部分' % (len(parts) + 1), '\n\n'.join(cur)))
        chapters = parts or [('正文', text)]
    return chapters


def split_chunks(text, max_chars):
    paras = [p.strip() for p in re.split(r'\n+', text) if p.strip()]
    chunks = []  # (text, para_index, ends_paragraph)
    for pi, para in enumerate(paras):
        pieces, buf = [], ''
        for ch in para:
            buf += ch
            if ch in SENT_END and len(buf) >= 20:
                pieces.append(buf)
                buf = ''
        if buf:
            pieces.append(buf)

        cur = ''
        for piece in pieces:
            while len(piece) > max_chars:
                if cur:
                    chunks.append((cur, pi, False))
                    cur = ''
                chunks.append((piece[:max_chars], pi, False))
                piece = piece[max_chars:]
            if not piece:
                continue
            if len(cur) + len(piece) > max_chars and cur:
                chunks.append((cur, pi, False))
                cur = piece
            else:
                cur += piece
        if cur:
            chunks.append((cur, pi, True))
    return chunks


def safe_name(s, idx):
    s = _SAFE_RE.sub('_', s).strip(' ._')[:40]
    return f'{idx:03d}_{s}' if s else f'{idx:03d}'


def load_manifest(path):
    if os.path.exists(path):
        try:
            return json.load(open(path, encoding='utf-8'))
        except Exception:
            pass
    return {}


def save_manifest(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def build_model(args):
    import torch
    from qwen_tts import Qwen3TTSModel

    device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        log('[warn] CUDA 不可用，退回 CPU')
        device = 'cpu'
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.dtype]
    if device == 'cpu' and dtype != torch.float32:
        dtype = torch.float32
    log(f'[load] {args.model_dir} device={device} dtype={args.dtype}')
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(args.model_dir, device_map=device, dtype=dtype)
    log(f'[load] done in {time.time() - t0:.1f}s')
    return model


def build_prompt(model, args):
    ref_text = ''
    if args.ref_text_file:
        ref_text = open(args.ref_text_file, encoding='utf-8').read().strip()
    elif args.ref_text:
        ref_text = args.ref_text
    if args.x_vector_only:
        log('[prompt] x-vector only (no ref_text)')
        return model.create_voice_clone_prompt(ref_audio=args.ref_audio, x_vector_only_mode=True)
    if not ref_text:
        raise SystemExit('ICL 模式需要 --ref-text 或 --ref-text-file；或加 --x-vector-only')
    log(f'[prompt] ref={args.ref_audio}')
    return model.create_voice_clone_prompt(
        ref_audio=args.ref_audio, ref_text=ref_text, x_vector_only_mode=False)


def synth_once(model, prompt, text, args):
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=args.language,
        voice_clone_prompt=prompt,
        non_streaming_mode=args.non_streaming,
    )
    wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise RuntimeError('empty audio')
    return wav, int(sr)


def synth(model, prompt, text, args):
    last = None
    for attempt in range(args.retries + 1):
        try:
            return synth_once(model, prompt, text, args)
        except Exception as e:
            last = e
            msg = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
            log(f'[retry {attempt + 1}/{args.retries}] {msg}')
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            time.sleep(2)
    raise last


def concat_chapter(records, pause, para_pause):
    out, prev_para, sr = [], None, None
    for rec in records:
        wav, file_sr = sf.read(rec['file'], dtype='float32')
        if sr is None:
            sr = file_sr
        elif file_sr != sr:
            raise RuntimeError(f'sample rate mismatch: {rec["file"]} {file_sr} != {sr}')
        if out:
            gap = para_pause if rec['para'] != prev_para else pause
            out.append(np.zeros(int(sr * gap), dtype=np.float32))
        out.append(np.asarray(wav, dtype=np.float32).reshape(-1))
        prev_para = rec['para']
    return (np.concatenate(out) if out else np.zeros(0, dtype=np.float32)), sr


def to_mp3(wav_path, mp3_path, speed):
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', wav_path]
    if abs(speed - 1.0) > 1e-6:
        cmd += ['-filter:a', f'atempo={speed}']
    cmd += ['-codec:a', 'libmp3lame', '-b:a', '96k', mp3_path]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description='Qwen3-TTS 小说分章朗读')
    ap.add_argument('--book', required=True)
    ap.add_argument('--out', default=os.path.join(BASE_DIR, 'output'))
    ap.add_argument('--model-dir', default=DEFAULT_MODEL)
    ap.add_argument('--ref-audio', default=DEFAULT_REF)
    ap.add_argument('--ref-text', default='')
    ap.add_argument('--ref-text-file', default=DEFAULT_REF_TXT)
    ap.add_argument('--x-vector-only', action='store_true')
    ap.add_argument('--language', default='Chinese')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--dtype', default='bf16', choices=['bf16', 'fp16', 'fp32'])
    ap.add_argument('--max-chars', type=int, default=600)
    ap.add_argument('--speed', type=float, default=1.0, help='只作用于 MP3 (atempo 0.5-2.0)')
    ap.add_argument('--pause', type=float, default=0.35)
    ap.add_argument('--para-pause', type=float, default=0.7)
    ap.add_argument('--start', type=int, default=1)
    ap.add_argument('--end', type=int, default=0, help='0 = 最后一章')
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--non-streaming', action='store_true')
    ap.add_argument('--mp3', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--clean-chunks', action='store_true', help='合并后删除分块 wav')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    text = read_text(args.book)
    chapters = split_chapters(text)
    end = args.end if args.end > 0 else len(chapters)
    selected = [(i + 1, t, c) for i, (t, c) in enumerate(chapters) if args.start <= i + 1 <= end]
    if not selected:
        raise SystemExit(f'没有选中章节（共 {len(chapters)} 章）')
    log(f'[book] {args.book}: {len(chapters)} chapters, selected {len(selected)}')

    book_slug = safe_name(os.path.splitext(os.path.basename(args.book))[0], 0).lstrip('0_') or 'book'
    book_dir = os.path.join(args.out, book_slug)
    chunk_root = os.path.join(book_dir, 'chunks')
    os.makedirs(chunk_root, exist_ok=True)
    manifest_path = os.path.join(book_dir, 'manifest.json')
    manifest = load_manifest(manifest_path)
    manifest.setdefault('chunks', {})
    manifest['book'] = {'path': os.path.abspath(args.book), 'sha1': sha1_file(args.book)}
    if os.path.exists(args.ref_audio):
        manifest['ref'] = {'path': os.path.abspath(args.ref_audio), 'sha1': sha1_file(args.ref_audio)}

    plan, total = [], 0
    for idx, title, body in selected:
        chunks = split_chunks(body, args.max_chars)
        total += len(chunks)
        plan.append((idx, title, chunks))
    log(f'[plan] {total} chunks, max_chars={args.max_chars}')
    for idx, title, chunks in plan:
        log(f'  ch{idx:03d} {title}: {len(chunks)} chunks, {sum(len(c[0]) for c in chunks)} chars')

    if args.dry_run:
        return

    model = prompt = None
    failures, done, t_start = [], 0, time.time()

    for idx, title, chunks in plan:
        ch_name = safe_name(title, idx)
        ch_dir = os.path.join(chunk_root, ch_name)
        os.makedirs(ch_dir, exist_ok=True)
        records = []
        for ci, (ctext, para, _ends_para) in enumerate(chunks, 1):
            rel = os.path.join('chunks', ch_name, f'{ci:04d}.wav')
            fpath = os.path.join(book_dir, rel)
            key = f'{ch_name}/{ci:04d}'
            h = sha1_text(ctext)
            rec = manifest['chunks'].get(key)
            if (not args.force and rec and rec.get('sha1') == h
                    and os.path.exists(fpath) and os.path.getsize(fpath) > 44):
                records.append({'file': fpath, 'para': para})
                done += 1
                continue
            if model is None:
                model = build_model(args)
                prompt = build_prompt(model, args)
            t0 = time.time()
            try:
                wav, sr = synth(model, prompt, ctext, args)
            except Exception as e:
                log(f'[FAIL] {key}: {e}')
                failures.append((key, str(e)))
                continue
            sf.write(fpath, wav, sr)
            manifest['chunks'][key] = {'sha1': h, 'file': rel, 'para': para, 'chars': len(ctext)}
            save_manifest(manifest_path, manifest)
            records.append({'file': fpath, 'para': para})
            done += 1
            log(f'[ch{idx:03d} {ci}/{len(chunks)}] {len(ctext)} chars -> {len(wav) / sr:.1f}s audio in {time.time() - t0:.1f}s')

        if not records:
            continue
        try:
            audio, sr = concat_chapter(records, args.pause, args.para_pause)
        except Exception as e:
            log(f'[FAIL merge] ch{idx:03d}: {e}')
            failures.append((ch_name, f'merge: {e}'))
            continue
        wav_out = os.path.join(book_dir, f'{ch_name}.wav')
        sf.write(wav_out, audio, sr)
        log(f'[chapter] {wav_out} ({len(audio) / sr / 60:.1f} min)')
        if args.mp3:
            mp3_out = os.path.join(book_dir, f'{ch_name}.mp3')
            try:
                to_mp3(wav_out, mp3_out, args.speed)
                log(f'[mp3] {mp3_out}')
            except Exception as e:
                log(f'[FAIL mp3] {ch_name}: {e}')
                failures.append((ch_name, f'mp3: {e}'))
        if args.clean_chunks:
            shutil.rmtree(ch_dir, ignore_errors=True)

    if failures:
        with open(os.path.join(book_dir, 'failures.txt'), 'w', encoding='utf-8') as f:
            for k, v in failures:
                f.write(f'{k}\t{v}\n')
        log(f'[done] {done} chunks, {len(failures)} failures -> failures.txt')
    else:
        log(f'[done] {done} chunks, no failures, {time.time() - t_start:.0f}s total')


if __name__ == '__main__':
    main()
