# TTSwithAnxReader

在 Windows 11 + NVIDIA GPU 上，把 **Qwen3-TTS** 接进 **Anx Reader** 的本地 OpenAI 兼容 TTS 方案。

核心不是“换一个更小的模型”，而是：

- 用 **faster-qwen3-tts** 的 **CUDA Graph** 解码，消除 Qwen3-TTS 逐 token 的 Python/kernel launch 开销；
- 用 **文本缓存 / 同文本去重 / 标点快速返回 / 按字数限制 token**，解决阅读器（Anx）并发请求把单 GPU 队列堵死的问题；
- 通过 OpenAI 的 `POST /v1/audio/speech` 暴露服务，Anx 直接填 URL 即可。

---

## 1. 实测结果

测试环境：RTX 4090 24GB / 32GB RAM / Windows 11 / torch 2.9.1+cu126。

| 方案 | 音频时长 | 合成耗时 | RTF（耗时/音频） |
|---|---:|---:|---:|
| 1.7B CustomVoice 基线（官方 qwen-tts） | 20.3s | 42.3s | 2.08 |
| 0.6B CustomVoice 基线 | 13.4s | 28.1s | 2.10 |
| 0.6B Base 克隆基线 | 14.2s | 41.5s | 2.91 |
| **1.7B CustomVoice + CUDA Graph** | 17.1s | 4.20s | **0.25（约 4x 实时）** |
| **1.7B Base 克隆 + CUDA Graph（x-vector）** | 4.72s | 1.30s | **0.25** |

并发压测（7 个请求，含重复、省略号、单字）：

- 总墙钟约 **10 秒**，约 65 秒音频；
- 重复请求去重/命中缓存约 **3.4 秒**返回；
- 标点请求 **0.04 秒**返回静音；
- 压测中 `/health` **2ms** 返回。

> RTF 定义：合成耗时 ÷ 音频时长。小于 1 表示快于实时；0.25 = 4x 实时。

---

## 2. 架构

```text
Anx Reader
  │  POST /v1/audio/speech
  ▼
tts_server_fast.py (FastAPI, 127.0.0.1:8000)
  │  OpenAI-compatible JSON
  │  cache / dedup / punctuation fast-path / token cap
  ▼
FasterQwen3TTS (faster-qwen3-tts)
  │  CUDA Graph: talker graph + code predictor graph
  ▼
Qwen3-TTS
  ├─ 1.7B-CustomVoice  → 9 个预置音色 + instruct 风格控制
  ├─ 1.7B-Base         → 3~15s 参考音克隆（x-vector / ICL）
  └─ 0.6B-Base         → 更轻量（但本项目实测并不更快）
  │
  ▼
24kHz 波形 → ffmpeg → MP3/WAV → Anx 播放
```

---

## 3. 为什么基线慢，CUDA Graph 为什么快

Qwen3-TTS 是 12Hz 多码本自回归 TTS：

- 每秒 12.5 个时间帧；
- 每帧要经过 Talker（主 LLM）、Code Predictor（子码本预测器）、采样、KV cache 更新；
- 社区统计每个 decode step 约 **500 次微小 CUDA kernel launch**；
- `batch_size=1` 时每个 kernel 很小，**GPU 算得比 CPU 发指令快**，4090 大量时间在等 Python/launch。

我们实测排除了其他背锅项：

- 参数 dtype = `bfloat16`，0.6B 显存峰值约 2.5GB，不是 FP32；
- 参数在 `cuda:0`，没有 CPU offload；
- TF32 已开启，对 bf16 矩阵乘无实质影响；
- `max_new_tokens` 从 8192 降到 512/256，RTF 没有稳定改善；
- 0.6B 换成 1.7B 的 1/3 计算量，RTF 仍是 ~2.1。

CUDA Graph 的做法：

1. 预分配固定地址的静态 KV cache（`max_seq_len=2048`）和 mask/buffer；
2. warmup 后，在 `torch.cuda.graph` 中捕获一帧解码的 kernel 序列、指针和依赖；
3. 每帧只调用一次 `graph.replay()`，GPU 连续执行几百个 kernel，中间没有 Python 调度。

社区在 4090 上报告约 5~6x；本项目从 RTF 2.0 降到 0.25，约 8x（文本/音色/参数不同，量级一致）。

> 关键点：加速来自 **消除 CPU→GPU 调度空转**，不是量化、剪枝或换更小模型。FlashAttention 不是必需，SDPA 即可。

---

## 4. 目录

```text
.
├─ tts_server_fast.py      # 主服务：faster-qwen3-tts + CUDA Graph + OpenAI API + 缓存/去重
├─ tts_server.py           # 官方 qwen-tts 的回退版（慢，仅参考）
├─ read_book.py            # 离线整本/分章渲染：切章、分块、断点续跑、合并、MP3
├─ smoke_test.py           # 单句克隆冒烟测试
├─ bench.py                # 不同解码参数/模型的 RTF 对比
├─ diag_speed.py           # 精度/设备/TF32/token cap 诊断
├─ fast_test.py            # FasterQwen3TTS + CustomVoice 的基准
├─ clone_test.py           # 参考音克隆测试（x-vector / ICL）
├─ make_voices.py          # VoiceDesign 生成御姐音候选
├─ make_custom_voices.py   # CustomVoice 预置音色试听
├─ compare_06b.py          # 0.6B CustomVoice vs 0.6B Base 克隆
├─ voices/
│  ├─ voices_custom.json   # CustomVoice 音色配置（speaker + instruct）
│  └─ voices_clone.json    # Base 克隆音色配置（参考音 + 转写/ x-vector）
├─ start_tts_server.bat    # 启动克隆音色服务
├─ start_tts_server_custom.bat # 启动 CustomVoice 服务
├─ READERS.md              # Anx / Readest / Koodo 等阅读器接入说明
└─ books/sample.txt        # 中性的切章/分块示例文本
```

模型、环境、音频、输出都不进仓库。

---

## 5. 环境安装（Windows）

### 5.1 前置

- Windows 11
- NVIDIA GPU（建议 ≥8GB 显存；本项目在 4090 上测试）
- NVIDIA 驱动
- Python 3.12（conda 或 venv）
- ffmpeg（`ffmpeg -version` 可用）
- Git

### 5.2 基础环境（官方 qwen-tts + torch）

```bat
conda create -p C:\path\to\tts\env python=3.12 -y
conda activate C:\path\to\tts\env
python -m pip install -U pip
```

安装 CUDA 版 torch。官方源在部分网络下会 TLS 失败，可改用国内镜像的 wheel：

```bat
python -m pip install torch==2.9.1 torchaudio==2.9.1 ^
  --index-url https://download.pytorch.org/whl/cu126
```

如果 `download.pytorch.org` 报 `SSL: UNEXPECTED_EOF_WHILE_READING`，从镜像下载对应 wheel 后本地安装：

```text
torch-2.9.1+cu126-cp312-cp312-win_amd64.whl
torchaudio-2.9.1+cu126-cp312-cp312-win_amd64.whl
```

```bat
python -m pip install torch-2.9.1+cu126-cp312-cp312-win_amd64.whl
python -m pip install torchaudio-2.9.1+cu126-cp312-cp312-win_amd64.whl
```

安装 qwen-tts 及其依赖：

```bat
python -m pip install qwen-tts==0.1.1 --no-deps
python -m pip install transformers==4.57.3 accelerate==1.12.0 ^
  gradio librosa soundfile sox onnxruntime einops modelscope
```

验证：

```bat
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### 5.3 fast 环境（faster-qwen3-tts / CUDA Graph）

不要和基础环境混装。用 venv + `--system-site-packages` 复用已经装好的 torch，只隔离 fast 依赖：

```bat
python -m venv env_fast --system-site-packages
env_fast\Scripts\python.exe -m pip install -U pip
env_fast\Scripts\python.exe -m pip install faster-qwen3-tts==0.5.4
env_fast\Scripts\python.exe -m pip install transformers==5.15.1
```

说明：

- `faster-qwen3-tts==0.5.4` 会拉 `qwen-tts-hf` 和 `transformers 5.24`；
- 但 `qwen-tts-hf 0.1.1.post1` 在 5.24 下会因 `MimiModel.upsample` / `decoder_transformer` 只读 property、`rope_theta` 缺失而失败；
- 因此把 `transformers` 钉到 **5.15.1**；
- `tts_server_fast.py` 在导入 faster 前对 `Qwen3TTSTokenizerV2Encoder` 做了两个属性的覆盖补丁；测试脚本也带同样补丁。

### 5.4 模型

从 ModelScope（国内推荐）下载：

```bat
env\Scripts\modelscope.exe download --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local_dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice
env\Scripts\modelscope.exe download --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --local_dir models/Qwen3-TTS-12Hz-1.7B-Base
```

可选：

```bat
env\Scripts\modelscope.exe download --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --local_dir models/Qwen3-TTS-12Hz-0.6B-Base
env\Scripts\modelscope.exe download --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --local_dir models/Qwen3-TTS-12Hz-1.7B-VoiceDesign
env\Scripts\modelscope.exe download --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local_dir models/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

> Base 模型目录内自带 `speech_tokenizer/`；单独下载 `Qwen/Qwen3-TTS-Tokenizer-12Hz` 通常不是必需。

---

## 6. 启动服务

### 6.1 克隆音色（Base，x-vector）

`voices/voices_clone.json` 示例：

```json
{
  "my_voice": {
    "ref_audio": "voices/clones/reference.wav",
    "x_vector_only": true,
    "language": "Chinese"
  }
}
```

启动：

```bat
start_tts_server.bat
```

等价命令：

```bat
env_fast\Scripts\python.exe tts_server_fast.py ^
  --port 8000 ^
  --model-dir models\Qwen3-TTS-12Hz-1.7B-Base ^
  --voices voices\voices_clone.json ^
  --voice my_voice
```

### 6.2 CustomVoice 预置音色 + instruct

```bat
start_tts_server_custom.bat
```

等价命令：

```bat
env_fast\Scripts\python.exe tts_server_fast.py ^
  --port 8000 ^
  --model-dir models\Qwen3-TTS-12Hz-1.7B-CustomVoice ^
  --voices voices\voices_custom.json ^
  --voice vivian_low
```

### 6.3 健康检查

```bat
curl http://127.0.0.1:8000/health
```

期望类似：

```json
{"ok":true,"model_type":"custom_voice","backend":"faster-qwen3-tts","voices":["vivian_low"]}
```

---

## 7. Anx Reader 配置

设置 → 朗读 / Narrate：

| 项 | 填写 |
|---|---|
| TTS 服务 | `OpenAI` |
| URL | `http://127.0.0.1:8000/v1/audio/speech` |
| API Key | 随便填（服务不校验） |
| Model | `qwen3-tts` |
| Voice | `my_voice` 或 `vivian_low`（未知名字会回落到默认音色） |
| Instructions | 留空 |

说明：

- Anx 会自动往 `instructions` 里追加 `Please speak at a speed of 0.60x.` 之类的句子；
- 本服务默认**忽略** instructions，不会把 `atempo=0.6` 应用到音频；
- 只有启动时加 `--use-instruction-speed` 才会真的按它调速（不建议，Anx 默认 0.6 会拖慢）；
- 想正常语速，把 Anx 的朗读速度调到 1.0x。

更多阅读器（Readest / Koodo / Legado）见 `READERS.md`。

---

## 8. 音色配置

### 8.1 CustomVoice

`voices/voices_custom.json`：

```json
{
  "vivian_low": {
    "speaker": "Vivian",
    "instruct": "Speak in a low-pitched, deep, dark, husky, breathy mature female voice, contralto range, chest resonance, minimal brightness, medium pace, close to the microphone.",
    "language": "Chinese"
  }
}
```

要点：

- `instruct` 用**声学描述**（low-pitched / breathy / husky / pace / pauses），比“温柔、暧昧、御姐”这类文学词更有效；
- Qwen3-TTS 的 1.7B CustomVoice 支持 instruct；**0.6B CustomVoice 会忽略 instruct**；
- 英文声学标签通常更精确，但不是绝对；建议同一段文本 A/B 中英文；
- 更露骨的性呻吟/性高潮内容不在本项目的支持范围内。

### 8.2 Base 克隆

`voices/voices_clone.json`：

```json
{
  "my_voice": {
    "ref_audio": "voices/clones/reference.wav",
    "ref_text_file": "voices/clones/reference.txt",
    "language": "Chinese"
  }
}
```

两种模式：

- **ICL**：`ref_audio` + 逐字准确的 `ref_text`，相似度通常更好；
- **x-vector**：`x_vector_only: true`，不需要转写，跨语言更稳；本项目实测有时比 ICL 更像。

参考音建议：

- 5~15 秒干净人声，单人、无音乐/混响/噪声；
- 音量归一化（例如 `volume=15dB,highlimiter`），不要削波；
- 转写必须逐字匹配；多字/少字/前奏都会让 ICL 变差；
- 只克隆你本人或你有明确授权的声音。

---

## 9. 踩坑清单（重点）

### 9.1 下载与环境

- **`download.pytorch.org` TLS 失败**：`SSL: UNEXPECTED_EOF_WHILE_READING`；改用阿里云/SJTU 的 `pytorch-wheels` 镜像，或分段下载 wheel 后 `pip install` 本地文件。
- **PyPI 慢**：使用腾讯/阿里 PyPI 镜像；ModelScope 下载模型通常比 HuggingFace 稳。
- **`pynini` / `WeTextProcessing`**：官方 qwen-tts 的文本前端在 Windows 上容易出问题；本项目主要用 CustomVoice/Base + 直接文本，未依赖它。
- **SoX 警告**：`sox` 二进制缺失只会打印警告，不影响本项目推理。
- **FlashAttention 不是必需**：faster-qwen3-tts 用纯 CUDA Graph，不需要 flash-attn；SDPA 即可。
- **transformers 5.24 兼容性**：`MimiModel.upsample` / `decoder_transformer` 变成只读 property，`MimiEncoderConfig` 没有 `rope_theta`；钉 `transformers==5.15.1`，并在导入 faster 前覆盖这两个属性。

### 9.2 性能

- **bf16/显存不是瓶颈**：参数 dtype 是 bf16，0.6B 峰值约 2.5GB；不要被“显存 8GB 就是 FP32”误导。
- **0.6B 不比 1.7B 快**：瓶颈是逐 token 的 CPU/launch，不是 FLOPs；0.6B CustomVoice 还忽略 instruct。
- **max_new_tokens 不是主因**：EOS 正常触发；但 1 字请求可能跑飞，必须按文本长度限制 token（本项目 `cap = max(32, min(max_new_tokens, len(text)*6+32))`）。
- **CUDA Graph 的代价**：固定 `max_seq_len=2048`、一次只能生成一个请求、输出不逐位一致、predictor 采样在图捕获时固定；对本项目足够。

### 9.3 Anx / OpenAI 兼容

- **Anx 会追加 speed/pitch instructions**：默认 `0.60x`；服务要忽略它，否则音频被 `atempo=0.6` 拖慢。
- **Anx 并发请求会堵队列**：阅读器会预取/重试/发标点和单字；单 GPU 串行锁下，3 字请求可能等 70s。需要：
  - 同文本缓存 + in-flight 去重；
  - 标点/空白快速返回静音；
  - 按字数限制 token；
  - `/health` 异步化，避免线程池被等待 GPU 的请求占满；
  - 分块 `max_chars` 降到 250 左右。
- **Anx 的音色列表是 OpenAI 标准名**：`alloy`、`ash` 等；本地服务会把未知音色回落到默认音色，所以 Voice 填 `my_voice` 或直接选一个都能用。
- **首句等待**：本项目非流式，MP3 会等整段合成；如果要求更低首包延迟，用 faster-qwen3-tts 自带的 WAV/PCM 流式示例，或参考 `malaiwah/qwen3-tts-server` 的 sentence/PCM streaming。
- **长文本**：服务按 `--max-chars` 分块并顺序合成，返回前会等所有块完成；Anx 一次发整页/整章时首响会变慢。

### 9.4 克隆

- 参考音音量太低（例如 mean -41dB）会显著影响克隆；先 `volumedetect`，做增益/限幅。
- 参考音有音乐、混响、多人说话时，x-vector 可能比 ICL 更稳；ICL 需要逐字转写。
- 同一段音频，9–23s 的 x-vector 可能比 0–23s 的 ICL 更像；以试听为准，不要迷信 ICL。
- 只使用你本人或已获授权的声音；不要克隆未同意的真人。

---

## 10. 性能验证脚本

```bat
:: 设备/精度/TF32/token cap 诊断
env\python.exe diag_speed.py

:: 1.7B Base 的 CUDA Graph 基准
env_fast\Scripts\python.exe fast_test.py

:: 参考音克隆测试
env_fast\Scripts\python.exe clone_test.py

:: 0.6B vs 1.7B / CustomVoice vs Base
env\python.exe bench.py --model-dir models\Qwen3-TTS-12Hz-0.6B-Base
```

---

## 11. 相关项目

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) — 模型与官方推理代码（Apache-2.0）
- [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) — CUDA Graph 加速内核（本项目核心依赖）
- [malaiwah/qwen3-tts-server](https://github.com/malaiwah/qwen3-tts-server) — CustomVoice 预置音色 + 句子/PCM 流式的完整服务
- [dingausmwald/Qwen3-TTS-Openai-Fastapi](https://github.com/dingausmwald/Qwen3-TTS-Openai-Fastapi) — streaming + voice library
- [pasky/Qwen3-TTS-Openai-Fastapi](https://github.com/pasky/Qwen3-TTS-Openai-Fastapi) — 完整 OpenAI 服务（官方/vLLM 后端）
- [Anx Reader](https://github.com/Anxcye/anx-reader) — 支持 OpenAI 兼容 TTS 的阅读器

---

## 12. 已知限制

- 本项目服务是**非流式**：MP3 整段返回；WAV/PCM 流式可参考上述项目。
- 单 GPU、单模型、串行锁；4x 实时足够阅读，但没有 batching/多 worker。
- CUDA Graph 依赖固定的 `max_seq_len` 和分块；超长文本需调 `--max-chars`。
- Windows + transformers 5.15 的补丁是必要的；Linux/WSL 可能需要调整。
- 代码按“能跑、能复现”为目标，没有做鉴权；只绑定 `127.0.0.1`，不要直接暴露公网。

## 13. License / 免责声明

- 本仓库脚本以 MIT 发布；Qwen3-TTS 模型/代码、faster-qwen3-tts、Anx Reader 分别遵循其各自许可证。
- 只克隆你本人或你有明确授权的声音；不要用于冒充、诈骗或未经同意的真人声音复制。
- 本项目不提供露骨性内容的生成能力。
