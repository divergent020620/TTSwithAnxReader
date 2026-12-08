# 能接本地 Qwen3-TTS 的阅读器

## 结论

| 阅读器 | 自定义 TTS | 平台 | 说明 |
|---|---|---|---|
| **Anx Reader** | ✅ OpenAI 兼容接口，免费 | Windows / macOS / Linux / Android / iOS | 免费首选，填完整 `/v1/audio/speech` URL |
| **Readest** | ✅ OpenAI 兼容，但需付费解锁 | 全平台 | Custom TTS Services 属于 Plus/Pro 或一次性 Full Customization |
| **Koodo Reader** | ✅ TTS 插件 / 移动端 Add TTS API | Windows / macOS / Linux / Web / Android | 免费，插件灵活；多角色朗读需 Pro |
| **Calibre** | ❌ 仅 Piper / Kokoro / 系统语音 | Windows / macOS / Linux | 不适合接本地自定义模型 |
| **Thorium Reader** | ❌ 系统 / Web Speech | Windows / macOS / Linux | 不适合 |
| **开源阅读 Legado** | ✅ OpenAI TTS API | Android | 手机端首选 |
| **MultiTTS / TTS Server Android** | ✅ 可把 OpenAI TTS 注册为系统 TTS | Android | 供 Moon+、安读等调用 |

## 本地服务

启动：

```bat
cd /d C:\path\to\TTS
env_fast\Scripts\python.exe tts_server_fast.py --port 8000 --model-dir models\Qwen3-TTS-12Hz-1.7B-CustomVoice --voices voices\voices_custom.json --voice vivian_yujie
```

自检：

```bat
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" -d "{\"model\":\"qwen3-tts\",\"input\":\"你好，这是本地语音测试。\",\"voice\":\"huihui\",\"response_format\":\"wav\"}" -o test.wav
```

端点：

- `POST /v1/audio/speech` — 请求体：`model` / `input` / `voice` / `response_format` / `speed`
- `GET /v1/audio/voices` — 返回配置里的音色列表
- `GET /health`

## Anx Reader（免费首选）

设置 → 朗读：

- TTS 服务：`OpenAI`
- URL：`http://127.0.0.1:8000/v1/audio/speech`（Anx 不会自动补 `/audio/speech`，必须填完整）
- API Key：留空或随便填
- Model：`qwen3-tts`
- Voice：`vivian_yujie`（Vivian + 御姐语气；填其他名字会自动回落到默认）
- Instructions：留空

## Readest（需付费档）

Readest 支持 Custom TTS Services，但需要 Plus / Pro，或一次性购买 Full Customization，否则该项带 Premium 标记。已有权限时：

设置 → TTS → Custom TTS Services → Add TTS Service：

- Name：`Qwen3-TTS`
- Base URL：`http://127.0.0.1:8000/v1`（Readest 会自动请求 `{Base URL}/audio/speech`）
- API Key：留空
- Model：`qwen3-tts`
- Voices：`vivian_yujie`（也可以留空让它读 `/audio/voices`）
- Format：`MP3` 或 `WAV`

## Koodo Reader（免费 / 插件）

桌面端：设置 → 插件 → Add custom plugin，粘贴自定义 TTS 插件 JSON。
移动端：设置 → API service → Add TTS API，填入 OpenAI 兼容端点。

需要的话我可以按 Koodo 插件协议生成一个 `qwen3-tts` 插件 JSON。

## 手机端

- **开源阅读（Legado）**：朗读引擎选 OpenAI TTS API，填 `http://<电脑局域网IP>:8000/v1/audio/speech`
- **Koodo 移动端**：Settings → API service → Add TTS API
- **MultiTTS / TTS Server Android**：把 OpenAI TTS 接口包装成系统 TTS，再给任意阅读器用

> 手机访问时把服务启动为 `--host 0.0.0.0`，并确保 Windows 防火墙放行 8000 端口。
