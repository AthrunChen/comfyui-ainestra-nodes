# comfyui-ainestra-nodes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](./pyproject.toml)

Unified **ComfyUI** custom nodes for **LLM prompt enhancement (with 429/5xx automatic model failover)**, **Image generation (`IMAGE` tensor)**, **pre-flight Video cost estimation & async rendering**, **async Music generation (`X-Max-Cost` budget cap + `Idempotency-Key`)**, **async 3D mesh generation**, and **live public model catalog lookup** — all powered by a single [Ainestra Cloud](https://ainestracloud.com/?utm_source=github&utm_medium=oss&utm_campaign=comfyui-ainestra-nodes) API key.

> **Live Pricing & Coding Agent Handbook**: [https://athrunchen.github.io/ai-api-pricing-and-coding-agent-handbook/](https://athrunchen.github.io/ai-api-pricing-and-coding-agent-handbook/)  
> **API Documentation**: [docs.ainestracloud.com](https://docs.ainestracloud.com/?utm_source=github&utm_medium=oss&utm_campaign=comfyui-ainestra-nodes)

---

## Included Nodes (`Ainestra Cloud` Category · 7 Nodes)

| Node Class | Display Name | Endpoint | Frontier Defaults & Guardrails | Outputs |
| --- | --- | --- | --- | --- |
| `AinestraPromptEnhancer` | Ainestra Prompt Enhancer (LLM + Failover) | `POST /v1/chat/completions` | Claude 5.6 / GPT-6.3 / Gemini 4 / DeepSeek V4 + automatic 429/5xx `fallback_model` | `enhanced_prompt` (`STRING`) |
| `AinestraImageGenerate` | Ainestra Image Generate | `POST /v1/images/generations` | `gpt-image-2.6-sunburst`, `gemini-nano-banana-3`, `seedream-5.5` | `image` (`IMAGE`), `revised_prompt`, `image_url` |
| `AinestraVideoEstimate` | Ainestra Video Cost Estimate | `POST /v1/videos/estimate` | Pre-flight cost check (`seedance-2.0-mini-720p`, `kling-v3-pro`, `Veo-3.1-lite-1080P`) | `estimate_json`, `summary` |
| `AinestraVideoGenerate` | Ainestra Video Generate (Async) | `POST /v1/videos` + polling | Optional `Idempotency-Key` dedup protection | `video_url`, `task_id`, `status_json` |
| `AinestraMusicGenerate` | Ainestra Music Generate (Async) | `POST /v1/music/generations` + `/v1/music/tasks/{id}` | `suno-v6`, `flowmusic-v1`, `minimax-music-2.6` + `X-Max-Cost` & `Idempotency-Key` | `audio_url`, `task_id`, `status_json` |
| `Ainestra3DGenerate` | Ainestra 3D Asset Generate (Async) | `POST /v1/3d/generations` + `/v1/3d/tasks/{id}` | `tripo-h-v3.1-text-to-3d`, `tripo-p-p2`, `hitem3d-v2`, `trellis` + `X-Max-Cost` | `model_url`, `task_id`, `status_json` |
| `AinestraPublicCatalog` | Ainestra Public Model Catalog | `GET /api/v1/pricing/public` | Zero API key required | `catalog_json`, `model_list` |

---

## Installation

### Option 1: Official ComfyUI-Manager (Recommended · 1-Click)

Listed in the official [ComfyUI-Manager](https://github.com/Comfy-Org/ComfyUI-Manager) registry:

1. Open **Manager → Custom Nodes Manager** inside ComfyUI.
2. Search for **`Ainestra`** (`Ainestra Cloud Multimodal & LLM Nodes`).
3. Click **Install** and restart ComfyUI.

### Option 2: Direct Git Clone into `ComfyUI/custom_nodes`

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/AthrunChen/comfyui-ainestra-nodes.git
```

No extra `pip install` packages are required — this pack uses Python's standard library for HTTP and ComfyUI's built-in `Pillow`, `numpy`, and `torch` for tensor conversion.

### Configure Your API Key Safely (Recommended)

Export `AINESTRA_API_KEY` before launching ComfyUI so you never save credentials inside exported workflow `.json` files:

```bash
export AINESTRA_API_KEY="your_api_key_here"
python main.py
```

Supports both single-group keys and multi-group aggregated keys (`<route_slug>/<model>`, e.g. `claude-max/claude-opus-5-6`, `music/suno-v6`, `3d/tripo-h-v3.1-text-to-3d`). Need a key? Create one at [Ainestra Cloud](https://ainestracloud.com/?utm_source=github&utm_medium=oss&utm_campaign=comfyui-ainestra-nodes).

### Endpoint & Asset Security Model

- All API calls use **HTTPS only** against `https://api.ainestracloud.com` by default; workflows cannot override the target host or send `AINESTRA_API_KEY` to untrusted endpoints.
- Generated image downloads enforce **HTTPS only** on approved service hosts (`api.ainestracloud.com`, `cdn.ainestracloud.com`) and block unsafe or cross-host redirects.
- Operators running an internal HTTPS proxy may optionally set `AINESTRA_BASE_URL` (HTTPS only) and `AINESTRA_ALLOWED_ASSET_HOSTS` in the ComfyUI server environment.

---

## 1-Click Drag-and-Drop Production Workflows (`workflows/` · 6 Templates)

Drag and drop any JSON file from [`workflows/`](./workflows/) straight onto your ComfyUI canvas, set `AINESTRA_API_KEY`, and click **Queue Prompt**:

- [`workflows/commercial_mv_multi_shot_studio.json`](./workflows/commercial_mv_multi_shot_studio.json) — **Full Commercial MV & Product Launch Studio (4-Modality)**: `AinestraPromptEnhancer` (`gpt-6.3-astra` with `deepseek-v4.1-flash` failover) → 16:9 Hero Frame (`gpt-image-2.6-flare`) + Pre-flight Cost Quote & 1080p Async Video (`Veo-3.1-lite-1080P`) + Parallel Commercial Beat (`flowmusic-v1`, `$0.50` cap) + 3D Prop Mesh (`tripo-p-p2`, `$1.00` cap)
- [`workflows/short_drama_storyboard_to_video_bgm.json`](./workflows/short_drama_storyboard_to_video_bgm.json) — **Short-Drama Full Pipeline**: `AinestraPromptEnhancer` (`claude-sonnet-5-6` with `deepseek-v4.1-flash` 429 failover) → 9:16 Keyframe (`gpt-image-2.6-sunburst`) → Cost Estimate → 1080p Async Video (`kling-v3-pro`) + Parallel Noir BGM (`suno-v6`, `$0.50` `X-Max-Cost` budget cap)
- [`workflows/commercial_poster_to_3d_asset.json`](./workflows/commercial_poster_to_3d_asset.json) — **Commercial Poster to 3D GLB**: `AinestraPromptEnhancer` (`gpt-6.2-sol` → `gemini-3.8-flash` failover) → Studio Poster (`gemini-nano-banana-3`) → Async 3D GLB Mesh (`tripo-h-v3.1-text-to-3d`, `$1.00` `X-Max-Cost` cap)
- [`workflows/prompt_to_image.json`](./workflows/prompt_to_image.json) — `AinestraPromptEnhancer` (`deepseek-v4-pro`) → `AinestraImageGenerate` (`gpt-image-2.6-sunburst`) → `SaveImage`
- [`workflows/estimate_and_generate_video.json`](./workflows/estimate_and_generate_video.json) — Pre-flight cost estimate via `AinestraVideoEstimate` paired with async polling `AinestraVideoGenerate` (`seedance-2.0-mini-720p`)
- [`workflows/public_pricing_inspector.json`](./workflows/public_pricing_inspector.json) — Zero-auth `AinestraPublicCatalog` node inspecting live public models

---

## 中文快速安装与一键工作流说明

1. **官方 ComfyUI-Manager 一键安装（推荐）**：在 ComfyUI 中打开 **Manager → Custom Nodes Manager**，搜索 **`Ainestra`** 点击 **Install** 并重启即可（已正式收录至官方 `ComfyUI-Manager`）。或手动克隆至 `custom_nodes` 目录（零第三方 pip 依赖）：
   ```bash
   git clone https://github.com/AthrunChen/comfyui-ainestra-nodes.git
   ```
2. 推荐通过环境变量设置 `AINESTRA_API_KEY`（支持单分组 Key 与多分组聚合 Key `<route_slug>/<model>`），避免导出的工作流 JSON 携带明文密钥。
3. 直接拖入 `workflows/` 下的 6 套现成模板即可运行：**全模态商业 MV 工厂（生图 + Veo 3.1 视频 + FlowMusic 配乐 + Tripo 3D）**、**短剧分镜生图 + 估价出视频 + 同步生成 Suno 配乐**、**电商海报一键转 3D GLB 模型**、**429 自动降级提示词扩写**，全部内置 `X-Max-Cost` 预算上限与 `Idempotency-Key` 防重保护。

---

## Run Offline Tests Locally

```bash
python3 -m unittest discover -s tests -v
```

---

## Related Open-Source Tools

- [ai-api-pricing-and-coding-agent-handbook](https://github.com/AthrunChen/ai-api-pricing-and-coding-agent-handbook) — Live pricing handbook & GitHub Pages mirror
- [multimodal-ai-workflow-playbook](https://github.com/AthrunChen/multimodal-ai-workflow-playbook) — Image, Video, Music & 3D workflow playbook
- [ainestra-multimodal-mcp](https://github.com/AthrunChen/ainestra-multimodal-mcp) — Official MCP Registry server for Image, Video, Music & 3D generation
- [dify-plugin-ainestra](https://github.com/AthrunChen/dify-plugin-ainestra) — Official Dify Marketplace Model Provider + 1-click DSL templates
- [n8n-nodes-ainestra](https://github.com/AthrunChen/n8n-nodes-ainestra) — n8n community node & 7 zero-install workflow templates
