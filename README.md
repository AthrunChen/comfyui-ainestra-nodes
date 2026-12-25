# comfyui-ainestra-nodes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](./pyproject.toml)

Unified **ComfyUI** custom nodes for multi-model LLM prompt enhancement, OpenAI-compatible image generation (`IMAGE` tensor output), pre-flight video cost estimation, async video rendering, and live public model catalog lookup through a single [Ainestra Cloud](https://ainestracloud.com/?utm_source=github&utm_medium=oss&utm_campaign=comfyui-ainestra-nodes) API key.

> **Live Pricing & Coding Agent Handbook**: [https://athrunchen.github.io/ai-api-pricing-and-coding-agent-handbook/](https://athrunchen.github.io/ai-api-pricing-and-coding-agent-handbook/)  
> **API Documentation**: [docs.ainestracloud.com](https://docs.ainestracloud.com/?utm_source=github&utm_medium=oss&utm_campaign=comfyui-ainestra-nodes)

---

## Included Nodes (`Ainestra Cloud` Category)

| Node Class | Display Name | Endpoint | Outputs |
| --- | --- | --- | --- |
| `AinestraPromptEnhancer` | Ainestra Prompt Enhancer (LLM) | `POST /v1/chat/completions` | `enhanced_prompt` (`STRING`) |
| `AinestraImageGenerate` | Ainestra Image Generate | `POST /v1/images/generations` | `image` (`IMAGE`), `revised_prompt`, `image_url` |
| `AinestraVideoEstimate` | Ainestra Video Cost Estimate | `POST /v1/videos/estimate` | `estimate_json`, `summary` |
| `AinestraVideoGenerate` | Ainestra Video Generate (Async) | `POST /v1/videos` + polling | `video_url`, `task_id`, `status_json` |
| `AinestraPublicCatalog` | Ainestra Public Model Catalog | `GET /api/v1/pricing/public` (no key required) | `catalog_json`, `model_list` |

---

## Installation

### Option 1: Direct Git Clone into `ComfyUI/custom_nodes`

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/AthrunChen/comfyui-ainestra-nodes.git
```

No extra `pip install` packages are required — this pack uses Python's standard library for HTTP and ComfyUI's built-in `Pillow`, `numpy`, and `torch` for tensor conversion.

### Option 2: Configure Your API Key Safely (Recommended)

Export `AINESTRA_API_KEY` before launching ComfyUI so you never save credentials inside exported workflow `.json` files:

```bash
export AINESTRA_API_KEY="your_api_key_here"
python main.py
```

Need a key? Create one at [Ainestra Cloud](https://ainestracloud.com/?utm_source=github&utm_medium=oss&utm_campaign=comfyui-ainestra-nodes).

---

## Ready-to-Import Example Workflows

Drag and drop any JSON file from [`workflows/`](./workflows/) straight onto your ComfyUI canvas:

- [`workflows/prompt_to_image.json`](./workflows/prompt_to_image.json) — `AinestraPromptEnhancer` (`deepseek-v4-pro`) → `AinestraImageGenerate` (`gpt-image-2.6`) → `SaveImage`
- [`workflows/estimate_and_generate_video.json`](./workflows/estimate_and_generate_video.json) — Pre-flight cost estimate via `AinestraVideoEstimate` paired with async polling `AinestraVideoGenerate`
- [`workflows/public_pricing_inspector.json`](./workflows/public_pricing_inspector.json) — Zero-auth `AinestraPublicCatalog` node inspecting live public models

---

## 中文快速安装说明

1. 进入 ComfyUI 的 `custom_nodes` 目录克隆本仓库：
   ```bash
   git clone https://github.com/AthrunChen/comfyui-ainestra-nodes.git
   ```
2. 零额外依赖，无需安装第三方 pip 包；推荐通过环境变量配置 `AINESTRA_API_KEY` 后重启 ComfyUI，避免在导出的工作流 JSON 中明文保存密钥。
3. 在画布右键菜单选择 **Ainestra Cloud** 分类，或直接拖入 `workflows/` 中的示例工作流即可运行文本扩写提示词、生图出 `IMAGE` 张量、视频先估价再异步生成与公开定价查询。

---

## Run Offline Tests Locally

```bash
python3 -m unittest discover -s tests -v
```

---

## Related Open-Source Tools

- [ai-api-pricing-and-coding-agent-handbook](https://github.com/AthrunChen/ai-api-pricing-and-coding-agent-handbook) — Live pricing handbook & GitHub Pages mirror
- [ainestra-multimodal-mcp](https://github.com/AthrunChen/ainestra-multimodal-mcp) — MCP server for Image, Video, Music & 3D generation
- [toonflow-media-bridge](https://github.com/AthrunChen/toonflow-media-bridge) — AI short-drama multimodal bridge & character-consistent storyboard tool
- [hyperframes-ai-assets](https://github.com/AthrunChen/hyperframes-ai-assets) — AI video/image asset generator for HTML-to-MP4 pipelines
