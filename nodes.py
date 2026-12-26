"""ComfyUI custom nodes for Ainestra Cloud unified multimodal APIs (LLM, Image, Video, Music, 3D)."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Tuple

from .ainestra_client import (
    DEFAULT_BASE_URL,
    AinestraClient,
    decode_image_to_comfy_tensor,
)

CATEGORY = "Ainestra Cloud"

DEFAULT_TEXT_MODELS = [
    "claude-opus-5-6",
    "claude-sonnet-5-6",
    "gpt-6.3-astra",
    "gpt-6.2-sol",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "deepseek-v4-pro",
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "kimi-k3",
    "kimi-k2.7-code",
    "qwen-3.8-max",
    "minimax-m3",
    "claude-fable-5",
]


class AinestraPromptEnhancer:
    """Expand short visual ideas into production-ready prompts with optional 429/5xx failover."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "cyberpunk rain alley at dusk"}),
                "model": (DEFAULT_TEXT_MODELS, {"default": "deepseek-v4-pro"}),
                "style_preset": (
                    ["cinematic-photo", "anime-keyframe", "product-studio", "3d-octane", "short-drama", "custom"],
                    {"default": "cinematic-photo"},
                ),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.5, "step": 0.05}),
                "max_tokens": ("INT", {"default": 300, "min": 32, "max": 2048}),
            },
            "optional": {
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
                "fallback_model": ("STRING", {"default": "deepseek-v4.1-flash"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "enhance"
    CATEGORY = CATEGORY

    def enhance(
        self,
        prompt: str,
        model: str,
        style_preset: str,
        temperature: float,
        max_tokens: int,
        system_prompt: str = "",
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        fallback_model: str = "",
        _client: AinestraClient | None = None,
    ) -> Tuple[str]:
        client = _client or AinestraClient(base_url=base_url, api_key=api_key)
        sys_msg = system_prompt.strip() or (
            f"Rewrite the user's idea into one concise, vivid visual prompt in '{style_preset}' style "
            "specifying subject, lighting, lens/camera framing, and texture. Return only the prompt."
        )
        enhanced, _ = client.chat_completion(
            prompt=prompt,
            system_prompt=sys_msg,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            fallback_model=fallback_model,
        )
        return (enhanced,)


class AinestraImageGenerate:
    """Generate images via OpenAI-compatible /v1/images/generations and output a ComfyUI IMAGE tensor."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "minimalist studio photograph of ceramic coffee cup"}),
                "model": ("STRING", {"default": "gpt-image-2.6-sunburst"}),
                "size": (["1024x1024", "1024x1536", "1536x1024"], {"default": "1024x1024"}),
                "quality": (["standard", "high"], {"default": "standard"}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "revised_prompt", "image_url")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        prompt: str,
        model: str,
        size: str,
        quality: str,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        _client: AinestraClient | None = None,
        _decoder: Callable[[bytes], Any] = decode_image_to_comfy_tensor,
    ) -> Tuple[Any, str, str]:
        client = _client or AinestraClient(base_url=base_url, api_key=api_key)
        raw_bytes, revised, url = client.generate_image(
            prompt=prompt,
            model=model,
            size=size,
            quality=quality,
        )
        tensor = _decoder(raw_bytes)
        return (tensor, revised, url)


class AinestraVideoEstimate:
    """Pre-flight cost estimate before submitting an async video generation job."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "slow drone orbit over misty alpine lake at sunrise"}),
                "model": ("STRING", {"default": "seedance-2.0-mini-720p"}),
                "duration_seconds": ("INT", {"default": 5, "min": 2, "max": 30}),
                "aspect_ratio": (["16:9", "9:16", "1:1", "4:3", "3:4"], {"default": "16:9"}),
                "resolution": (["480p", "720p", "1080p"], {"default": "720p"}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("estimate_json", "summary")
    FUNCTION = "estimate"
    CATEGORY = CATEGORY

    def estimate(
        self,
        prompt: str,
        model: str,
        duration_seconds: int,
        aspect_ratio: str,
        resolution: str,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        _client: AinestraClient | None = None,
    ) -> Tuple[str, str]:
        client = _client or AinestraClient(base_url=base_url, api_key=api_key)
        res = client.estimate_video(
            prompt=prompt,
            model=model,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
        )
        summary = f"model={model} duration={duration_seconds}s ratio={aspect_ratio} res={resolution}"
        if isinstance(res, dict) and "estimated_cost" in res:
            summary += f" est_cost={res['estimated_cost']}"
        return (json.dumps(res, ensure_ascii=False, indent=2), summary)


class AinestraVideoGenerate:
    """Submit an async video task via /v1/videos and poll until completion."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "slow drone orbit over misty alpine lake at sunrise"}),
                "model": ("STRING", {"default": "seedance-2.0-mini-720p"}),
                "duration_seconds": ("INT", {"default": 5, "min": 2, "max": 30}),
                "aspect_ratio": (["16:9", "9:16", "1:1", "4:3", "3:4"], {"default": "16:9"}),
                "resolution": (["480p", "720p", "1080p"], {"default": "720p"}),
                "poll_interval_sec": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 30.0, "step": 1.0}),
                "max_polls": ("INT", {"default": 60, "min": 1, "max": 240}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
                "idempotency_key": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "task_id", "status_json")
    FUNCTION = "generate_video"
    CATEGORY = CATEGORY

    def generate_video(
        self,
        prompt: str,
        model: str,
        duration_seconds: int,
        aspect_ratio: str,
        resolution: str,
        poll_interval_sec: float,
        max_polls: int,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        idempotency_key: str = "",
        _client: AinestraClient | None = None,
    ) -> Tuple[str, str, str]:
        client = _client or AinestraClient(base_url=base_url, api_key=api_key)
        res = client.generate_video_async(
            prompt=prompt,
            model=model,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            poll_interval=poll_interval_sec,
            max_polls=max_polls,
            idempotency_key=idempotency_key,
        )
        video_url = str(res.get("video_url") or res.get("url") or (res.get("output") or {}).get("url") or "")
        task_id = str(res.get("id") or res.get("task_id") or "")
        return (video_url, task_id, json.dumps(res, ensure_ascii=False, indent=2))


class AinestraMusicGenerate:
    """Submit an async music generation job via /v1/music/generations with budget & idempotency guardrails."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "cinematic synthwave tension underscore for short drama"}),
                "model": ("STRING", {"default": "suno-v6"}),
                "instrumental": ("BOOLEAN", {"default": True}),
                "poll_interval_sec": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 30.0, "step": 1.0}),
                "max_polls": ("INT", {"default": 60, "min": 1, "max": 240}),
            },
            "optional": {
                "style_tags": ("STRING", {"default": "cinematic, synthwave, atmospheric"}),
                "max_cost_usd": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 100.0, "step": 0.05}),
                "idempotency_key": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("audio_url", "task_id", "status_json")
    FUNCTION = "generate_music"
    CATEGORY = CATEGORY

    def generate_music(
        self,
        prompt: str,
        model: str,
        instrumental: bool,
        poll_interval_sec: float,
        max_polls: int,
        style_tags: str = "",
        max_cost_usd: float = 0.0,
        idempotency_key: str = "",
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        _client: AinestraClient | None = None,
    ) -> Tuple[str, str, str]:
        client = _client or AinestraClient(base_url=base_url, api_key=api_key)
        audio_url, task_id, done = client.generate_music_async(
            prompt=prompt,
            model=model,
            instrumental=instrumental,
            style_tags=style_tags,
            max_cost_usd=max_cost_usd,
            idempotency_key=idempotency_key,
            poll_interval=poll_interval_sec,
            max_polls=max_polls,
        )
        return (audio_url, task_id, json.dumps(done, ensure_ascii=False, indent=2))


class Ainestra3DGenerate:
    """Submit an async 3D mesh generation job via /v1/3d/generations (Tripo / Hitem3D / Trellis)."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "stylized matte ceramic espresso cup with brass handle"}),
                "model": ("STRING", {"default": "tripo-h-v3.1-text-to-3d"}),
                "poll_interval_sec": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 30.0, "step": 1.0}),
                "max_polls": ("INT", {"default": 60, "min": 1, "max": 240}),
            },
            "optional": {
                "image_url": ("STRING", {"default": ""}),
                "max_cost_usd": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.05}),
                "idempotency_key": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("model_url", "task_id", "status_json")
    FUNCTION = "generate_3d"
    CATEGORY = CATEGORY

    def generate_3d(
        self,
        prompt: str,
        model: str,
        poll_interval_sec: float,
        max_polls: int,
        image_url: str = "",
        max_cost_usd: float = 0.0,
        idempotency_key: str = "",
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        _client: AinestraClient | None = None,
    ) -> Tuple[str, str, str]:
        client = _client or AinestraClient(base_url=base_url, api_key=api_key)
        model_url, task_id, done = client.generate_3d_async(
            prompt=prompt,
            model=model,
            image_url=image_url,
            max_cost_usd=max_cost_usd,
            idempotency_key=idempotency_key,
            poll_interval=poll_interval_sec,
            max_polls=max_polls,
        )
        return (model_url, task_id, json.dumps(done, ensure_ascii=False, indent=2))


class AinestraPublicCatalog:
    """Fetch live public models & pricing without requiring an API key."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {},
            "optional": {
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("catalog_json", "model_list")
    FUNCTION = "fetch_catalog"
    CATEGORY = CATEGORY

    def fetch_catalog(
        self,
        base_url: str = DEFAULT_BASE_URL,
        _client: AinestraClient | None = None,
    ) -> Tuple[str, str]:
        client = _client or AinestraClient(base_url=base_url)
        catalog = client.fetch_public_pricing()
        names = "\n".join(m["name"] for m in catalog.get("models", []))
        return (json.dumps(catalog, ensure_ascii=False, indent=2), names)


NODE_CLASS_MAPPINGS = {
    "AinestraPromptEnhancer": AinestraPromptEnhancer,
    "AinestraImageGenerate": AinestraImageGenerate,
    "AinestraVideoEstimate": AinestraVideoEstimate,
    "AinestraVideoGenerate": AinestraVideoGenerate,
    "AinestraMusicGenerate": AinestraMusicGenerate,
    "Ainestra3DGenerate": Ainestra3DGenerate,
    "AinestraPublicCatalog": AinestraPublicCatalog,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AinestraPromptEnhancer": "Ainestra Prompt Enhancer (LLM + Failover)",
    "AinestraImageGenerate": "Ainestra Image Generate",
    "AinestraVideoEstimate": "Ainestra Video Cost Estimate",
    "AinestraVideoGenerate": "Ainestra Video Generate (Async)",
    "AinestraMusicGenerate": "Ainestra Music Generate (Async)",
    "Ainestra3DGenerate": "Ainestra 3D Asset Generate (Async)",
    "AinestraPublicCatalog": "Ainestra Public Model Catalog",
}
