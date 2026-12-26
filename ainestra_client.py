"""Zero-dependency HTTP client and image/pricing helpers for Ainestra Cloud ComfyUI nodes."""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

DEFAULT_BASE_URL = "https://api.ainestracloud.com/v1"
PUBLIC_PRICING_PATH = "/api/v1/pricing/public"
SIGNUP_URL = "https://ainestracloud.com/?utm_source=github&utm_medium=oss&utm_campaign=comfyui-ainestra-nodes"
USER_AGENT = "comfyui-ainestra-nodes/1.1.0 (+https://github.com/AthrunChen/comfyui-ainestra-nodes)"
RETRYABLE_FAILOVER_CODES = {429, 500, 502, 503, 504}


class AinestraAPIError(RuntimeError):
    """Raised when an Ainestra Cloud API call fails."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def normalize_base_url(base_url: Optional[str]) -> str:
    raw = (base_url or os.environ.get("AINESTRA_BASE_URL") or DEFAULT_BASE_URL).strip()
    if not raw:
        raw = DEFAULT_BASE_URL
    return raw.rstrip("/")


def resolve_api_key(api_key: Optional[str] = None) -> str:
    key = (api_key or "").strip() or os.environ.get("AINESTRA_API_KEY", "").strip()
    if not key:
        raise AinestraAPIError(
            "Missing API key. Set the AINESTRA_API_KEY environment variable or provide api_key "
            f"in the node input. Get a key at {SIGNUP_URL}"
        )
    return key


def _default_http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise AinestraAPIError(f"HTTP {exc.code} from {url}: {err_body}", status_code=exc.code) from exc
    except urllib.error.URLError as exc:
        raise AinestraAPIError(f"Network error calling {url}: {exc.reason}") from exc


def _default_http_bytes(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raise AinestraAPIError(f"HTTP {exc.code} downloading asset from {url}", status_code=exc.code) from exc
    except urllib.error.URLError as exc:
        raise AinestraAPIError(f"Network error downloading asset from {url}: {exc.reason}") from exc


def _extract_primary_asset_url(
    status_data: Dict[str, Any],
    fallback_keys: Tuple[str, ...],
    default_asset_endpoint: str,
) -> str:
    for key in fallback_keys:
        val = status_data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    outputs = status_data.get("outputs")
    if isinstance(outputs, list):
        for item in outputs:
            if not isinstance(item, dict):
                continue
            for key in ("url", "download_url", "signed_url", "asset_url"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    output = status_data.get("output")
    if isinstance(output, dict):
        for key in ("url", "download_url", "signed_url"):
            val = output.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return default_asset_endpoint


def sanitize_public_pricing(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Keep strictly public model fields (model name, provider, platform, public rates)."""
    data = raw.get("data") if isinstance(raw.get("data"), dict) else raw
    models_in = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models_in, list):
        raise AinestraAPIError("Unexpected public pricing payload: missing models list")

    clean_models = []
    for item in models_in:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        clean_models.append(
            {
                "name": str(item["name"]).strip(),
                "provider": str(item.get("provider", "Unknown")).strip(),
                "platform": str(item.get("platform", "openai")).strip().lower(),
                "source_usd_per_million": {
                    k: item.get("source_usd_per_million", {}).get(k)
                    for k in ("input", "output", "cache_read")
                    if isinstance(item.get("source_usd_per_million"), dict)
                    and item["source_usd_per_million"].get(k) is not None
                },
                "gateway_cny_per_million": {
                    k: item.get("gateway_cny_per_million", {}).get(k)
                    for k in ("input", "output", "cache_read")
                    if isinstance(item.get("gateway_cny_per_million"), dict)
                    and item["gateway_cny_per_million"].get(k) is not None
                },
                "savings_percent": round(float(item["savings_percent"]), 2)
                if item.get("savings_percent") is not None
                else None,
            }
        )
    clean_models.sort(key=lambda m: m["name"])
    return {
        "catalog_updated_at": str(data.get("price_catalog_updated_at", "unknown")),
        "model_count": len(clean_models),
        "models": clean_models,
    }


def decode_image_to_comfy_tensor(raw_bytes: bytes) -> Any:
    """Decode PNG/JPEG/WEBP bytes into a ComfyUI IMAGE tensor of shape (1, H, W, 3) float32 [0, 1]."""
    try:
        from PIL import Image
        import numpy as np
        import torch
    except ImportError as exc:
        raise AinestraAPIError(
            "Pillow, numpy, and torch are required to convert images into ComfyUI tensors."
        ) from exc

    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


class AinestraClient:
    """Thin client wrapper with injectable transport for deterministic offline testing."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        http_json: Callable[..., Dict[str, Any]] = _default_http_json,
        http_bytes: Callable[..., bytes] = _default_http_bytes,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self._api_key = api_key
        self._http_json = http_json
        self._http_bytes = http_bytes
        self._sleep = sleep_fn

    def _auth_headers(
        self,
        idempotency_key: str = "",
        max_cost_usd: float = 0.0,
    ) -> Dict[str, str]:
        headers = {"Authorization": f"Bearer {resolve_api_key(self._api_key)}"}
        if idempotency_key.strip():
            headers["Idempotency-Key"] = idempotency_key.strip()
        if max_cost_usd > 0:
            headers["X-Max-Cost"] = f"{float(max_cost_usd):.4f}".rstrip("0").rstrip(".")
        return headers

    def _origin_root(self) -> str:
        return self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url

    def _poll_async_task(
        self,
        task_id: str,
        initial_data: Dict[str, Any],
        poll_url_template: str,
        kind_label: str,
        poll_interval: float,
        max_polls: int,
    ) -> Dict[str, Any]:
        status_data = initial_data
        for _ in range(max_polls):
            status = str(status_data.get("status") or "").lower()
            if status in ("completed", "succeeded", "done"):
                return status_data
            if status in ("failed", "error", "cancelled", "canceled"):
                raise AinestraAPIError(
                    f"{kind_label} task {task_id} failed: {status_data.get('error') or status}"
                )
            self._sleep(max(0.0, float(poll_interval)))
            status_data = self._http_json(
                "GET",
                poll_url_template.format(task_id=task_id),
                headers=self._auth_headers(),
            )
        raise AinestraAPIError(f"{kind_label} task {task_id} timed out after {max_polls} polls")

    def chat_completion(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "deepseek-v4-pro",
        temperature: float = 0.7,
        max_tokens: int = 512,
        fallback_model: str = "",
    ) -> Tuple[str, Dict[str, Any]]:
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})

        candidates = [model.strip()]
        fb = (fallback_model or "").strip()
        if fb and fb not in candidates:
            candidates.append(fb)

        last_err: Optional[AinestraAPIError] = None
        for idx, candidate in enumerate(candidates):
            try:
                resp = self._http_json(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    payload={
                        "model": candidate,
                        "messages": messages,
                        "temperature": float(temperature),
                        "max_tokens": int(max_tokens),
                    },
                    headers=self._auth_headers(),
                )
                choices = resp.get("choices") or []
                if not choices or not isinstance(choices[0], dict):
                    raise AinestraAPIError("Chat completion response contained no choices")
                content = ((choices[0].get("message") or {}).get("content") or "").strip()
                return content, resp
            except AinestraAPIError as exc:
                last_err = exc
                has_next = idx + 1 < len(candidates)
                if has_next and exc.status_code in RETRYABLE_FAILOVER_CODES:
                    continue
                raise
        assert last_err is not None
        raise last_err

    def generate_image(
        self,
        prompt: str,
        model: str = "gpt-image-2.6-sunburst",
        size: str = "1024x1024",
        quality: str = "standard",
    ) -> Tuple[bytes, str, str]:
        resp = self._http_json(
            "POST",
            f"{self.base_url}/images/generations",
            payload={
                "model": model,
                "prompt": prompt,
                "n": 1,
                "size": size,
                "quality": quality,
            },
            headers=self._auth_headers(),
            timeout=120.0,
        )
        items = resp.get("data") or []
        if not items or not isinstance(items[0], dict):
            raise AinestraAPIError("Image generation response contained no image items")
        first = items[0]
        revised = str(first.get("revised_prompt") or prompt)
        url = str(first.get("url") or "")
        if first.get("b64_json"):
            raw_bytes = base64.b64decode(first["b64_json"])
        elif url:
            raw_bytes = self._http_bytes(url, timeout=120.0)
        else:
            raise AinestraAPIError("Image item returned neither b64_json nor url")
        return raw_bytes, revised, url

    def estimate_video(
        self,
        prompt: str,
        model: str = "seedance-2.0-mini-720p",
        duration_seconds: int = 5,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
    ) -> Dict[str, Any]:
        return self._http_json(
            "POST",
            f"{self.base_url}/videos/estimate",
            payload={
                "model": model,
                "prompt": prompt,
                "duration": int(duration_seconds),
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
            },
            headers=self._auth_headers(),
        )

    def generate_video_async(
        self,
        prompt: str,
        model: str = "seedance-2.0-mini-720p",
        duration_seconds: int = 5,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
        poll_interval: float = 5.0,
        max_polls: int = 60,
        idempotency_key: str = "",
    ) -> Dict[str, Any]:
        created = self._http_json(
            "POST",
            f"{self.base_url}/videos",
            payload={
                "model": model,
                "prompt": prompt,
                "duration": int(duration_seconds),
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
            },
            headers=self._auth_headers(idempotency_key=idempotency_key),
        )
        task_id = str(created.get("id") or created.get("task_id") or "").strip()
        if not task_id:
            raise AinestraAPIError("Video submission did not return a task id")
        return self._poll_async_task(
            task_id=task_id,
            initial_data=created,
            poll_url_template=f"{self.base_url}/videos/{{task_id}}",
            kind_label="Video",
            poll_interval=poll_interval,
            max_polls=max_polls,
        )

    def generate_music_async(
        self,
        prompt: str,
        model: str = "suno-v6",
        instrumental: bool = False,
        style_tags: str = "",
        max_cost_usd: float = 0.0,
        idempotency_key: str = "",
        poll_interval: float = 5.0,
        max_polls: int = 60,
    ) -> Tuple[str, str, Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "instrumental": bool(instrumental),
        }
        if style_tags.strip():
            payload["tags"] = style_tags.strip()
        created = self._http_json(
            "POST",
            f"{self.base_url}/music/generations",
            payload=payload,
            headers=self._auth_headers(idempotency_key=idempotency_key, max_cost_usd=max_cost_usd),
        )
        task_id = str(created.get("id") or created.get("task_id") or "").strip()
        if not task_id:
            raise AinestraAPIError("Music submission did not return a task id")
        done = self._poll_async_task(
            task_id=task_id,
            initial_data=created,
            poll_url_template=f"{self.base_url}/music/tasks/{{task_id}}",
            kind_label="Music",
            poll_interval=poll_interval,
            max_polls=max_polls,
        )
        audio_url = _extract_primary_asset_url(
            done,
            fallback_keys=("audio_url", "url"),
            default_asset_endpoint=f"{self.base_url}/music/tasks/{task_id}/assets/0",
        )
        return audio_url, task_id, done

    def generate_3d_async(
        self,
        prompt: str,
        model: str = "tripo-h-v3.1-text-to-3d",
        image_url: str = "",
        max_cost_usd: float = 0.0,
        idempotency_key: str = "",
        poll_interval: float = 5.0,
        max_polls: int = 60,
    ) -> Tuple[str, str, Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
        }
        if image_url.strip():
            payload["image_url"] = image_url.strip()
        created = self._http_json(
            "POST",
            f"{self.base_url}/3d/generations",
            payload=payload,
            headers=self._auth_headers(idempotency_key=idempotency_key, max_cost_usd=max_cost_usd),
        )
        task_id = str(created.get("id") or created.get("task_id") or "").strip()
        if not task_id:
            raise AinestraAPIError("3D submission did not return a task id")
        done = self._poll_async_task(
            task_id=task_id,
            initial_data=created,
            poll_url_template=f"{self.base_url}/3d/tasks/{{task_id}}",
            kind_label="3D",
            poll_interval=poll_interval,
            max_polls=max_polls,
        )
        model_url = _extract_primary_asset_url(
            done,
            fallback_keys=("model_url", "glb_url", "url"),
            default_asset_endpoint=f"{self.base_url}/3d/tasks/{task_id}/assets/0",
        )
        return model_url, task_id, done

    def fetch_public_pricing(self) -> Dict[str, Any]:
        raw = self._http_json("GET", f"{self._origin_root()}{PUBLIC_PRICING_PATH}")
        return sanitize_public_pricing(raw)
