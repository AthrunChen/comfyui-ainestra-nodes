"""Offline deterministic unit tests for comfyui-ainestra-nodes (zero network / zero real credentials)."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
PKG_NAME = "comfyui_ainestra_nodes"


def _load_package():
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


pkg = _load_package()
from comfyui_ainestra_nodes.ainestra_client import (  # noqa: E402
    AinestraAPIError,
    AinestraClient,
    normalize_base_url,
    resolve_api_key,
    sanitize_public_pricing,
)
from comfyui_ainestra_nodes.nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    AinestraImageGenerate,
    AinestraPromptEnhancer,
    AinestraPublicCatalog,
    AinestraVideoEstimate,
    AinestraVideoGenerate,
)


class TestComfyUINodeSchemas(unittest.TestCase):
    def test_mappings_and_exports_match(self) -> None:
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), set(NODE_DISPLAY_NAME_MAPPINGS.keys()))
        self.assertEqual(pkg.NODE_CLASS_MAPPINGS, NODE_CLASS_MAPPINGS)
        self.assertEqual(len(NODE_CLASS_MAPPINGS), 5)
        for name, cls in NODE_CLASS_MAPPINGS.items():
            inp = cls.INPUT_TYPES()
            self.assertIn("required", inp, name)
            self.assertTrue(hasattr(cls, cls.FUNCTION), name)
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES), name)
            self.assertEqual(cls.CATEGORY, "Ainestra Cloud")

    def test_example_workflows_reference_registered_nodes(self) -> None:
        wf_dir = ROOT / "workflows"
        files = sorted(wf_dir.glob("*.json"))
        self.assertEqual(len(files), 3)
        known = set(NODE_CLASS_MAPPINGS.keys()) | {"SaveImage"}
        for path in files:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("nodes", data)
            for node in data["nodes"]:
                self.assertIn(node["type"], known, f"Unknown node {node['type']} in {path.name}")


class TestAinestraClientAndNodes(unittest.TestCase):
    def test_base_url_and_key_resolution(self) -> None:
        self.assertEqual(normalize_base_url("https://api.ainestracloud.com/v1/"), "https://api.ainestracloud.com/v1")
        old = os.environ.pop("AINESTRA_API_KEY", None)
        try:
            with self.assertRaises(AinestraAPIError):
                resolve_api_key("")
            self.assertEqual(resolve_api_key("test-placeholder-token"), "test-placeholder-token")
            os.environ["AINESTRA_API_KEY"] = "env-placeholder-token"
            self.assertEqual(resolve_api_key(""), "env-placeholder-token")
        finally:
            if old is not None:
                os.environ["AINESTRA_API_KEY"] = old
            else:
                os.environ.pop("AINESTRA_API_KEY", None)

    def test_prompt_enhancer_node(self) -> None:
        calls: List[Dict[str, Any]] = []

        def fake_json(method: str, url: str, payload=None, headers=None, timeout=60.0):
            calls.append({"method": method, "url": url, "payload": payload, "headers": headers})
            return {"choices": [{"message": {"content": "Rain-soaked neon alley, 35mm anamorphic lens."}}]}

        client = AinestraClient(api_key="unit-test-key", http_json=fake_json)
        node = AinestraPromptEnhancer()
        (out,) = node.enhance("cyberpunk alley", "deepseek-v4-pro", "cinematic-photo", 0.7, 256, _client=client)
        self.assertIn("35mm anamorphic", out)
        self.assertEqual(calls[0]["url"], "https://api.ainestracloud.com/v1/chat/completions")
        self.assertEqual(calls[0]["payload"]["model"], "deepseek-v4-pro")

    def test_image_generate_b64_and_url(self) -> None:
        raw_png = b"\x89PNG\r\n\x1a\nFAKEPNG"
        b64 = base64.b64encode(raw_png).decode("ascii")

        def fake_b64(method: str, url: str, payload=None, headers=None, timeout=60.0):
            return {"data": [{"b64_json": b64, "revised_prompt": "Studio ceramic cup"}]}

        client = AinestraClient(api_key="unit-test-key", http_json=fake_b64)
        node = AinestraImageGenerate()
        tensor, revised, url = node.generate(
            "ceramic cup",
            "gpt-image-2.6",
            "1024x1024",
            "standard",
            _client=client,
            _decoder=lambda b: ("MOCK_TENSOR", len(b)),
        )
        self.assertEqual(tensor, ("MOCK_TENSOR", len(raw_png)))
        self.assertEqual(revised, "Studio ceramic cup")
        self.assertEqual(url, "")

        def fake_url(method: str, url: str, payload=None, headers=None, timeout=60.0):
            return {"data": [{"url": "https://cdn.example.invalid/out.png", "revised_prompt": "URL cup"}]}

        client2 = AinestraClient(
            api_key="unit-test-key",
            http_json=fake_url,
            http_bytes=lambda u, timeout=60.0: raw_png,
        )
        tensor2, revised2, url2 = node.generate(
            "ceramic cup",
            "gpt-image-2.6",
            "1024x1024",
            "high",
            _client=client2,
            _decoder=lambda b: ("MOCK_TENSOR", b),
        )
        self.assertEqual(tensor2, ("MOCK_TENSOR", raw_png))
        self.assertEqual(revised2, "URL cup")
        self.assertEqual(url2, "https://cdn.example.invalid/out.png")

    def test_video_estimate_and_async_polling(self) -> None:
        responses = [
            {"id": "vid_123", "status": "queued"},
            {"id": "vid_123", "status": "processing"},
            {"id": "vid_123", "status": "completed", "video_url": "https://cdn.example.invalid/vid.mp4"},
        ]

        def fake_video(method: str, url: str, payload=None, headers=None, timeout=60.0):
            if url.endswith("/videos/estimate"):
                return {"estimated_cost": 0.42, "currency": "CNY"}
            return responses.pop(0)

        sleeps: List[float] = []
        client = AinestraClient(api_key="unit-test-key", http_json=fake_video, sleep_fn=sleeps.append)

        est_json, summary = AinestraVideoEstimate().estimate(
            "drone over lake", "seedance-2.0-mini-720p", 5, "16:9", "720p", _client=client
        )
        self.assertIn("0.42", est_json)
        self.assertIn("est_cost=0.42", summary)

        video_url, task_id, status_json = AinestraVideoGenerate().generate_video(
            "drone over lake", "seedance-2.0-mini-720p", 5, "16:9", "720p", 1.0, 5, _client=client
        )
        self.assertEqual(video_url, "https://cdn.example.invalid/vid.mp4")
        self.assertEqual(task_id, "vid_123")
        self.assertIn("completed", status_json)
        self.assertEqual(len(sleeps), 2)

    def test_public_catalog_sanitizes_group_fields(self) -> None:
        raw = {
            "data": {
                "price_catalog_updated_at": "2026-12-24T16:06:46Z",
                "public_anchor_groups": [{"id": 1, "name": "strip-this-group"}],
                "models": [
                    {
                        "name": "deepseek-v4-pro",
                        "provider": "DeepSeek",
                        "platform": "openai",
                        "anchor_group": {"id": 34, "name": "strip-this-too"},
                        "source_usd_per_million": {"input": 1.0, "output": 4.0},
                        "gateway_cny_per_million": {"input": 1.5, "output": 6.0},
                        "savings_percent": 79.17,
                    }
                ],
            }
        }
        clean = sanitize_public_pricing(raw)
        self.assertNotIn("strip-this", json.dumps(clean))
        client = AinestraClient(http_json=lambda *a, **kw: raw)
        cat_json, names = AinestraPublicCatalog().fetch_catalog(_client=client)
        self.assertEqual(names, "deepseek-v4-pro")
        self.assertNotIn("strip-this", cat_json)


if __name__ == "__main__":
    unittest.main()
