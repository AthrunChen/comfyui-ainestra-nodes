"""Offline deterministic unit tests for comfyui-ainestra-nodes (zero network / zero real credentials)."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import sys
import unittest
import urllib.request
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
    SIGNUP_URL,
    AinestraAPIError,
    AinestraClient,
    _StrictHTTPSRedirectHandler,
    normalize_base_url,
    resolve_api_key,
    sanitize_public_pricing,
    validate_asset_url,
)
from comfyui_ainestra_nodes.nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    Ainestra3DGenerate,
    AinestraImageGenerate,
    AinestraMusicGenerate,
    AinestraPromptEnhancer,
    AinestraPublicCatalog,
    AinestraVideoEstimate,
    AinestraVideoGenerate,
)


class TestComfyUINodeSchemas(unittest.TestCase):
    def test_mappings_exports_and_no_workflow_base_url_widget(self) -> None:
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), set(NODE_DISPLAY_NAME_MAPPINGS.keys()))
        self.assertEqual(pkg.NODE_CLASS_MAPPINGS, NODE_CLASS_MAPPINGS)
        self.assertEqual(len(NODE_CLASS_MAPPINGS), 7)
        for name, cls in NODE_CLASS_MAPPINGS.items():
            inp = cls.INPUT_TYPES()
            self.assertIn("required", inp, name)
            self.assertNotIn("base_url", inp.get("required", {}), name)
            self.assertNotIn("base_url", inp.get("optional", {}), name)
            self.assertTrue(hasattr(cls, cls.FUNCTION), name)
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES), name)
            self.assertEqual(cls.CATEGORY, "Ainestra Cloud")

    def test_example_workflows_reference_registered_nodes_and_valid_links(self) -> None:
        wf_dir = ROOT / "workflows"
        files = sorted(wf_dir.glob("*.json"))
        self.assertEqual(len(files), 6)
        known = set(NODE_CLASS_MAPPINGS.keys()) | {"SaveImage"}
        for path in files:
            raw_text = path.read_text(encoding="utf-8")
            self.assertNotIn("sk-", raw_text, f"Possible hardcoded key in {path.name}")
            data = json.loads(raw_text)
            self.assertIn("nodes", data)
            node_ids = set()
            for node in data["nodes"]:
                self.assertIn(node["type"], known, f"Unknown node {node['type']} in {path.name}")
                node_ids.add(node["id"])
                if node["type"] in NODE_CLASS_MAPPINGS:
                    inp = NODE_CLASS_MAPPINGS[node["type"]].INPUT_TYPES()
                    expected_widgets = len(inp.get("required", {})) + len(inp.get("optional", {}))
                    self.assertEqual(
                        len(node.get("widgets_values", [])),
                        expected_widgets,
                        f"Widget count mismatch on {node['type']} in {path.name}",
                    )
            for link in data.get("links", []):
                _, src_id, _, dst_id, _, _ = link
                self.assertIn(src_id, node_ids, f"Broken link src {src_id} in {path.name}")
                self.assertIn(dst_id, node_ids, f"Broken link dst {dst_id} in {path.name}")


class TestSecurityAllowlists(unittest.TestCase):
    def setUp(self) -> None:
        self._old_base = os.environ.pop("AINESTRA_BASE_URL", None)
        self._old_assets = os.environ.pop("AINESTRA_ALLOWED_ASSET_HOSTS", None)

    def tearDown(self) -> None:
        if self._old_base is not None:
            os.environ["AINESTRA_BASE_URL"] = self._old_base
        else:
            os.environ.pop("AINESTRA_BASE_URL", None)
        if self._old_assets is not None:
            os.environ["AINESTRA_ALLOWED_ASSET_HOSTS"] = self._old_assets
        else:
            os.environ.pop("AINESTRA_ALLOWED_ASSET_HOSTS", None)

    def test_base_url_blocks_non_https_local_and_arbitrary_hosts(self) -> None:
        self.assertEqual(normalize_base_url("https://api.ainestracloud.com/v1/"), "https://api.ainestracloud.com/v1")
        self.assertEqual(normalize_base_url("https://api.ainestracloud.com/team/v1"), "https://api.ainestracloud.com/team/v1")
        for bad in (
            "file:///etc/passwd",
            "http://api.ainestracloud.com/v1",
            "http://127.0.0.1:8188/system_stats",
            "https://127.0.0.1:8443/v1",
            "https://evil.example.com/v1",
            "https://api.ainestracloud.com.evil.com/v1",
            "https://user:pass@api.ainestracloud.com/v1",
            "https://api.ainestracloud.com:8443/v1",
            "ftp://api.ainestracloud.com/v1",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(AinestraAPIError):
                    normalize_base_url(bad)

    def test_operator_env_base_url_allows_only_configured_https_origin(self) -> None:
        os.environ["AINESTRA_BASE_URL"] = "https://gateway.internal.example/v1/"
        self.assertEqual(normalize_base_url(None), "https://gateway.internal.example/v1")
        self.assertEqual(normalize_base_url("https://gateway.internal.example/group-a/v1"), "https://gateway.internal.example/group-a/v1")
        with self.assertRaises(AinestraAPIError):
            normalize_base_url("https://other.internal.example/v1")

        os.environ["AINESTRA_BASE_URL"] = "http://127.0.0.1:8080/v1"
        with self.assertRaises(AinestraAPIError):
            normalize_base_url(None)

    def test_asset_url_blocks_disallowed_hosts_before_download(self) -> None:
        self.assertEqual(
            validate_asset_url("https://cdn.ainestracloud.com/images/out.png"),
            "https://cdn.ainestracloud.com/images/out.png",
        )
        self.assertEqual(
            validate_asset_url("https://api.ainestracloud.com/v1/images/out.png"),
            "https://api.ainestracloud.com/v1/images/out.png",
        )
        for bad in (
            "file:///etc/passwd",
            "http://cdn.ainestracloud.com/out.png",
            "http://127.0.0.1:8188/view?filename=secret.png",
            "https://127.0.0.1/out.png",
            "https://evil.example.com/out.png",
            "https://cdn.ainestracloud.com.evil.com/out.png",
            "https://user:pass@cdn.ainestracloud.com/out.png",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(AinestraAPIError):
                    validate_asset_url(bad)

        fetch_called = False

        def forbidden_fetch(u: str, timeout: float = 60.0) -> bytes:
            nonlocal fetch_called
            fetch_called = True
            return b"SHOULD_NOT_RUN"

        client = AinestraClient(
            api_key="unit-test-key",
            http_json=lambda *a, **kw: {"data": [{"url": "http://127.0.0.1:8188/secret.png"}]},
            http_bytes=forbidden_fetch,
        )
        with self.assertRaises(AinestraAPIError):
            client.generate_image("test")
        self.assertFalse(fetch_called)

    def test_strict_redirect_handler_blocks_disallowed_target_and_strips_auth(self) -> None:
        handler = _StrictHTTPSRedirectHandler(
            allowed_hosts=frozenset({"api.ainestracloud.com", "cdn.ainestracloud.com"}),
            allowed_ports={None},
            allow_auth_hosts=frozenset({"api.ainestracloud.com"}),
        )
        req = urllib.request.Request(
            "https://api.ainestracloud.com/v1/images/asset",
            headers={"Authorization": "Bearer secret-token"},
        )
        with self.assertRaises(AinestraAPIError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/steal")
        with self.assertRaises(AinestraAPIError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1/internal")

        redirected = handler.redirect_request(
            req, None, 302, "Found", {}, "https://cdn.ainestracloud.com/file.png"
        )
        assert redirected is not None
        self.assertEqual(redirected.full_url, "https://cdn.ainestracloud.com/file.png")
        self.assertIsNone(redirected.get_header("Authorization"))


class TestAinestraClientAndNodes(unittest.TestCase):
    def test_base_url_and_key_resolution_with_signup_hint(self) -> None:
        self.assertEqual(normalize_base_url("https://api.ainestracloud.com/v1/"), "https://api.ainestracloud.com/v1")
        old = os.environ.pop("AINESTRA_API_KEY", None)
        try:
            with self.assertRaises(AinestraAPIError) as ctx:
                resolve_api_key("")
            self.assertIn(SIGNUP_URL, str(ctx.exception))
            self.assertEqual(resolve_api_key("test-placeholder-token"), "test-placeholder-token")
            os.environ["AINESTRA_API_KEY"] = "env-placeholder-token"
            self.assertEqual(resolve_api_key(""), "env-placeholder-token")
        finally:
            if old is not None:
                os.environ["AINESTRA_API_KEY"] = old
            else:
                os.environ.pop("AINESTRA_API_KEY", None)

    def test_prompt_enhancer_node_and_429_failover(self) -> None:
        calls: List[Dict[str, Any]] = []

        def fake_json(method: str, url: str, payload=None, headers=None, timeout=60.0):
            calls.append({"method": method, "url": url, "payload": payload, "headers": headers})
            if payload["model"] == "claude-sonnet-5-6":
                raise AinestraAPIError("HTTP 429 rate limited", status_code=429)
            return {"choices": [{"message": {"content": "Rain-soaked neon alley, 35mm anamorphic lens."}}]}

        client = AinestraClient(api_key="unit-test-key", http_json=fake_json)
        node = AinestraPromptEnhancer()
        (out,) = node.enhance(
            "cyberpunk alley",
            "claude-sonnet-5-6",
            "short-drama",
            0.7,
            256,
            fallback_model="deepseek-v4.1-flash",
            _client=client,
        )
        self.assertIn("35mm anamorphic", out)
        self.assertEqual([c["payload"]["model"] for c in calls], ["claude-sonnet-5-6", "deepseek-v4.1-flash"])

    def test_prompt_enhancer_does_not_failover_on_401(self) -> None:
        calls: List[str] = []

        def fake_401(method: str, url: str, payload=None, headers=None, timeout=60.0):
            calls.append(payload["model"])
            raise AinestraAPIError("HTTP 401 unauthorized", status_code=401)

        client = AinestraClient(api_key="unit-test-key", http_json=fake_401)
        with self.assertRaises(AinestraAPIError):
            AinestraPromptEnhancer().enhance(
                "alley", "claude-sonnet-5-6", "cinematic-photo", 0.7, 128, fallback_model="deepseek-v4.1-flash", _client=client
            )
        self.assertEqual(calls, ["claude-sonnet-5-6"])

    def test_image_generate_b64_and_allowed_url(self) -> None:
        raw_png = b"\x89PNG\r\n\x1a\nFAKEPNG"
        b64 = base64.b64encode(raw_png).decode("ascii")

        def fake_b64(method: str, url: str, payload=None, headers=None, timeout=60.0):
            return {"data": [{"b64_json": b64, "revised_prompt": "Studio ceramic cup"}]}

        client = AinestraClient(api_key="unit-test-key", http_json=fake_b64)
        node = AinestraImageGenerate()
        tensor, revised, url = node.generate(
            "ceramic cup",
            "gpt-image-2.6-sunburst",
            "1024x1024",
            "standard",
            _client=client,
            _decoder=lambda b: ("MOCK_TENSOR", len(b)),
        )
        self.assertEqual(tensor, ("MOCK_TENSOR", len(raw_png)))
        self.assertEqual(revised, "Studio ceramic cup")
        self.assertEqual(url, "")

        def fake_url(method: str, url: str, payload=None, headers=None, timeout=60.0):
            return {"data": [{"url": "https://cdn.ainestracloud.com/out.png", "revised_prompt": "URL cup"}]}

        client2 = AinestraClient(
            api_key="unit-test-key",
            http_json=fake_url,
            http_bytes=lambda u, timeout=60.0: raw_png,
        )
        tensor2, revised2, url2 = node.generate(
            "ceramic cup",
            "gemini-nano-banana-3",
            "1024x1024",
            "high",
            _client=client2,
            _decoder=lambda b: ("MOCK_TENSOR", b),
        )
        self.assertEqual(tensor2, ("MOCK_TENSOR", raw_png))
        self.assertEqual(revised2, "URL cup")
        self.assertEqual(url2, "https://cdn.ainestracloud.com/out.png")

    def test_video_estimate_and_async_polling(self) -> None:
        responses = [
            {"id": "vid_123", "status": "queued"},
            {"id": "vid_123", "status": "processing"},
            {"id": "vid_123", "status": "completed", "video_url": "https://cdn.ainestracloud.com/vid.mp4"},
        ]
        seen_headers: List[Dict[str, str]] = []

        def fake_video(method: str, url: str, payload=None, headers=None, timeout=60.0):
            if headers:
                seen_headers.append(dict(headers))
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
            "drone over lake",
            "kling-v3-pro",
            5,
            "16:9",
            "1080p",
            1.0,
            5,
            idempotency_key="vid-idem-001",
            _client=client,
        )
        self.assertEqual(video_url, "https://cdn.ainestracloud.com/vid.mp4")
        self.assertEqual(task_id, "vid_123")
        self.assertIn("completed", status_json)
        self.assertEqual(len(sleeps), 2)
        self.assertEqual(seen_headers[1].get("Idempotency-Key"), "vid-idem-001")

    def test_music_generate_async_with_budget_and_idempotency_headers(self) -> None:
        calls: List[Dict[str, Any]] = []
        responses = [
            {"id": "mus_901", "status": "queued"},
            {
                "id": "mus_901",
                "status": "completed",
                "outputs": [{"index": 0, "format": "mp3", "url": "https://cdn.ainestracloud.com/track.mp3"}],
            },
        ]

        def fake_music(method: str, url: str, payload=None, headers=None, timeout=60.0):
            calls.append({"method": method, "url": url, "payload": payload, "headers": headers or {}})
            return responses.pop(0)

        sleeps: List[float] = []
        client = AinestraClient(api_key="unit-test-key", http_json=fake_music, sleep_fn=sleeps.append)
        audio_url, task_id, status_json = AinestraMusicGenerate().generate_music(
            "noir rain underscore",
            "suno-v6",
            True,
            2.0,
            5,
            style_tags="noir, cello",
            max_cost_usd=0.5,
            idempotency_key="mus-idem-001",
            _client=client,
        )
        self.assertEqual(audio_url, "https://cdn.ainestracloud.com/track.mp3")
        self.assertEqual(task_id, "mus_901")
        self.assertIn("completed", status_json)
        self.assertEqual(calls[0]["url"], "https://api.ainestracloud.com/v1/music/generations")
        self.assertEqual(calls[0]["headers"].get("X-Max-Cost"), "0.5")
        self.assertEqual(calls[0]["headers"].get("Idempotency-Key"), "mus-idem-001")
        self.assertEqual(calls[1]["url"], "https://api.ainestracloud.com/v1/music/tasks/mus_901")
        self.assertEqual(len(sleeps), 1)

    def test_3d_generate_async_polling_and_fallback_asset_endpoint(self) -> None:
        calls: List[Dict[str, Any]] = []
        responses = [
            {"id": "m3d_777", "status": "running"},
            {"id": "m3d_777", "status": "completed", "outputs": [{"index": 0, "format": "glb"}]},
        ]

        def fake_3d(method: str, url: str, payload=None, headers=None, timeout=60.0):
            calls.append({"method": method, "url": url, "payload": payload, "headers": headers or {}})
            return responses.pop(0)

        sleeps: List[float] = []
        client = AinestraClient(api_key="unit-test-key", http_json=fake_3d, sleep_fn=sleeps.append)
        model_url, task_id, status_json = Ainestra3DGenerate().generate_3d(
            "titanium smart watch",
            "tripo-h-v3.1-text-to-3d",
            2.0,
            5,
            image_url="https://cdn.ainestracloud.com/watch.png",
            max_cost_usd=1.0,
            idempotency_key="m3d-idem-001",
            _client=client,
        )
        self.assertEqual(model_url, "https://api.ainestracloud.com/v1/3d/tasks/m3d_777/assets/0")
        self.assertEqual(task_id, "m3d_777")
        self.assertIn("completed", status_json)
        self.assertEqual(calls[0]["url"], "https://api.ainestracloud.com/v1/3d/generations")
        self.assertEqual(calls[0]["payload"]["image_url"], "https://cdn.ainestracloud.com/watch.png")
        self.assertEqual(calls[0]["headers"].get("X-Max-Cost"), "1")
        self.assertEqual(calls[0]["headers"].get("Idempotency-Key"), "m3d-idem-001")
        self.assertEqual(calls[1]["url"], "https://api.ainestracloud.com/v1/3d/tasks/m3d_777")
        self.assertEqual(len(sleeps), 1)

    def test_public_catalog_sanitizes_group_fields(self) -> None:
        raw = {
            "data": {
                "price_catalog_updated_at": "2026-12-26T00:00:00Z",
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
