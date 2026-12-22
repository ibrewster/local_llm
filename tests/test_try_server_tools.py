"""Unit tests for MLXOllama.worker.try_server_tools routing and client forwarding."""

import importlib.util
import queue
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import quart


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_worker():
    """Load MLXOllama.worker with lightweight stubs (no Metal or model loading)."""
    pkg_name = "_mlxollama_try_server_tools_test"
    saved = {}

    def _install(name, module):
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        mlx_mod = types.ModuleType("mlx")
        mlx_mod.__path__ = []
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.random = SimpleNamespace(seed=lambda _s: None)
        mlx_core.synchronize = lambda: None
        mlx_core.eval = lambda *_a, **_kw: None
        mlx_utils = types.ModuleType("mlx.utils")
        mlx_utils.tree_flatten = lambda *_a, **_kw: []
        mlx_mod.core = mlx_core
        mlx_mod.utils = mlx_utils

        mlx_vlm = types.ModuleType("mlx_vlm")
        mlx_vlm.__path__ = []
        mlx_vlm.generate = MagicMock()
        mlx_vlm.stream_generate = MagicMock()
        mlx_vlm.load = MagicMock()
        mlx_vlm.sample_utils = SimpleNamespace(make_sampler=lambda **kw: kw)
        mlx_vlm_prompt_utils = types.ModuleType("mlx_vlm.prompt_utils")
        mlx_vlm_prompt_utils.apply_chat_template = MagicMock()
        mlx_vlm_apc = types.ModuleType("mlx_vlm.apc")
        mlx_vlm_apc.APCManager = MagicMock()
        mlx_vlm_apc.DiskBlockStore = MagicMock()
        mlx_vlm_utils = types.ModuleType("mlx_vlm.utils")
        mlx_vlm_utils.load_config = MagicMock()
        mlx_vlm_utils.load_processor = MagicMock()
        mlx_vlm_utils.load_image_processor = MagicMock()
        mlx_vlm_utils.get_model_path = MagicMock()
        mlx_vlm_models = types.ModuleType("mlx_vlm.models")
        mlx_vlm_cache = types.ModuleType("mlx_vlm.models.cache")
        mlx_vlm_cache.make_prompt_cache = MagicMock()
        mlx_vlm_cache.can_trim_prompt_cache = MagicMock(return_value=False)
        mlx_vlm_cache.trim_prompt_cache = MagicMock()

        st_mod = types.ModuleType("sentence_transformers")
        st_mod.SentenceTransformer = MagicMock()

        aiocache_mod = types.ModuleType("aiocache")
        aiocache_mod.cached = lambda *a, **kw: (lambda fn: fn)

        mcp_mod = types.ModuleType("mcp")
        mcp_types = types.ModuleType("mcp.types")
        mcp_types.TextContent = type("TextContent", (), {})

        for name, mod in [
            ("mlx", mlx_mod),
            ("mlx.core", mlx_core),
            ("mlx.utils", mlx_utils),
            ("mlx_vlm", mlx_vlm),
            ("mlx_vlm.prompt_utils", mlx_vlm_prompt_utils),
            ("mlx_vlm.apc", mlx_vlm_apc),
            ("mlx_vlm.utils", mlx_vlm_utils),
            ("mlx_vlm.models", mlx_vlm_models),
            ("mlx_vlm.models.cache", mlx_vlm_cache),
            ("sentence_transformers", st_mod),
            ("aiocache", aiocache_mod),
            ("mcp", mcp_mod),
            ("mcp.types", mcp_types),
        ]:
            _install(name, mod)

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PROJECT_ROOT / "MLXOllama")]
        pkg.app = quart.Quart(pkg_name)
        pkg.tts_queue = queue.Queue()
        pkg.speak_queue = queue.Queue()
        pkg.local_tools = SimpleNamespace(LOCAL_TOOLS={})
        pkg.mcp_client = SimpleNamespace(MCP_CLIENT=MagicMock())
        pkg.apple_music = MagicMock()
        pkg.weather = MagicMock()
        _install(pkg_name, pkg)
        for sub in ("local_tools", "mcp_client", "apple_music", "weather"):
            _install(f"{pkg_name}.{sub}", getattr(pkg, sub))

        def _load_submodule(subname: str, filename: str):
            fqname = f"{pkg_name}.{subname}"
            spec = importlib.util.spec_from_file_location(
                fqname,
                str(PROJECT_ROOT / "MLXOllama" / filename),
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = pkg_name
            _install(fqname, mod)
            setattr(pkg, subname, mod)
            spec.loader.exec_module(mod)
            return mod

        _load_submodule("config", "config.py")
        _load_submodule("preemptive_queue", "preemptive_queue.py")
        _load_submodule("common", "common.py")
        _load_submodule("tool_call_parsing", "tool_call_parsing.py")
        _load_submodule("utils", "utils.py")
        _load_submodule("cache_utils", "cache_utils.py")
        return _load_submodule("worker", "worker.py")
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


WORKER = _load_worker()


def _make_tc(name, arguments=None, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments or {},
        },
    }


def _mcp_result(text: str, is_error: bool = False):
    return SimpleNamespace(
        content=[SimpleNamespace(text=text)],
        is_error=is_error,
    )


class TestTryServerTools(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.mcp_client = MagicMock()
        self.mcp_client.available_tools = {
            "homeassistant_intent__HassTurnOn",
            "HA-MCP_ha_get_state",
            "web_fetch_fetch",
        }
        self.mcp_client.list_tools = AsyncMock()
        self.mcp_client.call_tool = AsyncMock()
        WORKER.mcp_client.MCP_CLIENT = self.mcp_client

        async def _ping(value="ok"):
            return f"pong:{value}"

        WORKER.local_tools = SimpleNamespace(
            LOCAL_TOOLS={"local_ping": {"function": {"name": "local_ping"}}},
            local_ping=_ping,
        )

    async def test_client_tool_is_forwarded_without_calling_mcp(self):
        """Unknown/client tools like Open WebUI's generate_image are forwarded directly."""
        tc = _make_tc("generate_image", {"prompt": "wolves under aurora"}, "call_img")

        executed, to_forward = await WORKER.try_server_tools([tc])

        self.assertEqual(executed, [])
        self.assertEqual(to_forward, [tc])
        self.mcp_client.call_tool.assert_not_awaited()

    async def test_unknown_ha_mcp_prefixed_tool_is_forwarded(self):
        """An HA-MCP_-prefixed name not in available_tools is forwarded without calling MCP."""
        tc = _make_tc("HA-MCP_nonexistent", {}, "call_unknown")

        executed, to_forward = await WORKER.try_server_tools([tc])

        self.assertEqual(executed, [])
        self.assertEqual(to_forward, [tc])
        self.mcp_client.call_tool.assert_not_awaited()

    async def test_exact_mcp_tool_is_executed(self):
        self.mcp_client.call_tool.return_value = _mcp_result("light turned on")
        tc = _make_tc("homeassistant_intent__HassTurnOn", {"name": "desk"}, "call_ha")

        executed, to_forward = await WORKER.try_server_tools([tc])

        self.mcp_client.call_tool.assert_awaited_once_with(
            "homeassistant_intent__HassTurnOn", {"name": "desk"}
        )
        self.assertEqual(to_forward, [])
        self.assertEqual(
            executed,
            [{"role": "tool", "content": "light turned on", "tool_call_id": "call_ha"}],
        )

    async def test_unprefixed_ha_mcp_tool_routes_when_known(self):
        """Unprefixed HA-MCP tool names still route when HA-MCP_<name> is in available_tools."""
        self.mcp_client.call_tool.return_value = _mcp_result('{"state":"on"}')
        tc = _make_tc("ha_get_state", {"entity_id": "light.kitchen"}, "call_state")

        executed, to_forward = await WORKER.try_server_tools([tc])

        self.mcp_client.call_tool.assert_awaited_once_with(
            "HA-MCP_ha_get_state", {"entity_id": "light.kitchen"}
        )
        self.assertEqual(to_forward, [])
        self.assertEqual(
            executed,
            [{"role": "tool", "content": '{"state":"on"}', "tool_call_id": "call_state"}],
        )

    async def test_known_mcp_tool_error_result_stays_in_executed(self):
        """Application-level errors from known MCP tools are returned to the LLM."""
        self.mcp_client.call_tool.return_value = _mcp_result(
            "Entity not found", is_error=True
        )
        tc = _make_tc("HA-MCP_ha_get_state", {"entity_id": "light.nope"}, "call_err")

        executed, to_forward = await WORKER.try_server_tools([tc])

        self.assertEqual(to_forward, [])
        self.assertEqual(
            executed,
            [{"role": "tool", "content": "Entity not found", "tool_call_id": "call_err"}],
        )

    async def test_known_mcp_tool_transport_exception_is_forwarded(self):
        self.mcp_client.call_tool.side_effect = RuntimeError("connection dropped")
        tc = _make_tc("web_fetch_fetch", {"url": "https://example.com"}, "call_fetch")

        executed, to_forward = await WORKER.try_server_tools([tc])

        self.assertEqual(executed, [])
        self.assertEqual(to_forward, [tc])

    async def test_mixed_local_mcp_and_client_tools(self):
        self.mcp_client.call_tool.return_value = _mcp_result("ok")
        local_tc = _make_tc("local_ping", {"value": "hi"}, "call_local")
        mcp_tc = _make_tc("ha_get_state", {"entity_id": "sun.sun"}, "call_mcp")
        client_tc = _make_tc("generate_image", {"prompt": "cabin"}, "call_client")

        executed, to_forward = await WORKER.try_server_tools(
            [local_tc, mcp_tc, client_tc]
        )

        self.assertEqual(
            executed,
            [
                {"role": "tool", "content": "pong:hi", "tool_call_id": "call_local"},
                {"role": "tool", "content": "ok", "tool_call_id": "call_mcp"},
            ],
        )
        self.assertEqual(to_forward, [client_tc])


if __name__ == "__main__":
    unittest.main()
