"""Unit tests for sound + dict queueing in /speak, /generate, speak_thread, and gen_goodnight."""

import asyncio
import importlib.util
import queue
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import quart


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_modules():
    """Load MLXOllama main, worker, and goodnight with lightweight stubs (no Metal)."""
    pkg_name = "_mlxollama_sounds_test"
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

        sd_mod = types.ModuleType("sounddevice")
        sf_mod = types.ModuleType("soundfile")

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
            ("sounddevice", sd_mod),
            ("soundfile", sf_mod),
        ]:
            _install(name, mod)

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PROJECT_ROOT / "MLXOllama")]
        pkg.app = quart.Quart(pkg_name)
        pkg.tts_queue = queue.Queue()
        pkg.speak_queue = queue.Queue()
        pkg.local_tools = SimpleNamespace(LOCAL_TOOLS={})
        pkg.mcp_client = MagicMock()
        pkg.apple_music = MagicMock()
        pkg.weather = MagicMock()
        pkg.openai = types.ModuleType(f"{pkg_name}.openai")
        _install(pkg_name, pkg)
        for sub in ("local_tools", "mcp_client", "apple_music", "weather", "openai"):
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
        utils_mod = _load_submodule("utils", "utils.py")
        _load_submodule("cache_utils", "cache_utils.py")
        goodnight_mod = _load_submodule("goodnight", "goodnight.py")
        worker_mod = _load_submodule("worker", "worker.py")
        main_mod = _load_submodule("main", "main.py")

        return SimpleNamespace(
            pkg=pkg,
            app=pkg.app,
            utils=utils_mod,
            goodnight=goodnight_mod,
            worker=worker_mod,
            main=main_mod,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _drain(q: queue.Queue) -> list:
    items = []
    while not q.empty():
        items.append(q.get_nowait())
    return items


class TestSpeakAndSoundRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mods = _load_modules()

    @classmethod
    def tearDownClass(cls):
        cls.mods.utils.inference_worker.shutdown(wait=True)

    def setUp(self):
        _drain(self.mods.pkg.tts_queue)
        _drain(self.mods.pkg.speak_queue)

    def _post(self, path: str, payload: dict):
        async def _run():
            client = self.mods.app.test_client()
            resp = await client.post(path, json=payload)
            return resp.status_code, await resp.get_data(as_text=True)

        return asyncio.run(_run())

    def test_speak_text_only_uses_default_sound(self):
        status, _ = self._post("/speak", {"text": "Dinner is ready."})
        self.assertEqual(status, 202)
        items = _drain(self.mods.pkg.tts_queue)
        self.assertEqual(
            items,
            [
                {"sound": "default", "text": "Dinner is ready.", "speed": 0.8, "voice": "am_liam"},
                "__FLUSH__",
            ],
        )

    def test_speak_sound_only_doorbell(self):
        status, _ = self._post("/speak", {"sound": "doorbell"})
        self.assertEqual(status, 202)
        items = _drain(self.mods.pkg.tts_queue)
        self.assertEqual(items, [{"sound": "doorbell"}, "__FLUSH__"])

    def test_speak_sound_and_text(self):
        status, _ = self._post(
            "/speak",
            {"sound": "doorbell", "text": "Someone is at the front door.", "speed": 1.0, "voice": "af_sarah"},
        )
        self.assertEqual(status, 202)
        items = _drain(self.mods.pkg.tts_queue)
        self.assertEqual(
            items,
            [
                {
                    "sound": "doorbell",
                    "text": "Someone is at the front door.",
                    "speed": 1.0,
                    "voice": "af_sarah",
                },
                "__FLUSH__",
            ],
        )

    def test_speak_suppress_sound_with_none_or_null(self):
        for sound_val in (None, "none", ""):
            _drain(self.mods.pkg.tts_queue)
            status, _ = self._post("/speak", {"sound": sound_val, "text": "Dry speech."})
            self.assertEqual(status, 202)
            items = _drain(self.mods.pkg.tts_queue)
            self.assertEqual(
                items,
                [
                    {"text": "Dry speech.", "speed": 0.8, "voice": "am_liam"},
                    "__FLUSH__",
                ],
            )

    def test_speak_validation_rejects_empty_and_invalid_sound(self):
        for bad in ({}, {"text": "   "}, {"sound": None}, {"sound": "none"}, {"sound": 123}):
            status, _ = self._post("/speak", bad)
            self.assertEqual(status, 400, msg=f"Expected 400 for {bad!r}")
            self.assertEqual(_drain(self.mods.pkg.tts_queue), [])

    def test_generate_forwards_sound_default_and_custom(self):
        status, _ = self._post("/generate", {"prompt": "Announce dinner"})
        self.assertEqual(status, 202)
        status2, _ = self._post("/generate", {"prompt": "Front door", "sound": "doorbell"})
        self.assertEqual(status2, 202)
        status3, _ = self._post("/generate", {"prompt": "Silent lead-in", "sound": None})
        self.assertEqual(status3, 202)

        items = _drain(self.mods.pkg.speak_queue)
        self.assertEqual(
            items,
            [
                ("", "Announce dinner", 1.1, "af_sarah", "default"),
                ("", "Front door", 1.1, "af_sarah", "doorbell"),
                ("", "Silent lead-in", 1.1, "af_sarah", None),
            ],
        )

    def test_speak_thread_attaches_sound_only_to_first_sentence(self):
        worker = self.mods.worker
        sq = queue.Queue()
        sq.put(("", "Say two sentences", 1.0, "af_sarah", "doorbell"))
        sq.put("QUIT")

        async def fake_setup(*_a, **_kw):
            return SimpleNamespace(request_processor=None, processor=None, prompt_tokens=[])

        def fake_submit(*_a, **_kw):
            tq = queue.Queue()
            for tok in ("First sentence. ", "Second sentence.", " Trailing bit"):
                tq.put((tok, 1, False, None))
            tq.put(("", None, True, None))
            return tq, None

        with (
            patch.object(worker, "setup_inference", side_effect=fake_setup),
            patch.object(worker, "submit_inference", side_effect=fake_submit),
        ):
            worker.speak_thread(sq)

        items = _drain(self.mods.pkg.tts_queue)
        self.assertEqual(
            items,
            [
                {"text": "First sentence.", "speed": 1.0, "voice": "af_sarah", "sound": "doorbell"},
                {"text": "Second sentence.", "speed": 1.0, "voice": "af_sarah"},
                {"text": "Trailing bit", "speed": 1.0, "voice": "af_sarah"},
                "__FLUSH__",
            ],
        )

    def test_speak_thread_attaches_sound_on_trailing_buffer_without_punctuation(self):
        worker = self.mods.worker
        sq = queue.Queue()
        sq.put(("", "Short reply", 1.1, "af_sarah", "default"))
        sq.put("QUIT")

        async def fake_setup(*_a, **_kw):
            return SimpleNamespace(request_processor=None, processor=None, prompt_tokens=[])

        def fake_submit(*_a, **_kw):
            tq = queue.Queue()
            tq.put(("All done", 1, False, None))
            tq.put(("", None, True, None))
            return tq, None

        with (
            patch.object(worker, "setup_inference", side_effect=fake_setup),
            patch.object(worker, "submit_inference", side_effect=fake_submit),
        ):
            worker.speak_thread(sq)

        items = _drain(self.mods.pkg.tts_queue)
        self.assertEqual(
            items,
            [
                {"text": "All done", "speed": 1.1, "voice": "af_sarah", "sound": "default"},
                "__FLUSH__",
            ],
        )

    def test_speak_thread_logs_raw_llm_response(self):
        worker = self.mods.worker
        sq = queue.Queue()
        sq.put(("System prompt", "Dinner is ready.", 1.0, "am_onyx", "herald"))
        sq.put("QUIT")

        async def fake_setup(*_a, **_kw):
            return SimpleNamespace(request_processor=None, processor=None, prompt_tokens=[])

        def fake_submit(*_a, **_kw):
            tq = queue.Queue()
            for tok in ("<think>plan</think>", "Hear ye! ", "Dinner is served."):
                tq.put((tok, 1, False, None))
            tq.put(("", None, True, None))
            return tq, None

        with (
            patch.object(worker, "setup_inference", side_effect=fake_setup),
            patch.object(worker, "submit_inference", side_effect=fake_submit),
            self.assertLogs(level="INFO") as logs,
        ):
            worker.speak_thread(sq)

        output = "\n".join(logs.output)
        self.assertIn("Raw Response: <think>plan</think>Hear ye! Dinner is served.", output)
        items = _drain(self.mods.pkg.tts_queue)
        self.assertEqual(
            items,
            [
                {"text": "Hear ye!", "speed": 1.0, "voice": "am_onyx", "sound": "herald"},
                {"text": "Dinner is served.", "speed": 1.0, "voice": "am_onyx"},
                "__FLUSH__",
            ],
        )

    def test_gen_goodnight_enqueues_dicts_with_sound_on_first_chunk(self):
        goodnight = self.mods.goodnight
        worker = self.mods.worker

        def fake_submit_job(*_a, **_kw):
            tq = queue.Queue()
            for tok in ("Line one.\n", "Line two.\n", "Line three."):
                tq.put((tok, 1, False, None))
            tq.put(("", None, True, None))
            return tq, None

        pkg_name = self.mods.pkg.__name__
        with (
            patch.dict(
                sys.modules,
                {pkg_name: self.mods.pkg, f"{pkg_name}.worker": worker},
            ),
            patch.object(worker, "submit_inference_job", side_effect=fake_submit_job),
        ):
            goodnight.gen_goodnight("It is bedtime now", sound="default")

        items = _drain(self.mods.pkg.tts_queue)
        self.assertEqual(
            items,
            [
                {"text": "Line one.", "speed": 0.8, "voice": "af_bella", "sound": "default"},
                {"text": "Line two.", "speed": 0.8, "voice": "af_bella"},
                {"text": "Line three.", "speed": 0.8, "voice": "af_bella"},
                "__FLUSH__",
            ],
        )


if __name__ == "__main__":
    unittest.main()
