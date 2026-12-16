"""
Unit tests verifying Home Assistant priority queuing and tokenizer isolation.

Specifically verifies that:
1. load_model() creates an independent request_processor distinct from the
   worker processor, and get_request_processor() falls back cleanly.
2. While Hermes_Thinker is blocked inside stream_generate prefill (before
   yielding its first token), an incoming HA request does NOT block on
   utils.tokenizer_lock, successfully enqueues at the front of PreemptiveQueue,
   and runs ahead of already-queued non-priority requests.
3. The same guarantee holds while run_dummy_inference() is running.
4. When a caller/test shares a single processor instance (no request_processor),
   the worker falls back to acquiring utils.tokenizer_lock.
"""

import asyncio
import importlib.util
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_real_modules():
    """Load preemptive_queue, utils, cache_utils, and worker without requiring Metal."""
    pkg_name = "_mlxollama_priority_test"
    saved = {}

    def _install(name, module):
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        # Lightweight stubs for MLX / MLX-VLM / SentenceTransformer / external deps
        mlx_mod = types.ModuleType("mlx")
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.array = lambda x: x
        mlx_core.eval = lambda *args, **kwargs: None
        mlx_core.synchronize = lambda: None
        mlx_core.clear_cache = lambda: None
        mlx_core.random = SimpleNamespace(seed=lambda s: None)
        mlx_utils = types.ModuleType("mlx.utils")
        mlx_utils.tree_flatten = lambda x: []
        mlx_mod.core = mlx_core
        mlx_mod.utils = mlx_utils

        mlx_vlm = types.ModuleType("mlx_vlm")
        mlx_vlm.generate = MagicMock()
        mlx_vlm.stream_generate = MagicMock()
        mlx_vlm.load = MagicMock()
        mlx_vlm.sample_utils = SimpleNamespace(make_sampler=lambda **kw: kw)

        mlx_vlm_utils = types.ModuleType("mlx_vlm.utils")
        mlx_vlm_utils.get_model_path = MagicMock()
        mlx_vlm_utils.load_config = MagicMock()
        mlx_vlm_utils.load_processor = MagicMock()
        mlx_vlm_utils.load_image_processor = MagicMock()

        mlx_vlm_prompt = types.ModuleType("mlx_vlm.prompt_utils")
        mlx_vlm_prompt.apply_chat_template = lambda processor, config, msgs, **kw: (
            "|".join(f"{m.get('role')}:{m.get('content')}" for m in msgs)
        )

        mlx_vlm_apc = types.ModuleType("mlx_vlm.apc")
        mlx_vlm_apc.APCManager = MagicMock()
        mlx_vlm_apc.DiskBlockStore = MagicMock()

        mlx_vlm_models = types.ModuleType("mlx_vlm.models")
        mlx_vlm_cache = types.ModuleType("mlx_vlm.models.cache")
        mlx_vlm_cache.make_prompt_cache = lambda lm: [{"offset": 0}]
        mlx_vlm_models.cache = mlx_vlm_cache

        st_mod = types.ModuleType("sentence_transformers")
        st_mod.SentenceTransformer = lambda name: MagicMock()

        aiocache_mod = types.ModuleType("aiocache")
        aiocache_mod.cached = lambda **kw: (lambda fn: fn)

        mcp_types = types.ModuleType("mcp.types")
        mcp_types.TextContent = type("TextContent", (), {})
        mcp_mod = types.ModuleType("mcp")
        mcp_mod.types = mcp_types

        for name, mod in [
            ("mlx", mlx_mod),
            ("mlx.core", mlx_core),
            ("mlx.utils", mlx_utils),
            ("mlx_vlm", mlx_vlm),
            ("mlx_vlm.utils", mlx_vlm_utils),
            ("mlx_vlm.prompt_utils", mlx_vlm_prompt),
            ("mlx_vlm.apc", mlx_vlm_apc),
            ("mlx_vlm.models", mlx_vlm_models),
            ("mlx_vlm.models.cache", mlx_vlm_cache),
            ("sentence_transformers", st_mod),
            ("aiocache", aiocache_mod),
            ("mcp", mcp_mod),
            ("mcp.types", mcp_types),
        ]:
            _install(name, mod)

        # Synthetic package container so relative imports resolve to the real files
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PROJECT_ROOT / "MLXOllama")]
        pkg.tts_queue = MagicMock()
        pkg.speak_queue = None
        pkg.local_tools = SimpleNamespace(LOCAL_TOOLS={})
        pkg.mcp_client = MagicMock()
        pkg.apple_music = MagicMock()
        _install(pkg_name, pkg)
        _install(f"{pkg_name}.local_tools", pkg.local_tools)
        _install(f"{pkg_name}.mcp_client", pkg.mcp_client)
        _install(f"{pkg_name}.apple_music", pkg.apple_music)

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

        config_mod = _load_submodule("config", "config.py")
        pq_mod = _load_submodule("preemptive_queue", "preemptive_queue.py")
        common_mod = _load_submodule("common", "common.py")
        tcp_mod = _load_submodule("tool_call_parsing", "tool_call_parsing.py")
        utils_mod = _load_submodule("utils", "utils.py")
        cache_utils_mod = _load_submodule("cache_utils", "cache_utils.py")
        worker_mod = _load_submodule("worker", "worker.py")

        return SimpleNamespace(
            config=config_mod,
            preemptive_queue=pq_mod,
            common=common_mod,
            tool_call_parsing=tcp_mod,
            utils=utils_mod,
            cache_utils=cache_utils_mod,
            worker=worker_mod,
            mlx_vlm=mlx_vlm,
            mlx_vlm_utils=mlx_vlm_utils,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


class FakeTokenizer:
    """Thread-checking tokenizer that fails loudly if borrowed concurrently."""

    def __init__(self, label: str):
        self.label = label
        self.chat_template = f"template-{label}"
        self._borrow_lock = threading.Lock()
        self.threads_seen: set[str] = set()

    def _enter(self):
        if not self._borrow_lock.acquire(blocking=False):
            raise RuntimeError(f"Already borrowed tokenizer {self.label}")
        self.threads_seen.add(threading.current_thread().name)

    def _exit(self):
        self._borrow_lock.release()

    def encode(self, text: str, **_kwargs) -> list[int]:
        self._enter()
        try:
            return [ord(c) for c in text]
        finally:
            self._exit()

    def decode(self, tokens: list[int], **_kwargs) -> str:
        self._enter()
        try:
            return "".join(chr(t) for t in tokens)
        finally:
            self._exit()


class FakeProcessor:
    def __init__(self, label: str):
        self.label = label
        self.tokenizer = FakeTokenizer(label)
        self.image_processor = None


class TestPriorityQueueTokenizerIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mods = _load_real_modules()

    @classmethod
    def tearDownClass(cls):
        cls.mods.utils.inference_worker.shutdown(wait=True)

    def test_load_model_creates_separate_request_processor(self):
        utils = self.mods.utils
        worker_proc = FakeProcessor("worker")
        req_proc = FakeProcessor("request")
        req_img_proc = object()

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            (model_dir / "config.json").write_text('{"model_type": "gemma4"}', encoding="utf-8")

            fake_model = SimpleNamespace(parameters=lambda: {})

            with (
                patch.object(utils, "mlx_get_model_path", return_value=model_dir),
                patch.object(utils, "load", return_value=(fake_model, worker_proc)),
                patch.object(utils, "load_config", return_value={"model_type": "gemma4"}),
                patch.object(utils, "load_processor", return_value=req_proc) as mock_load_proc,
                patch.object(utils, "load_image_processor", return_value=req_img_proc),
            ):
                utils.load_model("test-gemma", "mlx-community/test-gemma")

        info = utils.loaded_models.pop("test-gemma")
        utils.model_ready.pop("test-gemma", None)

        mock_load_proc.assert_called_once_with(model_dir, add_detokenizer=False)
        self.assertIs(info["processor"], worker_proc)
        self.assertIs(info["request_processor"], req_proc)
        self.assertIsNot(info["processor"], info["request_processor"])
        self.assertIs(info["request_processor"].image_processor, req_img_proc)
        self.assertIs(utils.get_request_processor(info), req_proc)
        # Fallback when request_processor is absent
        self.assertIs(utils.get_request_processor({"processor": worker_proc}), worker_proc)

    def test_ha_enqueues_during_worker_prefill_and_runs_before_queued_normal_request(self):
        """Regression test for issue #1:
        While R1 is blocked inside stream_generate prefill (before yielding its first
        token) and R2 (normal) is queued behind R1, an HA request must complete
        setup_inference + tokenization without blocking on tokenizer_lock, jump to
        the front of PreemptiveQueue, and execute BEFORE R2.
        """
        utils = self.mods.utils
        worker = self.mods.worker
        cache_utils = self.mods.cache_utils

        worker_proc = FakeProcessor("worker")
        request_proc = FakeProcessor("request")
        fake_model = SimpleNamespace(config={"model_type": "gemma4"}, language_model=object())
        model_info = {
            "name": "gemma-test",
            "model": fake_model,
            "processor": worker_proc,
            "request_processor": request_proc,
        }

        r1_in_prefill = threading.Event()
        release_r1_prefill = threading.Event()
        execution_order: list[str] = []
        worker_held_tokenizer_lock: list[bool] = []

        def fake_stream_generate(model, processor, prompt, **_kwargs):
            # Must always receive the worker's exclusive processor
            assert processor is worker_proc
            # Verify worker is NOT holding tokenizer_lock during prefill/generation
            # by checking lock ownership from another check (here we inspect prompt tag).
            if "REQ_R1" in prompt:
                execution_order.append("R1")
                r1_in_prefill.set()
                # Simulate long prefill / vision encoding before first token yield
                assert release_r1_prefill.wait(timeout=5.0), "Timed out waiting to release R1"
                # Yield a single token and immediately finish (worst-case race window!)
                yield SimpleNamespace(text="r1-done", token=1)
            elif "REQ_HA" in prompt:
                execution_order.append("HA")
                yield SimpleNamespace(text="ha-done", token=2)
            elif "REQ_R2" in prompt:
                execution_order.append("R2")
                yield SimpleNamespace(text="r2-done", token=3)
            else:
                execution_order.append(f"OTHER:{prompt}")
                yield SimpleNamespace(text="other", token=4)

        async def run_scenario():
            # Keep dynamic cache simple (miss) and static HA cache warm
            cache_utils.static_caches["HA"] = [{"offset": 0}]
            with (
                patch.object(worker, "stream_generate", side_effect=fake_stream_generate),
                patch.object(cache_utils.dynamic_cache, "fetch_nearest_cache", return_value=(None, [])),
                patch.object(cache_utils.dynamic_cache, "insert_cache"),
                patch.object(cache_utils, "_save_static_caches", new=MagicMock(side_effect=lambda: asyncio.sleep(0))),
            ):
                # Start R1 (normal) and wait until it is inside prefill
                r1_opts = await worker.setup_inference(
                    [{"role": "user", "content": "REQ_R1"}],
                    model_info=model_info,
                )
                r1_q, r1_fut = worker.submit_inference(r1_opts, priority=False)
                self.assertTrue(r1_in_prefill.wait(timeout=5.0))

                # Queue R2 (normal) behind R1
                r2_opts = await worker.setup_inference(
                    [{"role": "user", "content": "REQ_R2"}],
                    model_info=model_info,
                )
                r2_q, r2_fut = worker.submit_inference(r2_opts, priority=False)

                # Verify tokenizer_lock is NOT held while R1 is in prefill
                acquired = utils.tokenizer_lock.acquire(blocking=False)
                worker_held_tokenizer_lock.append(not acquired)
                if acquired:
                    utils.tokenizer_lock.release()

                # Now start an HA request via generate_stream while R1 is STILL in prefill.
                ha_messages = [
                    {"role": "system", "content": f"{cache_utils.HA_MARKER}\nSystem"},
                    {"role": "user", "content": "REQ_HA"},
                ]
                ha_state: dict = {}

                async def run_ha():
                    chunks = []
                    async for chunk in worker.generate_stream(
                        True, model_info, ha_messages, {}, state=ha_state
                    ):
                        chunks.append(chunk)
                    return chunks

                ha_task = asyncio.create_task(run_ha())

                # Wait until HA has completed setup_inference + tokenization and enqueued
                # its future onto inference_worker WHILE R1 is still stuck in prefill!
                deadline = asyncio.get_running_loop().time() + 3.0
                while "future" not in ha_state:
                    if asyncio.get_running_loop().time() > deadline:
                        self.fail("HA request blocked before enqueueing while R1 was in prefill!")
                    await asyncio.sleep(0.01)

                # Confirm HA is at the front of the queue ahead of R2 while R1 is still running
                snapshot = utils.inference_worker.tasks.snapshot()
                self.assertEqual(len(snapshot), 2)
                self.assertIs(snapshot[0][0], ha_state["future"])
                self.assertIs(snapshot[1][0], r2_fut)

                # Release R1's prefill; R1 finishes immediately after its single token
                release_r1_prefill.set()

                ha_chunks = await asyncio.wait_for(ha_task, timeout=5.0)
                await asyncio.wrap_future(r1_fut)
                await asyncio.wrap_future(r2_fut)
                self.assertTrue(any("ha-done" in c for c in ha_chunks))

        asyncio.run(run_scenario())

        self.assertEqual(worker_held_tokenizer_lock, [False])
        self.assertEqual(execution_order, ["R1", "HA", "R2"])
        # Worker processor was never touched outside Hermes_Thinker
        self.assertEqual(worker_proc.tokenizer.threads_seen, {"Hermes_Thinker"})

    def test_ha_enqueues_during_dummy_inference_without_blocking(self):
        """While run_dummy_inference() runs on Hermes_Thinker, tokenizer_lock must
        not be held when a separate request_processor is configured.
        """
        utils = self.mods.utils
        worker = self.mods.worker

        worker_proc = FakeProcessor("worker")
        request_proc = FakeProcessor("request")
        fake_model = SimpleNamespace(config={"model_type": "gemma4"}, language_model=object())
        model_info = {
            "name": "gemma-dummy",
            "model": fake_model,
            "processor": worker_proc,
            "request_processor": request_proc,
        }

        dummy_running = threading.Event()
        release_dummy = threading.Event()
        order: list[str] = []

        def fake_generate(model, processor, **_kwargs):
            assert processor is worker_proc
            order.append("DUMMY")
            dummy_running.set()
            assert release_dummy.wait(timeout=5.0)
            return "ok"

        with (
            patch.dict(utils.loaded_models, {"gemma-dummy": model_info}, clear=True),
            patch.object(worker, "generate", side_effect=fake_generate),
        ):
            dummy_thread = threading.Thread(target=worker.run_dummy_inference)
            dummy_thread.start()
            self.assertTrue(dummy_running.wait(timeout=5.0))

            # Queue a normal task behind dummy inference
            normal_fut = utils.inference_worker.submit(lambda: order.append("NORMAL"), priority=False)

            # tokenizer_lock must be free so HA can tokenize and enqueue at front
            acquired = utils.tokenizer_lock.acquire(blocking=False)
            self.assertTrue(acquired, "run_dummy_inference should not hold tokenizer_lock with separate processors")
            utils.tokenizer_lock.release()

            ha_fut = utils.inference_worker.submit(lambda: order.append("HA"), priority=True)

            release_dummy.set()
            dummy_thread.join(timeout=5.0)
            ha_fut.result(timeout=5.0)
            normal_fut.result(timeout=5.0)

        self.assertEqual(order, ["DUMMY", "HA", "NORMAL"])

    def test_shared_processor_fallback_still_acquires_tokenizer_lock(self):
        """If model_info lacks request_processor, worker still guards with tokenizer_lock."""
        utils = self.mods.utils
        worker = self.mods.worker

        shared_proc = FakeProcessor("shared")
        fake_model = SimpleNamespace(config={"model_type": "gemma4"}, language_model=object())
        opts = worker.InferenceOptions(
            model=fake_model,
            processor=shared_proc,
            prompt_tokens=shared_proc.tokenizer.encode("hello"),
            cache=[{"offset": 0}],
            base_tokens=[],
            model_name="shared-test",
            request_processor=None,
        )

        lock_held_during_next = threading.Event()
        check_done = threading.Event()

        def fake_stream_generate(model, processor, prompt, **_kwargs):
            # Hold inside first next(gen) until the main thread checks tokenizer_lock
            lock_held_during_next.set()
            check_done.wait(timeout=5.0)
            yield SimpleNamespace(text="ok", token=1)

        with (
            patch.object(worker, "stream_generate", side_effect=fake_stream_generate),
            patch.object(self.mods.cache_utils.dynamic_cache, "insert_cache"),
        ):
            _, fut = worker.submit_inference(opts, priority=True)
            self.assertTrue(lock_held_during_next.wait(timeout=5.0))
            # From main thread, tokenizer_lock MUST be held by Hermes_Thinker
            self.assertFalse(utils.tokenizer_lock.acquire(blocking=False))
            check_done.set()
            fut.result(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
