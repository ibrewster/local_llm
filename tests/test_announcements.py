"""Unit tests for MLXOllama.announcements and the POST /announce endpoint."""

import asyncio
import importlib.util
import json
import queue
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import quart


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_modules():
    """Load MLXOllama announcements and main with lightweight stubs (no Metal)."""
    pkg_name = "_mlxollama_announce_test"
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
        _load_submodule("goodnight", "goodnight.py")
        _load_submodule("worker", "worker.py")
        announcements_mod = _load_submodule("announcements", "announcements.py")
        main_mod = _load_submodule("main", "main.py")

        return SimpleNamespace(
            pkg=pkg,
            app=pkg.app,
            utils=utils_mod,
            announcements=announcements_mod,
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


class TestAnnouncements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mods = _load_modules()

    @classmethod
    def tearDownClass(cls):
        cls.mods.utils.inference_worker.shutdown(wait=True)

    def setUp(self):
        _drain(self.mods.pkg.speak_queue)
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        bag_patch = patch.object(
            self.mods.announcements,
            "ANNOUNCE_BAG_PATH",
            Path(self._tmp_dir.name) / "announce_bag.json",
        )
        bag_patch.start()
        self.addCleanup(bag_patch.stop)

    def _post(self, path: str, payload):
        async def _run():
            client = self.mods.app.test_client()
            resp = await client.post(path, json=payload)
            return resp.status_code, await resp.get_json()

        return asyncio.run(_run())

    def test_bundled_prompt_and_personas_are_valid(self):
        ann = self.mods.announcements
        template = ann.ANNOUNCE_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        personas = ann.load_personas()

        self.assertIn("{persona}", template)
        self.assertEqual(len(personas), 10)

        by_name = {p["name"]: p for p in personas}
        self.assertEqual(by_name["herald"]["voice"], "am_onyx")
        self.assertEqual(by_name["herald"]["speed"], 0.92)
        self.assertEqual(by_name["herald"]["sound"], "herald")

        self.assertEqual(by_name["pirate_captain"]["voice"], "am_fenrir")
        self.assertEqual(by_name["pirate_captain"]["speed"], 1.05)
        self.assertEqual(by_name["pirate_captain"]["sound"], "foghorn")

        self.assertEqual(by_name["ship_computer"]["sound"], "ship_computer")
        self.assertEqual(by_name["radio_announcer"]["sound"], "radio_chime")
        self.assertEqual(by_name["victorian_butler"]["sound"], "service_bell")
        self.assertEqual(by_name["sports_commentator"]["sound"], "stadium_organ")
        self.assertNotIn("sound", by_name["british_librarian"])

        sounds_dir = PROJECT_ROOT / "MLXOllama" / "Sounds"
        for persona in personas:
            sound = persona.get("sound")
            if sound not in (None, "default"):
                matching = list(sounds_dir.glob(f"{sound}.*"))
                self.assertTrue(
                    matching,
                    msg=f"Sound {sound!r} for persona {persona['name']!r} not found in {sounds_dir}",
                )

    def test_pick_persona_cycles_all_personas_and_persists_across_restarts(self):
        ann = self.mods.announcements
        personas = ann.load_personas()
        expected_names = {p["name"] for p in personas}
        seeded = random.Random(42)

        with patch.object(ann.random, "shuffle", side_effect=seeded.shuffle):
            # Draw 5 full cycles: every cycle of N visits each persona once, with no back-to-back repeats
            all_picks = [ann.pick_persona(personas=personas)["name"] for _ in range(len(personas) * 5)]
            for cycle in range(5):
                chunk = all_picks[cycle * len(personas) : (cycle + 1) * len(personas)]
                self.assertEqual(set(chunk), expected_names)
            for prev, curr in zip(all_picks, all_picks[1:]):
                self.assertNotEqual(prev, curr)

            # Verify persisted file tracks remaining deck mid-cycle
            bag_file = Path(self._tmp_dir.name) / "mid_cycle_bag.json"
            first_half = [ann.pick_persona(personas=personas, bag_path=bag_file)["name"] for _ in range(4)]
            saved = json.loads(bag_file.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["remaining"]), len(personas) - 4)
            self.assertEqual(saved["last"], first_half[-1])
            # Completing the cycle using the saved file visits the remaining 6 personas
            second_half = [ann.pick_persona(personas=personas, bag_path=bag_file)["name"] for _ in range(6)]
            self.assertEqual(set(first_half + second_half), expected_names)

    def test_pick_persona_explicit_name_removes_from_current_bag(self):
        ann = self.mods.announcements
        personas = ann.load_personas()
        bag_file = Path(self._tmp_dir.name) / "explicit_bag.json"
        seeded = random.Random(7)

        with patch.object(ann.random, "shuffle", side_effect=seeded.shuffle):
            # Start a cycle, then explicitly request one of the remaining personas
            first = ann.pick_persona(personas=personas, bag_path=bag_file)["name"]
            saved = json.loads(bag_file.read_text(encoding="utf-8"))
            pinned = saved["remaining"][-1]

            chosen = ann.pick_persona(pinned, personas=personas, bag_path=bag_file)["name"]
            self.assertEqual(chosen, pinned)

            # Drawing the rest of the cycle should not repeat `first` or `pinned`
            rest = [ann.pick_persona(personas=personas, bag_path=bag_file)["name"] for _ in range(len(personas) - 2)]
            self.assertEqual(set([first, pinned] + rest), {p["name"] for p in personas})

    def test_edits_to_prompt_and_persona_files_take_effect_immediately(self):
        ann = self.mods.announcements
        with tempfile.TemporaryDirectory() as tmp:
            prompt_file = Path(tmp) / "announce_system.txt"
            personas_file = Path(tmp) / "announce_personas.json"

            prompt_file.write_text("First template: {persona}", encoding="utf-8")
            personas_file.write_text(
                json.dumps([{"name": "alpha", "persona": "alpha persona", "voice": "am_onyx", "speed": 1.0}]),
                encoding="utf-8",
            )

            with (
                patch.object(ann, "ANNOUNCE_SYSTEM_PROMPT_PATH", prompt_file),
                patch.object(ann, "ANNOUNCE_PERSONAS_PATH", personas_file),
            ):
                status1, body1 = self._post("/announce", {"prompt": "Laundry is done."})
                self.assertEqual(status1, 202)
                self.assertEqual(body1["persona"], "alpha")
                items1 = _drain(self.mods.pkg.speak_queue)
                self.assertEqual(items1[0][0], "First template: alpha persona")

                prompt_file.write_text("Updated template for {persona}!", encoding="utf-8")
                personas_file.write_text(
                    json.dumps([{"name": "beta", "persona": "beta persona", "voice": "bf_emma", "speed": 0.9, "sound": "doorbell"}]),
                    encoding="utf-8",
                )

                status2, body2 = self._post("/announce", {"prompt": "Laundry is done."})
                self.assertEqual(status2, 202)
                self.assertEqual(body2, {
                    "status": "accepted",
                    "persona": "beta",
                    "voice": "bf_emma",
                    "speed": 0.9,
                    "sound": "doorbell",
                })
                items2 = _drain(self.mods.pkg.speak_queue)
                self.assertEqual(items2[0][0], "Updated template for beta persona!")

    def test_announce_endpoint_random_persona_enqueues_speak_queue(self):
        status, body = self._post(
            "/announce",
            {"prompt": "A delivery courier is currently 3 stops away from the house."},
        )
        self.assertEqual(status, 202)
        self.assertEqual(body["status"], "accepted")

        items = _drain(self.mods.pkg.speak_queue)
        self.assertEqual(len(items), 1)
        system, prompt, speed, voice, sound = items[0]
        self.assertEqual(prompt, "A delivery courier is currently 3 stops away from the house.")
        self.assertEqual(speed, body["speed"])
        self.assertEqual(voice, body["voice"])
        self.assertEqual(sound, body["sound"])
        self.assertNotIn("{persona}", system)
        self.assertIn("smart home announcement system", system)

    def test_announce_endpoint_named_persona_and_per_persona_sounds(self):
        status, body = self._post(
            "/announce",
            {"prompt": "Dinner is ready.", "persona": "Herald"},
        )
        self.assertEqual(status, 202)
        self.assertEqual(body, {
            "status": "accepted",
            "persona": "herald",
            "voice": "am_onyx",
            "speed": 0.92,
            "sound": "herald",
        })
        items = _drain(self.mods.pkg.speak_queue)
        self.assertEqual(len(items), 1)
        system, prompt, speed, voice, sound = items[0]
        self.assertIn("medieval-style royal herald", system)
        self.assertEqual(prompt, "Dinner is ready.")
        self.assertEqual((speed, voice, sound), (0.92, "am_onyx", "herald"))

        status2, body2 = self._post(
            "/announce",
            {"prompt": "The dryer has finished.", "persona": "pirate_captain"},
        )
        self.assertEqual(status2, 202)
        self.assertEqual(body2["sound"], "foghorn")
        items2 = _drain(self.mods.pkg.speak_queue)
        self.assertEqual(items2[0][4], "foghorn")

    def test_announce_endpoint_ignores_voice_speed_and_sound_in_request(self):
        status, body = self._post(
            "/announce",
            {
                "prompt": "Someone is at the front door.",
                "persona": "herald",
                "voice": "af_bella",
                "speed": 1.5,
                "sound": "doorbell",
            },
        )
        self.assertEqual(status, 202)
        self.assertEqual(body, {
            "status": "accepted",
            "persona": "herald",
            "voice": "am_onyx",
            "speed": 0.92,
            "sound": "herald",
        })
        items = _drain(self.mods.pkg.speak_queue)
        self.assertEqual(items[0][2:], (0.92, "am_onyx", "herald"))

    def test_announce_endpoint_validation_errors(self):
        for bad in (
            {},
            {"prompt": "   "},
            {"prompt": 123},
            {"prompt": "Hi", "persona": "nonexistent"},
            {"prompt": "Hi", "persona": 123},
        ):
            status, body = self._post("/announce", bad)
            self.assertEqual(status, 400, msg=f"Expected 400 for {bad!r}, got {status}: {body}")
            self.assertIn("error", body)
            self.assertEqual(_drain(self.mods.pkg.speak_queue), [])

    def test_announce_endpoint_returns_500_on_bad_config_file(self):
        ann = self.mods.announcements
        with patch.object(ann, "load_personas", side_effect=FileNotFoundError("missing")):
            status, body = self._post("/announce", {"prompt": "Test message."})
        self.assertEqual(status, 500)
        self.assertIn("error", body)
        self.assertEqual(_drain(self.mods.pkg.speak_queue), [])

    def test_announce_logs_selected_persona_and_prompt(self):
        with self.assertLogs(level="INFO") as logs:
            status1, body1 = self._post("/announce", {"prompt": "Dinner is ready.", "persona": "herald"})
            status2, body2 = self._post("/announce", {"prompt": "Dryer finished."})

        self.assertEqual(status1, 202)
        self.assertEqual(status2, 202)
        output = "\n".join(logs.output)
        self.assertIn("selected persona=herald (requested)", output)
        self.assertIn("prompt='Dinner is ready.'", output)
        self.assertIn(f"selected persona={body2['persona']} (random)", output)
        self.assertIn("prompt='Dryer finished.'", output)


if __name__ == "__main__":
    unittest.main()
