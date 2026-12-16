"""Unit tests for the stateless goodnight shuffle bag in MLXOllama.worker."""

import datetime
import importlib.util
import random
import sys
import types
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_worker_module():
    """Load MLXOllama/worker.py with lightweight stubs so tests run without Metal."""
    pkg_name = "_mlxollama_goodnight_test"
    saved = {}

    def _install(name, module):
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        mlx_mod = types.ModuleType("mlx")
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.random = SimpleNamespace(seed=lambda s: None)
        mlx_mod.core = mlx_core

        mlx_vlm = types.ModuleType("mlx_vlm")
        mlx_vlm.generate = MagicMock()
        mlx_vlm.stream_generate = MagicMock()
        mlx_vlm.sample_utils = SimpleNamespace(make_sampler=lambda **kw: kw)

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PROJECT_ROOT / "MLXOllama")]
        pkg.utils = SimpleNamespace(inference_worker=MagicMock())
        pkg.config = MagicMock()
        pkg.local_tools = MagicMock()
        pkg.tts_queue = MagicMock()
        pkg.cache_utils = SimpleNamespace(get_cache=MagicMock())
        pkg.mcp_client = MagicMock()
        pkg.common = SimpleNamespace(message_text=lambda x: str(x))
        pkg.tool_call_parsing = SimpleNamespace(parse_tool_calls=MagicMock())

        for name, mod in [
            ("mlx", mlx_mod),
            ("mlx.core", mlx_core),
            ("mlx_vlm", mlx_vlm),
            (pkg_name, pkg),
            (f"{pkg_name}.utils", pkg.utils),
            (f"{pkg_name}.config", pkg.config),
            (f"{pkg_name}.local_tools", pkg.local_tools),
            (f"{pkg_name}.tts_queue", pkg.tts_queue),
            (f"{pkg_name}.cache_utils", pkg.cache_utils),
            (f"{pkg_name}.mcp_client", pkg.mcp_client),
            (f"{pkg_name}.common", pkg.common),
            (f"{pkg_name}.tool_call_parsing", pkg.tool_call_parsing),
        ]:
            _install(name, mod)

        fqname = f"{pkg_name}.worker"
        spec = importlib.util.spec_from_file_location(
            fqname,
            str(PROJECT_ROOT / "MLXOllama" / "worker.py"),
        )
        assert spec is not None and spec.loader is not None
        worker_mod = importlib.util.module_from_spec(spec)
        worker_mod.__package__ = pkg_name
        _install(fqname, worker_mod)
        spec.loader.exec_module(worker_mod)
        return worker_mod
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


worker = _load_worker_module()


class TestGoodnightShuffleBag(unittest.TestCase):
    def setUp(self):
        self.all_items = [
            (cat, name, desc)
            for cat, items in worker.alaskan_content.items()
            for name, desc in items
        ]
        self.pool_size = len(self.all_items)

    def test_exact_uniform_coverage_every_cycle(self):
        """Every cycle of N consecutive days visits every item exactly once."""
        # Align to the start of a cycle so we test full cycle boundaries cleanly
        start_ordinal = (datetime.date(2026, 1, 1).toordinal() // self.pool_size) * self.pool_size
        num_cycles = 20

        for cycle_offset in range(num_cycles):
            cycle_start = start_ordinal + cycle_offset * self.pool_size
            picks = [
                worker._pick_goodnight_item(datetime.date.fromordinal(cycle_start + i))
                for i in range(self.pool_size)
            ]
            self.assertEqual(len(picks), self.pool_size)
            self.assertEqual(set(picks), set(self.all_items))

    def test_deterministic_and_independent_of_global_random(self):
        """Same date always yields the same item regardless of global random state."""
        day = datetime.date(2026, 12, 16)
        random.seed(1)
        pick1 = worker._pick_goodnight_item(day)
        random.seed(99999)
        pick2 = worker._pick_goodnight_item(day)
        self.assertEqual(pick1, pick2)

    def test_streak_limits_and_non_predictable_mix_across_boundaries(self):
        """No 3+ animals or 7+ objects in a row (even across cycle boundaries),
        while still varying naturally rather than alternating rigidly."""
        start_date = datetime.date(2026, 1, 1)
        num_days = self.pool_size * 20  # 1,500 consecutive days across 20 cycles

        picks = [
            worker._pick_goodnight_item(start_date + datetime.timedelta(days=offset))
            for offset in range(num_days)
        ]

        animal_runs: list[int] = []
        object_runs: list[int] = []
        cur_cat = picks[0][0]
        cur_len = 1
        for cat, _, _ in picks[1:]:
            if cat == cur_cat:
                cur_len += 1
            else:
                (animal_runs if cur_cat == "Alaskan Animals" else object_runs).append(cur_len)
                cur_cat = cat
                cur_len = 1
        (animal_runs if cur_cat == "Alaskan Animals" else object_runs).append(cur_len)

        self.assertLessEqual(max(animal_runs), worker._GOODNIGHT_MAX_ANIMAL_STREAK)
        self.assertLessEqual(max(object_runs), worker._GOODNIGHT_MAX_OTHER_STREAK)

        # Verify natural variety (not fixed/predictable switching)
        animal_counts = Counter(animal_runs)
        object_counts = Counter(object_runs)
        self.assertGreater(animal_counts[1], 0)
        self.assertGreater(animal_counts[2], 0)
        for length in (1, 2, 3, 4):
            self.assertGreater(object_counts[length], 0)

    def test_boundary_cooldown_prevents_quick_repeats(self):
        """No item repeats within _GOODNIGHT_BOUNDARY_COOLDOWN days across cycle boundaries."""
        start_date = datetime.date(2026, 1, 1)
        num_days = self.pool_size * 20

        last_seen: dict[tuple[str, str], int] = {}
        min_gap = num_days
        for day_idx in range(num_days):
            cat, name, _ = worker._pick_goodnight_item(
                start_date + datetime.timedelta(days=day_idx)
            )
            key = (cat, name)
            if key in last_seen:
                min_gap = min(min_gap, day_idx - last_seen[key])
            last_seen[key] = day_idx

        self.assertGreater(min_gap, worker._GOODNIGHT_BOUNDARY_COOLDOWN)

    def test_small_content_edge_case(self):
        """Tiny content dicts (where cooldown == 0) still cycle cleanly."""
        tiny_content = {
            "Alaskan Animals": [("Moose", "big deer")],
            "Alaskan Lifestyle Object": [("Ulu", "curved knife"), ("Qulliq", "oil lamp")],
        }
        start = datetime.date(2026, 6, 1)
        picks = [
            worker._pick_goodnight_item(start + datetime.timedelta(days=i), content=tiny_content)
            for i in range(6)
        ]
        # Every block of 3 consecutive days aligned to cycle contains all 3 items
        self.assertEqual(len(set(picks)), 3)

    def test_build_goodnight_request_uses_patched_datetime(self):
        """_build_goodnight_request respects monkeypatched worker.datetime (like try_goodnight.py)."""
        fake_now = datetime.datetime(2026, 12, 16, 21, 0, 0)

        class _FakeDatetime(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return fake_now

        fake_datetime_module = SimpleNamespace(**{**vars(datetime), "datetime": _FakeDatetime})
        expected_cat, expected_item, expected_desc = worker._pick_goodnight_item(fake_now.date())

        with mock.patch.dict(vars(worker), {"datetime": fake_datetime_module}):
            messages, sampler = worker._build_goodnight_request("It is bedtime.")

        user_content = messages[1]["content"]
        self.assertIn(f"SPECIAL_ITEM = {expected_item}", user_content)
        self.assertIn(f"ITEM_DESCRIPTION = {expected_desc}", user_content)
        self.assertIn("CURRENT_MONTH = December", user_content)
        self.assertIn(worker.WEEKLY_STYLES["Wednesday"], user_content)
        self.assertEqual(sampler, {"temp": 0.95, "top_p": 0.92})
        self.assertIn(expected_cat, worker.alaskan_content)


if __name__ == "__main__":
    unittest.main()
