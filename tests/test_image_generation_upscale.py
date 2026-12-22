"""Unit tests for image size planning, MLX Real-ESRGAN helpers, and /v1/images/generations."""

import base64
import importlib.util
import io
import queue
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from PIL import Image
import quart
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_modules():
    """Load upscaler, image_generation, and openai modules with lightweight MLX stubs."""
    pkg_name = "_mlxollama_img_upscale_test"
    saved = {}

    def _install(name, module):
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        mlx_mod = types.ModuleType("mlx")
        mlx_mod.__path__ = []
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.set_cache_limit = MagicMock(return_value=0)
        mlx_core.clear_cache = MagicMock()
        mlx_core.eval = MagicMock()
        mlx_mod.core = mlx_core

        for name, mod in [
            ("mlx", mlx_mod),
            ("mlx.core", mlx_core),
        ]:
            _install(name, mod)

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PROJECT_ROOT / "MLXOllama")]
        pkg.app = quart.Quart(pkg_name)
        pkg.tts_queue = queue.Queue()
        pkg.speak_queue = queue.Queue()
        pkg.utils = SimpleNamespace(
            loaded_models={},
            inference_worker=MagicMock(),
            EMBED_MODEL_NAME="embed",
            embed_model=MagicMock(),
        )
        pkg.worker = MagicMock()
        pkg.mcp_client = MagicMock()
        _install(pkg_name, pkg)
        for sub in ("utils", "worker", "mcp_client"):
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

        config_mod = _load_submodule("config", "config.py")
        _load_submodule("common", "common.py")
        upscaler_mod = _load_submodule("upscaler", "upscaler.py")
        image_gen_mod = _load_submodule("image_generation", "image_generation.py")
        openai_mod = _load_submodule("openai", "openai.py")
        return SimpleNamespace(
            app=pkg.app,
            config=config_mod,
            upscaler=upscaler_mod,
            image_generation=image_gen_mod,
            openai=openai_mod,
            mlx_core=mlx_core,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


MODS = _load_modules()


class TestPlanGenerationSize(unittest.TestCase):
    def test_native_sizes_skip_upscaler(self):
        for w, h in [(512, 512), (1024, 1024), (1280, 720), (1344, 768), (768, 1024)]:
            gen_w, gen_h, use_upscaler = MODS.image_generation.plan_generation_size(w, h)
            self.assertEqual((gen_w, gen_h), (w, h))
            self.assertFalse(use_upscaler)

    def test_1920x1080_uses_scaled_multiple_of_16_plus_upscale(self):
        gen_w, gen_h, use_upscaler = MODS.image_generation.plan_generation_size(1920, 1080)
        self.assertEqual((gen_w, gen_h), (1344, 752))
        self.assertTrue(use_upscaler)
        self.assertEqual(gen_w % 16, 0)
        self.assertEqual(gen_h % 16, 0)

    def test_portrait_1080x1920_uses_scaled_multiple_of_16_plus_upscale(self):
        gen_w, gen_h, use_upscaler = MODS.image_generation.plan_generation_size(1080, 1920)
        self.assertEqual((gen_w, gen_h), (752, 1344))
        self.assertTrue(use_upscaler)

    def test_2048x2048_uses_1024x1024_plus_upscale(self):
        gen_w, gen_h, use_upscaler = MODS.image_generation.plan_generation_size(2048, 2048)
        self.assertEqual((gen_w, gen_h), (1024, 1024))
        self.assertTrue(use_upscaler)

    def test_1792x1024_and_1536x1024_use_upscale_near_1mp(self):
        gen_w, gen_h, use_upscaler = MODS.image_generation.plan_generation_size(1792, 1024)
        self.assertEqual((gen_w, gen_h), (1328, 768))
        self.assertTrue(use_upscaler)

        gen_w, gen_h, use_upscaler = MODS.image_generation.plan_generation_size(1536, 1024)
        self.assertEqual((gen_w, gen_h), (1232, 832))
        self.assertTrue(use_upscaler)

    def test_small_non_multiple_of_16_ceils_to_16_without_upscaler(self):
        self.assertEqual(
            MODS.image_generation.plan_generation_size(1000, 1000),
            (1008, 1008, False),
        )
        self.assertEqual(
            MODS.image_generation.plan_generation_size(800, 600),
            (800, 608, False),
        )

    def test_every_upscaled_plan_meets_or_exceeds_target_after_2x(self):
        for w, h in [
            (1920, 1080),
            (1920, 1088),
            (1600, 900),
            (1536, 1024),
            (1792, 1024),
            (2048, 2048),
            (2048, 600),
            (600, 2048),
        ]:
            gen_w, gen_h, use_upscaler = MODS.image_generation.plan_generation_size(w, h)
            self.assertTrue(use_upscaler)
            self.assertEqual(gen_w % 16, 0)
            self.assertEqual(gen_h % 16, 0)
            self.assertGreaterEqual(gen_w * 2, w)
            self.assertGreaterEqual(gen_h * 2, h)
            self.assertLessEqual(gen_w, 2048)
            self.assertLessEqual(gen_h, 2048)


class TestUpscalerHelpers(unittest.TestCase):
    def test_pixel_unshuffle_nhwc_matches_pytorch_nchw(self):
        """Our NHWC pixel_unshuffle channel order matches torch.nn.functional.pixel_unshuffle."""
        rng = np.random.default_rng(42)
        nhwc = rng.random((2, 10, 14, 3), dtype=np.float32)

        actual_nhwc = MODS.upscaler.pixel_unshuffle_nhwc_np(nhwc, scale=2)

        nchw_torch = torch.from_numpy(nhwc.transpose(0, 3, 1, 2))
        expected_nchw = F.pixel_unshuffle(nchw_torch, downscale_factor=2).numpy()
        expected_nhwc = expected_nchw.transpose(0, 2, 3, 1)

        np.testing.assert_allclose(actual_nhwc, expected_nhwc, rtol=0, atol=0)

    def test_convert_pytorch_state_dict_extracts_params_ema_and_transposes_conv(self):
        conv_w = torch.arange(64 * 12 * 3 * 3, dtype=torch.float32).reshape(64, 12, 3, 3)
        bias = torch.arange(64, dtype=torch.float32)
        checkpoint = {
            "params": {"conv_first.weight": torch.zeros_like(conv_w)},
            "params_ema": {
                "conv_first.weight": conv_w,
                "conv_first.bias": bias,
            },
        }

        converted = MODS.upscaler.convert_pytorch_state_dict(checkpoint)

        self.assertEqual(converted["conv_first.weight"].shape, (64, 3, 3, 12))
        self.assertEqual(converted["conv_first.bias"].shape, (64,))
        np.testing.assert_array_equal(
            converted["conv_first.weight"],
            conv_w.numpy().transpose(0, 2, 3, 1),
        )
        np.testing.assert_array_equal(converted["conv_first.bias"], bias.numpy())

    def test_compute_tile_boxes_covers_entire_image_without_gaps_or_overlap(self):
        for w, h in [(1280, 720), (512, 512), (513, 333), (1024, 1024)]:
            boxes = MODS.upscaler.compute_tile_boxes(w, h, tile_size=512, tile_pad=16, scale=2)
            coverage = np.zeros((h * 2, w * 2), dtype=np.int32)
            for box in boxes:
                in_w = box["in_x1"] - box["in_x0"]
                in_h = box["in_y1"] - box["in_y0"]
                out_w = box["out_x1"] - box["out_x0"]
                out_h = box["out_y1"] - box["out_y0"]
                crop_w = box["crop_x1"] - box["crop_x0"]
                crop_h = box["crop_y1"] - box["crop_y0"]
                self.assertEqual((out_w, out_h), (crop_w, crop_h))
                self.assertGreaterEqual(box["crop_x0"], 0)
                self.assertGreaterEqual(box["crop_y0"], 0)
                self.assertLessEqual(box["crop_x1"], in_w * 2)
                self.assertLessEqual(box["crop_y1"], in_h * 2)
                coverage[box["out_y0"]:box["out_y1"], box["out_x0"]:box["out_x1"]] += 1
            self.assertTrue(np.all(coverage == 1), f"Invalid coverage for {w}x{h}")


class TestImageGenerationPipelineAndEndpoint(unittest.IsolatedAsyncioTestCase):
    def test_load_image_model_matches_longest_prefix(self):
        fake_model = MagicMock()
        fake_cls = MagicMock(return_value=fake_model)
        fake_mod = SimpleNamespace(QwenImage21=fake_cls)
        fake_model_config = SimpleNamespace(from_name=MagicMock(return_value="cfg"))
        mflux_cfg_mod = types.ModuleType("mflux.models.common.config")
        mflux_cfg_mod.ModelConfig = fake_model_config  # type: ignore[attr-defined]

        with (
            patch.object(MODS.config, "IMAGE_MODEL", "qwen-image-2.1-turbo"),
            patch.object(MODS.image_generation.importlib, "import_module", return_value=fake_mod),
            patch.dict(sys.modules, {"mflux.models.common.config": mflux_cfg_mod}),
        ):
            model, name, gen_kwargs = MODS.image_generation._load_image_model()

        self.assertIs(model, fake_model)
        self.assertEqual(name, "qwen-image-2.1-turbo")
        self.assertEqual(gen_kwargs, {"num_inference_steps": 8, "guidance": 1.0})

    def test_should_rewrite_prompt_preserves_quoted_and_detailed_prompts(self):
        self.assertTrue(MODS.image_generation._should_rewrite_prompt("a red cabin under northern lights"))
        self.assertFalse(
            MODS.image_generation._should_rewrite_prompt(
                'Church welcome slide saying "Welcome to Worship"'
            )
        )
        long_prompt = (
            "A breathtaking cinematic shot of a pack of wolves silhouetted against a brilliant, "
            "swirling aurora borealis over a snow-covered Alaskan mountain ridge with emerald green "
            "and violet curtains of light illuminating the landscape."
        )
        self.assertFalse(MODS.image_generation._should_rewrite_prompt(long_prompt))

    async def test_generate_image_passes_quoted_prompt_verbatim_without_llm_rewrite(self):
        from concurrent.futures import Future

        prompt = (
            'Winter church welcome slide for Golden Heart Calvary Chapel with "Welcome to Worship" '
            'and "Mingle and greet someone. We are glad you are here."'
        )
        fake_bytes = b"png-bytes"

        def _fake_submit(fn, *args, **kwargs):
            fut = Future()
            fut.set_result(fn(*args, **kwargs))
            return fut

        with (
            patch.object(MODS.image_generation.utils.inference_worker, "submit", side_effect=_fake_submit) as mock_submit,
            patch.object(MODS.image_generation, "_generate_image_sync", return_value=fake_bytes) as mock_sync,
            patch.object(MODS.image_generation.worker, "generate_stream") as mock_llm,
        ):
            result = await MODS.image_generation.generate_image(prompt, width=1920, height=1080)

        self.assertEqual(result, fake_bytes)
        mock_llm.assert_not_called()
        mock_submit.assert_called_once()
        mock_sync.assert_called_once_with(prompt, seed=None, width=1920, height=1080)

    def test_generate_image_sync_1920x1080_runs_qwen_then_upscaler_then_lanczos(self):
        fake_model = MagicMock()
        fake_model.generate_image.side_effect = lambda **kw: SimpleNamespace(
            image=Image.new("RGB", (kw["width"], kw["height"]), color=(10, 20, 30))
        )

        upscale_calls = []

        def fake_upscale(img):
            upscale_calls.append((img.width, img.height))
            return Image.new("RGB", (img.width * 2, img.height * 2), color=(40, 50, 60))

        with (
            patch.dict(sys.modules, {"mlx": types.ModuleType("mlx"), "mlx.core": MODS.mlx_core}),
            patch.object(
                MODS.image_generation,
                "_load_image_model",
                return_value=(
                    fake_model,
                    "qwen-image-2.1-turbo",
                    {"num_inference_steps": 8, "guidance": 1.0},
                ),
            ),
            patch.object(MODS.image_generation.upscaler, "upscale_image", side_effect=fake_upscale),
            patch.object(MODS.image_generation.upscaler, "unload_upscaler") as mock_unload_upscaler,
        ):
            png_bytes = MODS.image_generation._generate_image_sync(
                "aurora over mountains",
                seed=123,
                width=1920,
                height=1080,
            )

        fake_model.generate_image.assert_called_once_with(
            prompt="aurora over mountains",
            seed=123,
            num_inference_steps=8,
            guidance=1.0,
            width=1344,
            height=752,
        )
        self.assertEqual(upscale_calls, [(1344, 752)])
        mock_unload_upscaler.assert_called_once()
        out_img = Image.open(io.BytesIO(png_bytes))
        self.assertEqual(out_img.size, (1920, 1080))

    def test_generate_image_sync_1024x1024_skips_upscaler(self):
        fake_model = MagicMock()
        fake_model.generate_image.side_effect = lambda **kw: SimpleNamespace(
            image=Image.new("RGB", (kw["width"], kw["height"]), color=(10, 20, 30))
        )
        mock_upscale = MagicMock()

        with (
            patch.dict(sys.modules, {"mlx": types.ModuleType("mlx"), "mlx.core": MODS.mlx_core}),
            patch.object(
                MODS.image_generation,
                "_load_image_model",
                return_value=(
                    fake_model,
                    "qwen-image-2.1-turbo",
                    {"num_inference_steps": 8, "guidance": 1.0},
                ),
            ),
            patch.object(MODS.image_generation.upscaler, "upscale_image", mock_upscale),
        ):
            png_bytes = MODS.image_generation._generate_image_sync(
                "cabin",
                seed=7,
                width=1024,
                height=1024,
            )

        mock_upscale.assert_not_called()
        out_img = Image.open(io.BytesIO(png_bytes))
        self.assertEqual(out_img.size, (1024, 1024))

    async def test_openai_endpoint_accepts_1920x1080_and_rejects_out_of_bounds(self):
        fake_png = io.BytesIO()
        Image.new("RGB", (1920, 1080), color=(0, 0, 0)).save(fake_png, format="PNG")
        mock_gen = AsyncMock(return_value=fake_png.getvalue())

        client = MODS.app.test_client()
        with patch.object(MODS.openai.image_generation, "generate_image", mock_gen):
            resp = await client.post(
                "/v1/images/generations",
                json={"prompt": "church slide", "size": "1920x1080"},
            )
            self.assertEqual(resp.status_code, 200)
            payload = await resp.get_json()
            decoded = base64.b64decode(payload["data"][0]["b64_json"])
            self.assertEqual(Image.open(io.BytesIO(decoded)).size, (1920, 1080))
            mock_gen.assert_awaited_once_with("church slide", seed=None, width=1920, height=1080)

            bad = await client.post(
                "/v1/images/generations",
                json={"prompt": "too big", "size": "4096x2160"},
            )
            self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
