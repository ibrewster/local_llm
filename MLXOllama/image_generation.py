import asyncio
from dataclasses import dataclass
import gc
import io
import json
import logging
import math
import random
import threading
import time
from typing import Any, cast

from PIL import Image

from . import config, upscaler, utils, worker

_flux = None
_generation_lock = threading.Lock()
logger = logging.getLogger(__name__)

MIN_DIMENSION = 256
MAX_DIMENSION = 2048
NATIVE_MAX_PIXELS = 1_100_000  # ~1.05 MP (covers 1024x1024, 1280x720, 1344x768)
TARGET_GEN_PIXELS = 1_000_000  # FLUX.1 Schnell's ~1 MP sweet spot
UPSCALE_FACTOR = upscaler.UPSCALE_FACTOR


@dataclass(frozen=True)
class GenerationPlan:
    gen_width: int
    gen_height: int
    use_upscaler: bool
    target_width: int
    target_height: int


def _ceil16(value: int) -> int:
    return ((value + 15) // 16) * 16


def _round16(value: float) -> int:
    return max(MIN_DIMENSION, min(MAX_DIMENSION, int(round(value / 16.0)) * 16))


def plan_generation_size(target_width: int, target_height: int) -> GenerationPlan:
    """Choose a FLUX generation size (multiple of 16) and whether to run 2x AI upscaling.

    - Sizes within FLUX's ~1 MP sweet spot and divisible by 16 generate natively.
    - Non-multiple-of-16 sizes within ~1 MP generate slightly larger at a matched
      aspect ratio and Lanczos-downscale to the exact requested dimensions.
    - Sizes above ~1 MP generate near ~1 MP at a matched aspect ratio (such that
      2x upscaling meets or exceeds the target), run 2x Real-ESRGAN, then
      Lanczos-downscale to the exact requested dimensions.
    """
    if (
        target_width < MIN_DIMENSION
        or target_width > MAX_DIMENSION
        or target_height < MIN_DIMENSION
        or target_height > MAX_DIMENSION
    ):
        raise ValueError(
            f"Image dimensions must be between {MIN_DIMENSION} and {MAX_DIMENSION}"
        )

    target_pixels = target_width * target_height
    if (
        target_pixels <= NATIVE_MAX_PIXELS
        and target_width % 16 == 0
        and target_height % 16 == 0
    ):
        return GenerationPlan(
            gen_width=target_width,
            gen_height=target_height,
            use_upscaler=False,
            target_width=target_width,
            target_height=target_height,
        )

    aspect = target_width / target_height

    if target_pixels <= NATIVE_MAX_PIXELS:
        min_gw = min(MAX_DIMENSION, _ceil16(target_width))
        min_gh = min(MAX_DIMENSION, _ceil16(target_height))
        best = (min_gw, min_gh)
        best_score = (float("inf"), float("inf"))
        max_gw = min(MAX_DIMENSION, min_gw + 64)
        for gw in range(min_gw, max_gw + 1, 16):
            gh = max(min_gh, _round16(gw / aspect))
            if gh > MAX_DIMENSION or gw * gh > NATIVE_MAX_PIXELS + 150_000:
                continue
            aspect_err = abs((gw / gh) - aspect) / aspect
            score = (round(aspect_err, 4), gw * gh - target_pixels)
            if score < best_score:
                best_score = score
                best = (gw, gh)
        return GenerationPlan(
            gen_width=best[0],
            gen_height=best[1],
            use_upscaler=False,
            target_width=target_width,
            target_height=target_height,
        )

    min_gw = max(MIN_DIMENSION, _ceil16(math.ceil(target_width / UPSCALE_FACTOR)))
    min_gh = max(MIN_DIMENSION, _ceil16(math.ceil(target_height / UPSCALE_FACTOR)))
    ideal_w = math.sqrt(TARGET_GEN_PIXELS * aspect)
    max_gw = min(
        MAX_DIMENSION,
        max(min_gw, _ceil16(int(math.ceil(ideal_w * 1.15)))),
    )
    max_area = max(NATIVE_MAX_PIXELS, min_gw * min_gh)

    best = (min_gw, min_gh)
    best_score = float("inf")
    for gw in range(min_gw, max_gw + 1, 16):
        raw_gh = gw / aspect
        gh_candidates = {
            max(min_gh, min(MAX_DIMENSION, _round16(raw_gh))),
            max(min_gh, min(MAX_DIMENSION, _ceil16(int(math.ceil(raw_gh))))),
            max(min_gh, min(MAX_DIMENSION, (int(raw_gh) // 16) * 16)),
        }
        for gh in gh_candidates:
            if gh < min_gh or gh > MAX_DIMENSION:
                continue
            if gw * UPSCALE_FACTOR < target_width or gh * UPSCALE_FACTOR < target_height:
                continue
            if gw * gh > max_area:
                continue
            aspect_err = abs((gw / gh) - aspect) / aspect
            area_err = abs(gw * gh - TARGET_GEN_PIXELS) / TARGET_GEN_PIXELS
            score = aspect_err * 20.0 + area_err
            if score < best_score:
                best_score = score
                best = (gw, gh)

    return GenerationPlan(
        gen_width=best[0],
        gen_height=best[1],
        use_upscaler=True,
        target_width=target_width,
        target_height=target_height,
    )


class ImageModelUnavailableError(Exception):
    """Raised when the configured prompt-formatting model is unavailable."""


def _get_flux():
    global _flux
    if _flux is None:
        from mflux.models.common.config import ModelConfig
        from mflux.models.flux.variants.txt2img.flux import Flux1

        _flux = Flux1(quantize=6, model_config=ModelConfig.schnell())
    return _flux


def _generate_flux_image(
    prompt: str,
    *,
    seed: int | None = None,
    width: int = 1024,
    height: int = 1024,
) -> bytes:
    """Generate an image using FLUX.1 Schnell, with optional 2x AI upscaling."""
    import mlx.core as mx

    if seed is None:
        seed = random.randrange(0, 2**32)

    plan = plan_generation_size(width, height)

    with _generation_lock:
        previous_cache_limit = mx.set_cache_limit(512 * 1024 * 1024)
        try:
            t0 = time.monotonic()
            logger.info(
                "Generating %dx%d image (FLUX %dx%d, upscale=%s)",
                plan.target_width,
                plan.target_height,
                plan.gen_width,
                plan.gen_height,
                plan.use_upscaler,
            )
            image = _get_flux().generate_image(
                prompt=prompt,
                seed=seed,
                num_inference_steps=4,
                width=plan.gen_width,
                height=plan.gen_height,
            )
            pil_image = getattr(image, "image", image)
            del image
            t_flux = time.monotonic()

            if plan.use_upscaler:
                gc.collect()
                mx.clear_cache()
                pil_image = upscaler.upscale_image(pil_image)
                t_up = time.monotonic()
                logger.info(
                    "Image generated in %.2fs (FLUX) + %.2fs (2x Real-ESRGAN)",
                    t_flux - t0,
                    t_up - t_flux,
                )

            if (pil_image.width, pil_image.height) != (plan.target_width, plan.target_height):
                pil_image = pil_image.resize(
                    (plan.target_width, plan.target_height),
                    Image.Resampling.LANCZOS,
                )

            output = io.BytesIO()
            pil_image.save(output, format="PNG")
            return output.getvalue()
        finally:
            gc.collect()
            mx.clear_cache()
            mx.set_cache_limit(previous_cache_limit)


async def generate_image(
    prompt: str,
    *,
    seed: int | None = None,
    width: int = 1024,
    height: int = 1024,
) -> bytes:
    """Format a user prompt with the configured LLM and generate a FLUX image."""
    model_info = utils.loaded_models.get(config.MAIN_MODEL)
    if model_info is None:
        raise ImageModelUnavailableError(
            f"model '{config.MAIN_MODEL}' not found"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's image request as one optimized FLUX.1 image-generation prompt. "
                "Preserve the requested subject, intent, and important details. Describe a clear "
                "composition, visual style, lighting, colors, and relevant materials or atmosphere. "
                "Be concrete and visually specific without adding unrelated elements. Return only "
                "the finished prompt, with no explanation, labels, or quotation marks."
            ),
        },
        {"role": "user", "content": prompt.strip()},
    ]

    final_chunk: dict[str, Any] | None = None
    async for chunk_json in worker.generate_stream(
        False,
        cast(dict[str, Any], model_info),
        messages,
        {"temp": 0.4, "max_tokens": 300},
    ):
        final_chunk = cast(dict[str, Any], json.loads(chunk_json))
    if final_chunk is None:
        raise RuntimeError("model returned no response")

    formatted_prompt = (final_chunk.get("message") or {}).get("content")
    if not isinstance(formatted_prompt, str) or not formatted_prompt.strip():
        raise RuntimeError("model returned an empty image prompt")

    return await asyncio.to_thread(
        _generate_flux_image,
        formatted_prompt.strip(),
        seed=seed,
        width=width,
        height=height,
    )
