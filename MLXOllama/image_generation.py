import asyncio
from dataclasses import dataclass
import gc
import importlib
import io
import json
import logging
import math
import random
import time
from typing import Any

import mlx.core as mx
from PIL import Image

from . import config, upscaler, utils, worker

logger = logging.getLogger(__name__)

NATIVE_MAX_PIXELS = 1_100_000  # ~1.05 MP (covers 1024x1024, 1280x720, 1344x768)
TARGET_GEN_PIXELS = 1_000_000  # ~1 MP native generation sweet spot
UPSCALE_FACTOR = upscaler.UPSCALE_FACTOR

# Thresholds above which an incoming prompt is assumed to already be detailed
# (e.g., crafted by Open WebUI's LLM) and passed through without double-rewriting.
_DETAILED_PROMPT_MIN_CHARS = 180
_DETAILED_PROMPT_MIN_WORDS = 25


def _ceil16(value: float) -> int:
    return ((math.ceil(value) + 15) // 16) * 16


def plan_generation_size(target_width: int, target_height: int) -> tuple[int, int, bool]:
    """Choose a multiple-of-16 generation size and whether to run 2x AI upscaling."""
    target_pixels = target_width * target_height
    if target_pixels <= NATIVE_MAX_PIXELS:
        return _ceil16(target_width), _ceil16(target_height), False

    scale = max(1 / UPSCALE_FACTOR, math.sqrt(TARGET_GEN_PIXELS / target_pixels))
    return _ceil16(target_width * scale), _ceil16(target_height * scale), True


def _should_rewrite_prompt(prompt: str) -> bool:
    """Return True only for short, unquoted prompts that benefit from expansion.

    Detailed prompts (such as those already authored by Open WebUI's LLM) or
    prompts containing quoted literal text for slides/typography are passed
    through verbatim to avoid double-rewriting or losing exact text.
    """
    if any(q in prompt for q in ('"', "“", "”")):
        return False
    if len(prompt) >= _DETAILED_PROMPT_MIN_CHARS:
        return False
    if len(prompt.split()) >= _DETAILED_PROMPT_MIN_WORDS:
        return False
    return True


@dataclass(frozen=True)
class ImageModelSpec:
    module: str
    cls_name: str
    gen_kwargs: dict[str, Any]


# Map model names (or prefixes) to their mflux class and default inference params
IMAGE_MODEL_REGISTRY: dict[str, ImageModelSpec] = {
    "qwen-image-2.1-turbo": ImageModelSpec(
        "mflux.models.qwen21.variants.txt2img.qwen_image_21",
        "QwenImage21",
        {"num_inference_steps": 8, "guidance": 1.0},
    ),
    "qwen-image-2": ImageModelSpec(
        "mflux.models.qwen21.variants.txt2img.qwen_image_21",
        "QwenImage21",
        {"num_inference_steps": 25, "guidance": 1.0},
    ),
    "schnell": ImageModelSpec(
        "mflux.models.flux.variants.txt2img.flux",
        "Flux1",
        {"num_inference_steps": 4},
    ),
    "z-image-turbo": ImageModelSpec(
        "mflux.models.z_image",
        "ZImageTurbo",
        {"num_inference_steps": 9},
    ),
}


def _load_image_model() -> tuple[Any, str, dict[str, Any]]:
    """Load the configured mflux image model on demand (not cached across requests)."""
    path = config.IMAGE_MODEL
    name = path.rsplit("/", 1)[-1]
    if name == path:
        path = None

    spec = next(
        IMAGE_MODEL_REGISTRY[k]
        for k in sorted(IMAGE_MODEL_REGISTRY, key=len, reverse=True)
        if name.startswith(k)
    )

    from mflux.models.common.config import ModelConfig

    quantize = None if path else config.IMAGE_QUANTIZE
    logger.info("Loading image model '%s' (path=%s, quantize=%s)", name, path, quantize)

    model_cls = getattr(importlib.import_module(spec.module), spec.cls_name)
    model = model_cls(
        quantize=quantize,
        model_path=path,
        model_config=ModelConfig.from_name(name),
    )
    mx.eval(model.parameters())

    return model, name, spec.gen_kwargs


def _generate_image_sync(
    prompt: str,
    *,
    seed: int | None = None,
    width: int = 1024,
    height: int = 1024,
) -> bytes:
    """Generate an image with the configured mflux model and optional 2x AI upscaling.

    Unloads the image model immediately after generation (before upscaling) and
    releases the upscaler in ``finally`` so steady-state memory stays free for
    the LLM.
    """
    if seed is None:
        seed = random.randrange(0, 2**32)

    gen_width, gen_height, use_upscaler = plan_generation_size(width, height)
    previous_cache_limit = mx.set_cache_limit(512 * 1024 * 1024)
    try:
        t0 = time.monotonic()
        model, model_label, gen_kwargs = _load_image_model()
        t_load = time.monotonic()
        logger.info(
            "Generating %dx%d image via %s (%dx%d, upscale=%s, loaded in %.2fs)",
            width,
            height,
            model_label,
            gen_width,
            gen_height,
            use_upscaler,
            t_load - t0,
        )
        image = model.generate_image(
            prompt=prompt,
            seed=seed,
            width=gen_width,
            height=gen_height,
            **gen_kwargs,
        )
        pil_image = image.image
        del image
        # Release the multi-GB image model immediately — before upscaling —
        # so peak memory stays lower and steady-state RAM returns to baseline.
        model = None
        gc.collect()
        mx.clear_cache()
        t_gen = time.monotonic()

        if use_upscaler:
            pil_image = upscaler.upscale_image(pil_image)
            t_up = time.monotonic()
            logger.info(
                "Image generated in %.2fs (%s) + %.2fs (2x Real-ESRGAN)",
                t_gen - t_load,
                model_label,
                t_up - t_gen,
            )
        else:
            logger.info(
                "Image generated in %.2fs (%s)",
                t_gen - t_load,
                model_label,
            )

        if (pil_image.width, pil_image.height) != (width, height):
            pil_image = pil_image.resize(
                (width, height),
                Image.Resampling.LANCZOS,
            )

        output = io.BytesIO()
        pil_image.save(output, format="PNG")
        return output.getvalue()
    finally:
        model = None
        upscaler.unload_upscaler()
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
    """Optionally expand short prompts with the configured LLM, then generate an image."""
    final_prompt = prompt.strip()

    if _should_rewrite_prompt(final_prompt):
        model_info = utils.loaded_models[config.MAIN_MODEL]
        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the user's image request as one clear, detailed image-generation prompt. "
                    "Preserve the requested subject, theme, intent, layout, and every requested detail. "
                    "If the user asks for text, titles, or wording in the image, preserve the exact "
                    "wording verbatim inside double quotation marks and describe its typography and "
                    "placement. Describe composition, visual style, lighting, colors, and atmosphere "
                    "concretely without adding unrelated elements. Return only the finished prompt, "
                    "with no preamble or labels."
                ),
            },
            {"role": "user", "content": final_prompt},
        ]

        async for chunk_json in worker.generate_stream(
            False,
            model_info,
            messages,
            {"temp": 0.4, "max_tokens": 300},
        ):
            final_prompt = json.loads(chunk_json)["message"]["content"].strip()
        logger.info("Expanded image prompt: %s", final_prompt)
    else:
        logger.info("Using image prompt verbatim: %s", final_prompt)

    future = utils.inference_worker.submit(
        _generate_image_sync,
        final_prompt,
        seed=seed,
        width=width,
        height=height,
    )
    return await asyncio.wrap_future(future)
