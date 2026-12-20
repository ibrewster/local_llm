import asyncio
from dataclasses import dataclass
import gc
import importlib
import io
import json
import logging
import math
import random
import threading
import time

from dataclasses import field
from typing import Any, cast

from PIL import Image

from . import config, upscaler, utils, worker

_generation_lock = threading.Lock()
logger = logging.getLogger(__name__)

MIN_DIMENSION = 256
MAX_DIMENSION = 2048
NATIVE_MAX_PIXELS = 1_100_000  # ~1.05 MP (covers 1024x1024, 1280x720, 1344x768)
TARGET_GEN_PIXELS = 1_000_000  # ~1 MP native generation sweet spot
UPSCALE_FACTOR = upscaler.UPSCALE_FACTOR

_QWEN21_ALIASES = {"qwen-image-2.1-turbo", "qwen-2.1-turbo", "qwen-image-21-turbo", "qwen"}
_FLUX_SCHNELL_ALIASES = {"flux-schnell", "flux1-schnell", "schnell"}

# Thresholds above which an incoming prompt is assumed to already be detailed
# (e.g., crafted by Open WebUI's LLM) and passed through without double-rewriting.
_DETAILED_PROMPT_MIN_CHARS = 180
_DETAILED_PROMPT_MIN_WORDS = 25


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


def _should_rewrite_prompt(prompt: str) -> bool:
    """Return True only for short, unquoted prompts that benefit from expansion.

    Detailed prompts (such as those already authored by Open WebUI's LLM) or
    prompts containing quoted literal text for slides/typography are passed
    through verbatim to avoid double-rewriting or losing exact text.
    """
    stripped = prompt.strip()
    if any(q in stripped for q in ('"', "“", "”")):
        return False
    if len(stripped) >= _DETAILED_PROMPT_MIN_CHARS:
        return False
    if len(stripped.split()) >= _DETAILED_PROMPT_MIN_WORDS:
        return False
    return True


@dataclass(frozen=True)
class ImageModelSpec:
    module: str
    cls_name: str
    gen_kwargs: dict[str, Any] = field(default_factory=dict)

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
    path=config.IMAGE_MODEL
    name=path.rsplit('/', 1)[-1]
    if name==path:
        path=None

    spec = next(
        (
            IMAGE_MODEL_REGISTRY[k]
            for k in sorted(IMAGE_MODEL_REGISTRY, key=len, reverse=True)
            if name.startswith(k)
        ),
        None,
    )
    if spec is None:
        raise ValueError(f"Unsupported image model '{name}'. Registered: {list(IMAGE_MODEL_REGISTRY)}")

    from mflux.models.common.config import ModelConfig

    quantize = None if path else config.IMAGE_QUANTIZE
    logger.info("Loading image model '%s' (path=%s, quantize=%s)", name, path, quantize)

    model_cls = getattr(importlib.import_module(spec.module), spec.cls_name)
    model = model_cls(
        quantize=quantize,
        model_path=path,
        model_config=ModelConfig.from_name(name),
    )

    if hasattr(model, "parameters"):
        import mlx.core as mx

        mx.eval(model.parameters())

    return model, name, dict(spec.gen_kwargs)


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
    import mlx.core as mx

    if seed is None:
        seed = random.randrange(0, 2**32)

    plan = plan_generation_size(width, height)

    with _generation_lock:
        previous_cache_limit = mx.set_cache_limit(512 * 1024 * 1024)
        model: Any = None
        try:
            t0 = time.monotonic()
            model, model_label, gen_kwargs = _load_image_model()
            t_load = time.monotonic()
            logger.info(
                "Generating %dx%d image via %s (%dx%d, upscale=%s, loaded in %.2fs)",
                plan.target_width,
                plan.target_height,
                model_label,
                plan.gen_width,
                plan.gen_height,
                plan.use_upscaler,
                t_load - t0,
            )
            image = model.generate_image(
                prompt=prompt,
                seed=seed,
                width=plan.gen_width,
                height=plan.gen_height,
                **gen_kwargs,
            )
            pil_image = getattr(image, "image", image)
            del image
            # Release the multi-GB image model immediately — before upscaling —
            # so peak memory stays lower and steady-state RAM returns to baseline.
            model = None
            gc.collect()
            mx.clear_cache()
            t_gen = time.monotonic()

            if plan.use_upscaler:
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

            if (pil_image.width, pil_image.height) != (plan.target_width, plan.target_height):
                pil_image = pil_image.resize(
                    (plan.target_width, plan.target_height),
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
        model_info = utils.loaded_models.get(config.MAIN_MODEL)
        if model_info is None:
            raise ImageModelUnavailableError(
                f"model '{config.MAIN_MODEL}' not found"
            )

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
        final_prompt = formatted_prompt.strip()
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
