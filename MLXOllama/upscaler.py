"""Pure-MLX Real-ESRGAN 2x (RRDBNet) image upscaler.

Loads official ``RealESRGAN_x2plus.pth`` weights into MLX so upscaling shares
the existing Metal runtime without spinning up a second PyTorch MPS allocator
or requiring legacy ``basicsr``/``realesrgan`` packages.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Mapping

import numpy as np
from PIL import Image

from . import config

logger = logging.getLogger(__name__)

UPSCALE_FACTOR = 2
DEFAULT_TILE_SIZE = 512
DEFAULT_TILE_PAD = 16

_upscaler_model: Any = None


def compute_tile_boxes(
    width: int,
    height: int,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_pad: int = DEFAULT_TILE_PAD,
    scale: int = UPSCALE_FACTOR,
) -> list[dict[str, int]]:
    """Compute padded input tiles and output placement slices for tiled upscaling."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if tile_size <= 0 or tile_pad < 0:
        raise ValueError("tile_size must be positive and tile_pad non-negative")

    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)
    boxes: list[dict[str, int]] = []

    for ty in range(tiles_y):
        y0 = ty * tile_size
        y1 = min(y0 + tile_size, height)
        py0 = max(y0 - tile_pad, 0)
        py1 = min(y1 + tile_pad, height)

        for tx in range(tiles_x):
            x0 = tx * tile_size
            x1 = min(x0 + tile_size, width)
            px0 = max(x0 - tile_pad, 0)
            px1 = min(x1 + tile_pad, width)

            boxes.append({
                "in_x0": px0,
                "in_y0": py0,
                "in_x1": px1,
                "in_y1": py1,
                "out_x0": x0 * scale,
                "out_y0": y0 * scale,
                "out_x1": x1 * scale,
                "out_y1": y1 * scale,
                "crop_x0": (x0 - px0) * scale,
                "crop_y0": (y0 - py0) * scale,
                "crop_x1": (x1 - px0) * scale,
                "crop_y1": (y1 - py0) * scale,
            })

    return boxes


def pixel_unshuffle_nhwc_np(arr: np.ndarray, scale: int = 2) -> np.ndarray:
    """Reference NumPy NHWC pixel_unshuffle matching PyTorch's channel order."""
    b, h, w, c = arr.shape
    if h % scale != 0 or w % scale != 0:
        raise ValueError(f"Height ({h}) and width ({w}) must be divisible by {scale}")
    reshaped = arr.reshape(b, h // scale, scale, w // scale, scale, c)
    # PyTorch NCHW pixel_unshuffle packs (c, sub_row, sub_col) in that order.
    transposed = reshaped.transpose(0, 1, 3, 5, 2, 4)
    return transposed.reshape(b, h // scale, w // scale, c * scale * scale)


def convert_pytorch_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Convert a BasicSR/Real-ESRGAN checkpoint into MLX-ready OHWI float32 arrays."""
    if "params_ema" in checkpoint and isinstance(checkpoint["params_ema"], Mapping):
        raw_state = checkpoint["params_ema"]
    elif "params" in checkpoint and isinstance(checkpoint["params"], Mapping):
        raw_state = checkpoint["params"]
    else:
        raw_state = checkpoint

    converted: dict[str, np.ndarray] = {}
    for key, value in raw_state.items():
        if hasattr(value, "detach"):
            arr = value.detach().cpu().numpy()
        else:
            arr = np.asarray(value)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 4:
            # PyTorch Conv2d weight: (out_ch, in_ch, kH, kW) -> MLX: (out_ch, kH, kW, in_ch)
            arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
        converted[key] = arr
    return converted


def _build_rrdbnet_class():
    import mlx.core as mx
    import mlx.nn as nn

    def _pixel_unshuffle(x: mx.array, scale: int = 2) -> mx.array:
        b, h, w, c = x.shape
        x = x.reshape(b, h // scale, scale, w // scale, scale, c)
        x = x.transpose(0, 1, 3, 5, 2, 4)
        return x.reshape(b, h // scale, w // scale, c * scale * scale)

    def _upsample_nearest_2x(x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        x = mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c))
        return x.reshape(b, h * 2, w * 2, c)

    class ResidualDenseBlock(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, stride=1, padding=1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, stride=1, padding=1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, stride=1, padding=1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, stride=1, padding=1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, stride=1, padding=1)

        def __call__(self, x: mx.array) -> mx.array:
            x1 = nn.leaky_relu(self.conv1(x), negative_slope=0.2)
            x2 = nn.leaky_relu(self.conv2(mx.concatenate([x, x1], axis=-1)), negative_slope=0.2)
            x3 = nn.leaky_relu(self.conv3(mx.concatenate([x, x1, x2], axis=-1)), negative_slope=0.2)
            x4 = nn.leaky_relu(self.conv4(mx.concatenate([x, x1, x2, x3], axis=-1)), negative_slope=0.2)
            x5 = self.conv5(mx.concatenate([x, x1, x2, x3, x4], axis=-1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

        def __call__(self, x: mx.array) -> mx.array:
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(
            self,
            num_in_ch: int = 3,
            num_out_ch: int = 3,
            scale: int = UPSCALE_FACTOR,
            num_feat: int = 64,
            num_block: int = 23,
            num_grow_ch: int = 32,
        ):
            super().__init__()
            self.scale = scale
            in_ch = num_in_ch * 4 if scale == 2 else (num_in_ch * 16 if scale == 1 else num_in_ch)
            self.conv_first = nn.Conv2d(in_ch, num_feat, 3, stride=1, padding=1)
            self.body = [RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)]
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, stride=1, padding=1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, stride=1, padding=1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, stride=1, padding=1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, stride=1, padding=1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, stride=1, padding=1)

        def __call__(self, x: mx.array) -> mx.array:
            if self.scale == 2:
                feat = _pixel_unshuffle(x, scale=2)
            elif self.scale == 1:
                feat = _pixel_unshuffle(x, scale=4)
            else:
                feat = x

            feat = self.conv_first(feat)
            body_feat = feat
            for block in self.body:
                body_feat = block(body_feat)
            body_feat = self.conv_body(body_feat)
            feat = feat + body_feat

            feat = nn.leaky_relu(self.conv_up1(_upsample_nearest_2x(feat)), negative_slope=0.2)
            feat = nn.leaky_relu(self.conv_up2(_upsample_nearest_2x(feat)), negative_slope=0.2)
            out = self.conv_last(nn.leaky_relu(self.conv_hr(feat), negative_slope=0.2))
            return out

    return RRDBNet


def _get_upscaler():
    global _upscaler_model
    if _upscaler_model is None:
        import mlx.core as mx
        import torch
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(
            repo_id=config.UPSCALER_REPO_ID,
            filename=config.UPSCALER_FILENAME,
        )
        logger.info("Loading Real-ESRGAN 2x upscaler from %s", weights_path)
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        np_weights = convert_pytorch_state_dict(checkpoint)
        del checkpoint

        RRDBNet = _build_rrdbnet_class()
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=UPSCALE_FACTOR,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
        )
        model.load_weights(
            [(k, mx.array(v, dtype=mx.float16)) for k, v in np_weights.items()],
            strict=True,
        )
        mx.eval(model.parameters())
        _upscaler_model = model
    return _upscaler_model


def unload_upscaler() -> None:
    """Release the cached upscaler weights so they don't occupy steady-state RAM."""
    global _upscaler_model
    _upscaler_model = None


def upscale_image(
    image: Image.Image,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_pad: int = DEFAULT_TILE_PAD,
) -> Image.Image:
    """Upscale a PIL image by 2x using tiled MLX Real-ESRGAN."""
    import mlx.core as mx

    rgb = image.convert("RGB")
    img_np = np.asarray(rgb, dtype=np.float32) / 255.0
    height, width, _ = img_np.shape
    scale = UPSCALE_FACTOR

    model = _get_upscaler()
    output = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
    boxes = compute_tile_boxes(
        width,
        height,
        tile_size=tile_size,
        tile_pad=tile_pad,
        scale=scale,
    )

    for box in boxes:
        tile = img_np[box["in_y0"]:box["in_y1"], box["in_x0"]:box["in_x1"], :]
        tile_h, tile_w, _ = tile.shape

        # pixel_unshuffle(2) requires even spatial dimensions.
        pad_h = tile_h % 2
        pad_w = tile_w % 2
        if pad_h or pad_w:
            tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

        x = mx.array(tile[None, ...], dtype=mx.float16)
        y = mx.clip(model(x), 0.0, 1.0).astype(mx.float32)
        mx.eval(y)

        tile_out = np.asarray(y[0])
        if pad_h or pad_w:
            tile_out = tile_out[: tile_h * scale, : tile_w * scale, :]

        cropped = tile_out[
            box["crop_y0"]:box["crop_y1"],
            box["crop_x0"]:box["crop_x1"],
            :,
        ]
        output[
            box["out_y0"]:box["out_y1"],
            box["out_x0"]:box["out_x1"],
            :,
        ] = np.rint(cropped * 255.0).astype(np.uint8)

        del x, y
        mx.clear_cache()

    return Image.fromarray(output, mode="RGB")
