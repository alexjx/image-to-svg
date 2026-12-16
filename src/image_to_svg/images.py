"""Prepare an input image the way Unlimited-SVG expects it.

The upstream model runs with ``base_size=image_size=2048`` and ``crop_mode=False``:
the image is EXIF-transposed, transparent pixels are composited onto white, the long
edge is fitted to 2048 pixels, and the result is centered on a 2048x2048 gray canvas.
This module produces that canonical square PNG plus the fractional content box used
later to crop the generated SVG back to the input's aspect ratio.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

CANVAS_SIZE = 2048
PAD_COLOR = (127, 127, 127)

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class LoadedImage:
    data: bytes
    width: int
    height: int
    size_bytes: int
    content_box: Box
    reference_png: bytes


class ImageLoadError(RuntimeError):
    pass


def _flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        white = Image.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba.getchannel("A"))
        return white
    return image.convert("RGB")


def prepare_image(image: Image.Image) -> tuple[Image.Image, Box, bytes]:
    """Return the canonical gray-padded square canvas, content box, and reference PNG."""
    prepared = _flatten_alpha(ImageOps.exif_transpose(image))
    width, height = prepared.size
    scaled = ImageOps.contain(prepared, (CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.BICUBIC)
    offset_x = (CANVAS_SIZE - scaled.width) // 2
    offset_y = (CANVAS_SIZE - scaled.height) // 2
    canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), PAD_COLOR)
    canvas.paste(scaled, (offset_x, offset_y))
    box: Box = (
        offset_x / CANVAS_SIZE,
        offset_y / CANVAS_SIZE,
        (offset_x + scaled.width) / CANVAS_SIZE,
        (offset_y + scaled.height) / CANVAS_SIZE,
    )
    if width == 0 or height == 0:  # pragma: no cover - Pillow rejects zero-sized images
        raise ImageLoadError("image has zero size")
    reference = scaled.copy()
    reference.thumbnail((256, 256), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    reference.save(buffer, format="PNG")
    return canvas, box, buffer.getvalue()


def load_image(path: Path) -> LoadedImage:
    """Load an image and prepare the 2048x2048 square PNG sent to the model."""
    try:
        size_bytes = path.stat().st_size
        with Image.open(path) as img:
            img.load()
            width, height = ImageOps.exif_transpose(img).size
            canvas, content_box, reference_png = prepare_image(img)
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
        return LoadedImage(
            data=buffer.getvalue(),
            width=width,
            height=height,
            size_bytes=size_bytes,
            content_box=content_box,
            reference_png=reference_png,
        )
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"Cannot read image {path}: {exc}") from exc
