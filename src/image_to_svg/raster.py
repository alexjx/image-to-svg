"""Rasterize generated SVG documents for PNG export and inline terminal previews."""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageStat


class RasterError(RuntimeError):
    """SVG rasterization failed or is unavailable."""


def _file_mode() -> int:
    current = os.umask(0)
    os.umask(current)
    return 0o666 & ~current


def _load_cairosvg():
    logging.getLogger("cairosvg").setLevel(logging.ERROR)
    try:
        import cairosvg
    except Exception as exc:  # missing package or system cairo library
        raise RasterError(f"SVG rasterization is unavailable: {exc}") from exc
    return cairosvg


def raster_available() -> bool:
    try:
        _load_cairosvg()
    except RasterError:
        return False
    return True


def render_png(
    svg_text: str,
    *,
    width: int | None = None,
    height: int | None = None,
) -> bytes:
    cairosvg = _load_cairosvg()
    try:
        data = cairosvg.svg2png(
            bytestring=svg_text.encode("utf-8"),
            output_width=width,
            output_height=height,
        )
    except Exception as exc:
        message = str(exc).strip() or exc.__class__.__name__
        raise RasterError(f"failed to rasterize SVG: {message}") from exc
    if not isinstance(data, bytes):
        raise RasterError("failed to rasterize SVG: renderer returned no PNG data")
    return data


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.chmod(temp_name, _file_mode())
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def save_png_bytes(data: bytes, path: Path, *, force: bool = False) -> Path:
    if path.exists() and not force:
        raise RasterError(f"PNG output already exists: {path} (use --force to overwrite)")
    try:
        _atomic_write_bytes(path, data)
    except OSError as exc:
        raise RasterError(f"cannot write {path}: {exc}") from exc
    return path


def save_png(
    svg_text: str,
    path: Path,
    *,
    width: int | None = None,
    force: bool = False,
) -> Path:
    data = render_png(svg_text, width=width)
    return save_png_bytes(data, path, force=force)


def ansi_preview(
    svg_text: str,
    *,
    cols: int = 48,
    max_rows: int = 28,
    background: tuple[int, int, int] = (255, 255, 255),
) -> str:
    """Render the SVG as truecolor half-block characters for terminal display."""
    return ansi_preview_png(
        render_png(svg_text, width=cols * 2),
        cols=cols,
        max_rows=max_rows,
        background=background,
    )


def ansi_preview_png(
    png: bytes,
    *,
    cols: int = 48,
    max_rows: int = 28,
    background: tuple[int, int, int] = (255, 255, 255),
) -> str:
    """Convert already-rasterized PNG bytes to truecolor half-block characters."""
    cols = max(8, cols)
    try:
        with Image.open(io.BytesIO(png)) as opened:
            opened.load()
            image = opened.convert("RGBA")
    except Exception as exc:
        raise RasterError(f"failed to decode rasterized preview: {exc}") from exc

    aspect = image.height / max(1, image.width)
    rows = max(1, round(cols * aspect / 2))
    if rows > max_rows:
        rows = max_rows
        cols = max(8, round(2 * rows / aspect))

    size = (cols, rows * 2)
    resized = image.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", size, (*background, 255))
    composed = Image.alpha_composite(canvas, resized).convert("RGB")
    rgb = composed.tobytes()

    lines: list[str] = []
    for row in range(rows):
        parts: list[str] = []
        top_y = row * 2
        bottom_y = top_y + 1
        for col in range(cols):
            top = (top_y * cols + col) * 3
            bottom = (bottom_y * cols + col) * 3
            parts.append(
                f"\x1b[38;2;{rgb[top]};{rgb[top + 1]};{rgb[top + 2]}m"
                f"\x1b[48;2;{rgb[bottom]};{rgb[bottom + 1]};{rgb[bottom + 2]}m▀"
            )
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines)


def similarity(
    rendered_png: bytes,
    reference_png: bytes,
    *,
    sample_size: int = 256,
) -> float:
    """Return a 0..1 similarity score between two PNG images (1 = identical)."""
    try:
        with Image.open(io.BytesIO(rendered_png)) as rendered:
            rendered.load()
            first = rendered.convert("RGB")
        with Image.open(io.BytesIO(reference_png)) as reference:
            reference.load()
            second = reference.convert("RGB")
    except Exception as exc:
        raise RasterError(f"failed to decode images for similarity: {exc}") from exc

    width, height = first.size
    if width <= 0 or height <= 0:
        raise RasterError("rendered image has zero size")
    if width >= height:
        target = (sample_size, max(1, round(sample_size * height / width)))
    else:
        target = (max(1, round(sample_size * width / height)), sample_size)
    first = first.resize(target, Image.Resampling.LANCZOS)
    second = second.resize(target, Image.Resampling.LANCZOS)
    difference = ImageChops.difference(first, second)
    mean_abs = sum(ImageStat.Stat(difference).mean) / (3 * 255.0)
    return max(0.0, min(1.0, 1.0 - mean_abs))
