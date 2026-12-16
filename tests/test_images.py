from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from image_to_svg.images import CANVAS_SIZE, ImageLoadError, load_image


def _save(path: Path, size=(64, 48), color=(255, 0, 0), fmt="PNG", mode="RGB", **kwargs) -> Path:
    Image.new(mode, size, color).save(path, format=fmt, **kwargs)
    return path


def _canvas(loaded) -> Image.Image:
    return Image.open(io.BytesIO(loaded.data))


def test_square_image_fills_canonical_canvas(tmp_path):
    path = _save(tmp_path / "square.png", size=(64, 64), color=(255, 0, 0))
    loaded = load_image(path)
    assert (loaded.width, loaded.height) == (64, 64)
    assert loaded.content_box == (0.0, 0.0, 1.0, 1.0)
    assert loaded.size_bytes == path.stat().st_size
    assert loaded.data.startswith(b"\x89PNG")
    with _canvas(loaded) as img:
        assert img.size == (CANVAS_SIZE, CANVAS_SIZE)
        assert img.getpixel((0, 0)) == (255, 0, 0)
        assert img.getpixel((CANVAS_SIZE - 1, CANVAS_SIZE - 1)) == (255, 0, 0)


def test_landscape_image_padded_with_gray_bars(tmp_path):
    path = _save(tmp_path / "wide.png", size=(64, 48), color=(255, 0, 0))
    loaded = load_image(path)
    assert (loaded.width, loaded.height) == (64, 48)
    assert loaded.content_box == pytest.approx((0.0, 0.125, 1.0, 0.875))
    with Image.open(io.BytesIO(loaded.reference_png)) as reference:
        assert reference.size == (256, 192)
        assert reference.getpixel((0, 0)) == (255, 0, 0)
    with _canvas(loaded) as img:
        assert img.size == (CANVAS_SIZE, CANVAS_SIZE)
        assert img.getpixel((0, 0)) == (127, 127, 127)
        assert img.getpixel((0, CANVAS_SIZE - 1)) == (127, 127, 127)
        assert img.getpixel((CANVAS_SIZE // 2, 256)) == (255, 0, 0)
        assert img.getpixel((CANVAS_SIZE // 2, 0)) == (127, 127, 127)


def test_portrait_image_has_side_padding(tmp_path):
    path = _save(tmp_path / "tall.png", size=(48, 64), color=(0, 255, 0))
    loaded = load_image(path)
    assert (loaded.width, loaded.height) == (48, 64)
    assert loaded.content_box == pytest.approx((0.125, 0.0, 0.875, 1.0))
    with _canvas(loaded) as img:
        assert img.getpixel((0, CANVAS_SIZE // 2)) == (127, 127, 127)
        assert img.getpixel((CANVAS_SIZE // 2, CANVAS_SIZE // 2)) == (0, 255, 0)


def test_non_png_formats_become_canonical_png(tmp_path):
    for name, fmt in (("photo.jpg", "JPEG"), ("image.bmp", "BMP")):
        path = _save(tmp_path / name, size=(64, 64), color=(10, 20, 30), fmt=fmt)
        loaded = load_image(path)
        assert loaded.data.startswith(b"\x89PNG")
        assert (loaded.width, loaded.height) == (64, 64)
        with _canvas(loaded) as img:
            assert img.size == (CANVAS_SIZE, CANVAS_SIZE)


def test_transparent_pixels_composited_onto_white(tmp_path):
    path = _save(
        tmp_path / "alpha.png", size=(32, 32), color=(0, 0, 0, 0), fmt="PNG", mode="RGBA"
    )
    loaded = load_image(path)
    with _canvas(loaded) as img:
        assert img.getpixel((0, 0)) == (255, 255, 255)
        assert img.getpixel((CANVAS_SIZE // 2, CANVAS_SIZE // 2)) == (255, 255, 255)


def test_exif_orientation_is_applied_before_padding(tmp_path):
    path = tmp_path / "rotated.jpg"
    img = Image.new("RGB", (80, 40), (0, 0, 255))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 degrees on display
    img.save(path, format="JPEG", exif=exif)
    loaded = load_image(path)
    assert (loaded.width, loaded.height) == (40, 80)
    assert loaded.content_box == pytest.approx((0.25, 0.0, 0.75, 1.0))
    with _canvas(loaded) as canvas:
        assert canvas.getpixel((0, CANVAS_SIZE // 2)) == (127, 127, 127)
        center = canvas.getpixel((CANVAS_SIZE // 2, CANVAS_SIZE // 2))
        assert center[2] > 200 and center[0] < 60


def test_unreadable_file_raises(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    with pytest.raises(ImageLoadError) as exc_info:
        load_image(path)
    assert "Cannot read image" in str(exc_info.value)
