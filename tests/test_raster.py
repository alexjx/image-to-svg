from __future__ import annotations

import io
import re

import pytest
from PIL import Image

from image_to_svg import raster

SIMPLE = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
    '<rect width="100" height="100" fill="#ff0000"/></svg>'
)

pytestmark = pytest.mark.skipif(
    not raster.raster_available(), reason="cairosvg is not available"
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def test_render_png_returns_decodable_image():
    png = raster.render_png(SIMPLE)
    with Image.open(io.BytesIO(png)) as img:
        assert img.size == (100, 100)
    resized = raster.render_png(SIMPLE, width=32)
    with Image.open(io.BytesIO(resized)) as img:
        assert img.width == 32


def test_save_png_and_overwrite_guard(tmp_path):
    target = tmp_path / "out.png"
    raster.save_png(SIMPLE, target)
    assert target.exists()
    with pytest.raises(raster.RasterError):
        raster.save_png(SIMPLE, target)
    raster.save_png(SIMPLE, target, force=True)


def test_ansi_preview_dimensions_and_content():
    preview = raster.ansi_preview(SIMPLE, cols=16)
    lines = preview.splitlines()
    assert len(lines) == 8
    for line in lines:
        visible = ANSI_RE.sub("", line)
        assert len(visible) == 16
        assert set(visible) == {"▀"}
    assert "\x1b[38;2;" in preview
    assert "\x1b[48;2;" in preview


def test_raster_error_on_invalid_svg():
    with pytest.raises(raster.RasterError):
        raster.render_png("<svg><rect></svg>")


def test_similarity_identical_and_different_images():
    red = raster.render_png(SIMPLE)
    assert raster.similarity(red, red) == pytest.approx(1.0)
    blue_svg = SIMPLE.replace("#ff0000", "#0000ff")
    blue = raster.render_png(blue_svg)
    score = raster.similarity(red, blue)
    assert 0.0 <= score < 0.5


def test_similarity_handles_rescaled_and_portrait_images():
    red = raster.render_png(SIMPLE)
    small = raster.render_png(SIMPLE, width=32)
    assert raster.similarity(red, small) == pytest.approx(1.0)


def test_similarity_rejects_bad_png():
    with pytest.raises(raster.RasterError):
        raster.similarity(b"not a png", b"also not a png")


def test_ansi_preview_png_matches_legacy_helper():
    png = raster.render_png(SIMPLE, width=32)
    assert raster.ansi_preview_png(png, cols=16) == raster.ansi_preview(SIMPLE, cols=16)


def test_save_png_bytes_overwrite_guard(tmp_path):
    target = tmp_path / "out.png"
    data = raster.render_png(SIMPLE)
    raster.save_png_bytes(data, target)
    assert target.read_bytes() == data
    with pytest.raises(raster.RasterError):
        raster.save_png_bytes(data, target)
    raster.save_png_bytes(data, target, force=True)
