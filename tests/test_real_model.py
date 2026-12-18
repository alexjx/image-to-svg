from __future__ import annotations

import io
import json
import time

import httpx
import pytest
from click.testing import CliRunner
from PIL import Image, ImageDraw

from image_to_svg import cli as cli_module
from image_to_svg import raster
from image_to_svg.ollama import DEFAULT_MODEL, OllamaClient, OllamaError, normalize_host
from image_to_svg.svgdoc import extract
from image_to_svg.validation import validate_svg

pytestmark = pytest.mark.integration

HOST = normalize_host(None)


def _unload_check_loaded_models() -> list[str]:
    response = httpx.get(f"{HOST}/api/ps", timeout=5)
    response.raise_for_status()
    models = response.json().get("models", [])
    return [str(m.get("name") or m.get("model")) for m in models]


@pytest.fixture(scope="module", autouse=True)
def require_live_model():
    if not raster.raster_available():
        pytest.skip("SVG rasterization (cairosvg) is not available")
    client = OllamaClient(HOST, timeout=2)
    try:
        client.resolve_model(DEFAULT_MODEL)
    except OllamaError as exc:
        pytest.skip(f"live Ollama model unavailable: {exc}")


def test_real_generation_output_is_valid_cropped_similar_and_unloaded(tmp_path):
    image = tmp_path / "scene.png"
    picture = Image.new("RGB", (640, 480), (245, 245, 245))
    draw = ImageDraw.Draw(picture)
    draw.rectangle([40, 60, 280, 420], fill=(20, 40, 160))
    draw.ellipse([340, 80, 580, 320], fill=(210, 30, 30))
    draw.polygon([(320, 440), (420, 330), (520, 440)], fill=(240, 190, 20))
    picture.save(image)
    output = tmp_path / "out.svg"

    runner = CliRunner()
    result = runner.invoke(
        cli_module.cli,
        [
            str(image),
            "-o",
            str(output),
            "--backend",
            "ollama",
            "--host",
            HOST,
            "--force",
            "--no-preview",
            "--verify",
            "--json",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    item = payload["results"][0]
    assert item["status"] == "ok", item["error"]
    assert item["error"] is None
    assert item["notes"] == []
    assert item["svg"]["valid"] is True

    width = float(item["svg"]["width"])
    height = float(item["svg"]["height"])
    assert width / height == pytest.approx(4 / 3, rel=0.02)
    assert item["svg"]["viewbox"].startswith("0 ")
    assert item["tokens"]["generated"] > 0
    assert item["similarity"] is not None
    assert item["similarity"] >= 0.7

    document = extract(output.read_text(encoding="utf-8"))
    assert document.valid is True
    assert validate_svg(document) == []
    with Image.open(io.BytesIO(raster.render_png(document.text))) as rendered:
        assert rendered.width / rendered.height == pytest.approx(4 / 3, rel=0.02)

    deadline = time.monotonic() + 3.0
    loaded: list[str] = []
    while time.monotonic() < deadline:
        loaded = _unload_check_loaded_models()
        if DEFAULT_MODEL not in loaded:
            break
        time.sleep(0.15)
    assert DEFAULT_MODEL not in loaded
