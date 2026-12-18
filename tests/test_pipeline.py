from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image
from rich.console import Console

from image_to_svg import pipeline, raster
from image_to_svg.models import GenerationSettings
from image_to_svg.ollama import GenerationOptions, GenerationStats, OllamaError, StreamDone
from image_to_svg.pipeline import GenerationInterrupted, generate_image

SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
    '<rect width="64" height="64" fill="red"/><path d="M0 0h10v10z"/></svg>'
)
STATS = GenerationStats(
    done_reason="stop",
    total_s=2.0,
    load_s=0.5,
    prompt_eval_s=0.4,
    eval_s=0.6,
    prompt_tokens=12,
    eval_tokens=3,
)


class ChunkClient:
    def __init__(self, chunks, *, stats=STATS, failure=None):
        self.chunks = chunks
        self.stats = stats
        self.failure = failure
        self.requests = []

    def stream_generate(self, model, prompt, image, options):
        self.requests.append((model, prompt, image, options))
        yield from self.chunks
        if self.failure is not None:
            raise self.failure
        yield StreamDone(self.stats)


def _settings(**overrides) -> GenerationSettings:
    base = {
        "model": "unlimited-svg:q8_0",
        "host": "http://ollama.test:11434",
        "prompt": "SVG:",
        "options": GenerationOptions(),
    }
    base.update(overrides)
    return GenerationSettings(**base)


def _console() -> Console:
    return Console(file=io.StringIO(), width=120, force_terminal=False, color_system=None)


def _image(tmp_path: Path, name: str = "photo.png", size=(40, 40)) -> Path:
    path = tmp_path / name
    Image.new("RGB", size, "red").save(path)
    return path


def test_generate_image_saves_valid_svg(tmp_path):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    client = ChunkClient([SVG[:20], SVG[20:40], SVG[40:]])
    result = generate_image(
        image,
        output,
        client=client,
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "ok"
    assert result.output == output
    assert output.read_text(encoding="utf-8") == SVG + "\n"
    assert result.doc is not None and result.doc.valid
    assert result.doc.width == "64"
    assert result.doc.paths == 1
    assert result.stats == STATS
    assert result.first_token_s is not None
    assert result.elapsed_s > 0
    assert result.preview is None
    assert result.png is None
    assert client.requests[0][0] == "unlimited-svg:q8_0"
    assert client.requests[0][1] == "SVG:"
    assert client.requests[0][2].startswith(b"\x89PNG")


def test_generate_image_crops_padding_for_nonsquare_input(tmp_path):
    image = _image(tmp_path, size=(32, 16))
    output = tmp_path / "out.svg"
    result = generate_image(
        image,
        output,
        client=ChunkClient([SVG]),
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "ok"
    assert result.doc is not None
    assert result.doc.width == "64"
    assert result.doc.height == "32"
    assert result.doc.viewbox == "0 16 64 32"
    text = output.read_text(encoding="utf-8")
    assert 'viewBox="0 16 64 32"' in text
    assert '<rect width="64" height="64" fill="red"/>' in text


def test_generate_image_reports_invalid_svg_as_warning(tmp_path):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    bad = "<svg><rect></svg>"
    result = generate_image(
        image,
        output,
        client=ChunkClient([bad]),
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "warning"
    assert result.error is not None and "invalid XML" in result.error
    assert output.exists()
    assert result.doc is not None and result.doc.valid is False


def test_generate_image_ollama_error_returns_error_result(tmp_path):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = generate_image(
        image,
        output,
        client=ChunkClient(["<svg"], failure=OllamaError("connection lost")),
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "error"
    assert result.error == "connection lost"
    assert result.output is None
    assert not output.exists()


def test_generate_image_keyboard_interrupt_saves_partial(tmp_path):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    client = ChunkClient(["<svg", "><rect/>"], failure=KeyboardInterrupt())
    with pytest.raises(GenerationInterrupted) as exc_info:
        generate_image(
            image,
            output,
            client=client,
            settings=_settings(),
            console=_console(),
            interactive=False,
        )
    partial = tmp_path / "out.partial.svg"
    assert exc_info.value.partial == partial
    assert partial.read_text(encoding="utf-8") == "<svg><rect/>"
    assert not output.exists()


def test_generate_image_missing_input_returns_error(tmp_path):
    result = generate_image(
        tmp_path / "missing.png",
        tmp_path / "out.svg",
        client=ChunkClient([SVG]),
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "error"
    assert result.error is not None and "Cannot read image" in result.error
    assert result.output is None


def test_generate_image_png_export_failure_is_warning(tmp_path, monkeypatch):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"

    def broken_save(*args, **kwargs):
        raise raster.RasterError("no raster backend")

    monkeypatch.setattr(pipeline.raster, "save_png_bytes", broken_save)
    result = generate_image(
        image,
        output,
        client=ChunkClient([SVG]),
        settings=_settings(export_png=True),
        console=_console(),
        interactive=False,
    )
    assert result.status == "warning"
    assert result.error is not None and "PNG export failed" in result.error
    assert result.png is None
    assert output.exists()


def test_generate_image_preview_failure_is_note_only(tmp_path, monkeypatch):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"

    def broken_preview(*args, **kwargs):
        raise raster.RasterError("cannot rasterize")

    monkeypatch.setattr(pipeline.raster, "ansi_preview_png", broken_preview)
    result = generate_image(
        image,
        output,
        client=ChunkClient([SVG]),
        settings=_settings(preview=True),
        console=_console(),
        interactive=False,
    )
    assert result.status == "ok"
    assert result.preview is None
    assert any("Preview unavailable" in note for note in result.notes)


def _svg(body: str, width: int = 64, height: int = 64) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">{body}</svg>'
    )


def test_generate_image_semantic_validation_warns_and_saves(tmp_path):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    bad_path = _svg('<rect width="64" height="64" fill="red"/><path d="M0 0 X 5 5"/>')
    result = generate_image(
        image,
        output,
        client=ChunkClient([bad_path]),
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "warning"
    assert result.error is not None
    assert "invalid path command" in result.error
    assert output.exists()


def test_generate_image_default_render_validation_failure_warns(tmp_path, monkeypatch):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"

    def broken_render(*args, **kwargs):
        raise raster.RasterError("renderer exploded")

    monkeypatch.setattr(pipeline.raster, "render_png", broken_render)
    result = generate_image(
        image,
        output,
        client=ChunkClient([SVG]),
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "warning"
    assert result.error is not None
    assert "SVG render failed" in result.error
    assert "renderer exploded" in result.error
    assert output.exists()


def test_generate_image_skips_render_validation_without_backend(tmp_path, monkeypatch):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"

    def unexpected_render(*args, **kwargs):
        raise AssertionError("render_png should not be called")

    monkeypatch.setattr(pipeline.raster, "raster_available", lambda: False)
    monkeypatch.setattr(pipeline.raster, "render_png", unexpected_render)
    result = generate_image(
        image,
        output,
        client=ChunkClient([SVG]),
        settings=_settings(),
        console=_console(),
        interactive=False,
    )
    assert result.status == "ok"
    assert output.exists()


def test_generate_image_verify_similarity(tmp_path):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = generate_image(
        image,
        output,
        client=ChunkClient([SVG]),
        settings=_settings(verify=True),
        console=_console(),
        interactive=False,
    )
    assert result.status == "ok"
    assert result.similarity is not None
    assert result.similarity > 0.9


def test_generate_image_verify_skipped_without_render(tmp_path, monkeypatch):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    monkeypatch.setattr(pipeline.raster, "raster_available", lambda: False)
    result = generate_image(
        image,
        output,
        client=ChunkClient([SVG]),
        settings=_settings(verify=True),
        console=_console(),
        interactive=False,
    )
    assert result.status == "ok"
    assert result.similarity is None
    assert any("Similarity check skipped" in note for note in result.notes)


class SequenceClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def stream_generate(self, model, prompt, image, options):
        self.requests.append((model, prompt, image, options))
        chunks = self.responses[len(self.requests) - 1]
        yield from chunks
        yield StreamDone(STATS)


def test_generate_image_best_of_selects_closer_render(tmp_path):
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    wrong = _svg('<rect width="64" height="64" fill="blue"/>')
    client = SequenceClient([[wrong], [SVG]])
    result = generate_image(
        image,
        output,
        client=client,
        settings=_settings(best_of=2),
        console=_console(),
        interactive=False,
    )
    assert result.status == "ok"
    assert [request[1] for request in client.requests] == ["SVG:", "\nSVG:"]
    assert output.read_text(encoding="utf-8") == SVG + "\n"
    assert any("Selected candidate 2/2" in note for note in result.notes)
