"""Orchestrate one image generation: load, stream, validate, save, and render."""

from __future__ import annotations

import time
from pathlib import Path

from rich.console import Console

from . import images, raster, ui
from .models import GenerationSettings, ImageResult, RunInfo
from .ollama import GenerationStats, OllamaError, StreamDone, StreamingClient
from .svgdoc import crop_to_content, extract, write_svg
from .validation import validate_svg


class GenerationInterrupted(Exception):
    def __init__(self, partial: Path | None):
        self.partial = partial
        super().__init__("generation interrupted")


def _first_token_s(state: ui.ProgressState, request_started: float) -> float | None:
    if state.first_token_at is None:
        return None
    return max(0.0, state.first_token_at - request_started)


def _save_partial(output_path: Path, raw: str) -> Path | None:
    if not raw.strip():
        return None
    partial = output_path.with_name(f"{output_path.stem}.partial.svg")
    try:
        partial.write_text(raw, encoding="utf-8")
    except OSError:
        return None
    return partial


def generate_image(
    image_path: Path,
    output_path: Path,
    *,
    client: StreamingClient,
    settings: GenerationSettings,
    console: Console,
    interactive: bool,
    index: int | None = None,
    total: int | None = None,
) -> ImageResult:
    started = time.monotonic()
    try:
        loaded = images.load_image(image_path)
    except images.ImageLoadError as exc:
        return ImageResult(
            image=image_path,
            output=None,
            status="error",
            error=str(exc),
            elapsed_s=time.monotonic() - started,
        )

    note = (
        None
        if loaded.width == loaded.height
        else f"padded to {images.CANVAS_SIZE}×{images.CANVAS_SIZE}"
    )
    info = RunInfo(
        model=settings.model,
        host=settings.host,
        image_name=image_path.name,
        image_dims=f"{loaded.width}×{loaded.height}",
        image_size=ui.format_bytes(loaded.size_bytes),
        prompt=settings.prompt,
        index=index,
        total=total,
        note=note,
    )
    steps = ["encode", "generate", "validate"]
    if raster.raster_available() or settings.preview or settings.export_png:
        steps.append("render")
    state = ui.ProgressState(steps=tuple(steps))

    buffer: list[str] = []
    stats: GenerationStats | None = None
    request_started = time.monotonic()

    with ui.Dashboard(console, info, state, enabled=interactive) as dash:
        try:
            for event in client.stream_generate(
                settings.model, settings.prompt, loaded.data, settings.options
            ):
                if isinstance(event, StreamDone):
                    stats = event.stats
                    state.final_stats = stats
                    continue
                if state.chunks == 0:
                    state.set_step(1, "Generating SVG")
                buffer.append(event)
                state.add_chunk(event)
        except KeyboardInterrupt:
            partial = _save_partial(output_path, "".join(buffer))
            raise GenerationInterrupted(partial) from None
        except OllamaError as exc:
            return ImageResult(
                image=image_path,
                output=None,
                status="error",
                error=str(exc),
                stats=stats,
                first_token_s=_first_token_s(state, request_started),
                elapsed_s=time.monotonic() - started,
            )

        if stats is None:
            return ImageResult(
                image=image_path,
                output=None,
                status="error",
                error="Ollama stream ended without generation statistics.",
                first_token_s=_first_token_s(state, request_started),
                elapsed_s=time.monotonic() - started,
            )

        state.set_step(2, "Validating SVG")
        dash.refresh()
        raw = "".join(buffer)
        doc = extract(raw)
        issues: list[str] = []
        if doc.valid:
            doc = crop_to_content(doc, loaded.content_box)
            issues = validate_svg(doc)
        try:
            write_svg(output_path, doc, force=settings.force)
        except OSError as exc:
            return ImageResult(
                image=image_path,
                output=None,
                status="error",
                error=f"Cannot write {output_path}: {exc}",
                stats=stats,
                first_token_s=_first_token_s(state, request_started),
                elapsed_s=time.monotonic() - started,
            )

        status = "ok"
        error: str | None = None
        notes: list[str] = []
        if not doc.valid:
            status = "warning"
            error = doc.error
        elif issues:
            status = "warning"
            error = "; ".join(issues)

        rendered_png: bytes | None = None
        png_path: Path | None = None
        preview_text: str | None = None
        similarity: float | None = None

        if settings.preview:
            phase = "Rendering preview"
        elif settings.export_png:
            phase = "Exporting PNG"
        else:
            phase = "Validating render"
        if len(state.steps) > 3:
            state.set_step(3, phase)
            dash.refresh()

        if doc.valid and raster.raster_available():
            try:
                rendered_png = raster.render_png(doc.text)
            except raster.RasterError as exc:
                message = f"SVG render failed: {exc}"
                if status == "ok":
                    status = "warning"
                    error = message
                else:
                    notes.append(message)

        if settings.export_png:
            png_path = output_path.with_suffix(".png")
            try:
                if rendered_png is not None:
                    raster.save_png_bytes(rendered_png, png_path, force=settings.force)
                else:
                    raster.save_png(doc.text, png_path, force=settings.force)
            except (raster.RasterError, OSError) as exc:
                png_path = None
                message = f"PNG export failed: {exc}"
                if status == "ok":
                    status = "warning"
                    error = message
                else:
                    notes.append(message)

        if settings.preview:
            try:
                if rendered_png is not None:
                    preview_text = raster.ansi_preview_png(
                        rendered_png, cols=settings.preview_cols
                    )
                else:
                    preview_text = raster.ansi_preview(doc.text, cols=settings.preview_cols)
            except raster.RasterError as exc:
                notes.append(f"Preview unavailable: {exc}")

        if settings.verify:
            if rendered_png is None:
                notes.append("Similarity check skipped: SVG was not rasterized.")
            else:
                try:
                    similarity = raster.similarity(rendered_png, loaded.reference_png)
                except raster.RasterError as exc:
                    notes.append(f"Similarity check failed: {exc}")

        state.step = len(state.steps)
        state.finished = True
        state.phase = "Done"
        dash.refresh()

    return ImageResult(
        image=image_path,
        output=output_path,
        status=status,
        doc=doc,
        stats=stats,
        first_token_s=_first_token_s(state, request_started),
        elapsed_s=time.monotonic() - started,
        png=png_path,
        preview=preview_text,
        error=error,
        notes=tuple(notes),
        similarity=similarity,
    )
