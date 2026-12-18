"""Orchestrate one image generation: load, stream, validate, save, and render."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console

from . import images, raster, ui
from .models import (
    GenerationError,
    GenerationSettings,
    GenerationStats,
    ImageResult,
    RunInfo,
    StreamDone,
    StreamingClient,
)
from .svgdoc import SvgDocument, crop_to_content, extract, write_svg
from .validation import validate_svg


class GenerationInterrupted(Exception):
    def __init__(self, partial: Path | None):
        self.partial = partial
        super().__init__("generation interrupted")


@dataclass
class _Candidate:
    raw: str
    stats: GenerationStats
    doc: SvgDocument
    issues: list[str] = field(default_factory=list)
    rendered_png: bytes | None = None
    render_error: str | None = None
    similarity: float | None = None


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


def _candidate_prompts(prompt: str, best_of: int) -> list[str]:
    """Return prompt variants for best-of reranking.

    The model's training prompt has text immediately after the image tokens.
    A newline between image and text is an off-distribution variant that often
    fixes different failure modes (notably certain letterforms); generating
    both and selecting by rendered similarity is much more robust than either
    prompt alone.
    """
    if best_of <= 1:
        return [prompt]
    alternate = prompt[1:] if prompt.startswith("\n") else f"\n{prompt}"
    if alternate == prompt:
        return [prompt]
    return [prompt, alternate][:best_of]


def _reset_progress(state: ui.ProgressState, phase: str) -> None:
    state.first_token_at = None
    state.chunks = 0
    state.chars = 0
    state.tail = ""
    state.final_stats = None
    state.finished = False
    state._window.clear()
    state._speed_history.clear()
    state._last_sample_at = 0.0
    state.set_step(1, phase)


def _stream_candidate(
    *,
    client: StreamingClient,
    settings: GenerationSettings,
    loaded: images.LoadedImage,
    prompt: str,
    output_path: Path,
    state: ui.ProgressState,
    dash: ui.Dashboard,
) -> tuple[_Candidate | None, GenerationStats | None, str | None, float | None]:
    buffer: list[str] = []
    stats: GenerationStats | None = None
    request_started = time.monotonic()
    try:
        for event in client.stream_generate(settings.model, prompt, loaded.data, settings.options):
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
    except GenerationError as exc:
        return None, stats, str(exc), _first_token_s(state, request_started)

    first_token_s = _first_token_s(state, request_started)
    if stats is None:
        return None, None, "Generation stream ended without statistics.", first_token_s

    state.set_step(2, "Validating SVG")
    dash.refresh()
    raw = "".join(buffer)
    doc = extract(raw)
    issues: list[str] = []
    if doc.valid:
        doc = crop_to_content(doc, loaded.content_box)
        issues = validate_svg(doc)

    candidate = _Candidate(raw=raw, stats=stats, doc=doc, issues=issues)
    if doc.valid and raster.raster_available():
        try:
            candidate.rendered_png = raster.render_png(doc.text)
        except raster.RasterError as exc:
            candidate.render_error = f"SVG render failed: {exc}"
        else:
            try:
                candidate.similarity = raster.similarity(
                    candidate.rendered_png, loaded.reference_png
                )
            except raster.RasterError:
                pass
    return candidate, stats, None, first_token_s


def _pick_candidate(candidates: list[_Candidate]) -> int:
    if not candidates:
        return 0
    valid = [i for i, candidate in enumerate(candidates) if candidate.doc.valid]
    if not valid:
        return 0
    scored = [i for i in valid if candidates[i].similarity is not None]
    if scored:
        return max(scored, key=lambda i: candidates[i].similarity or 0.0)
    return valid[0]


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

    downgrade_notes: list[str] = []
    candidates: list[_Candidate] = []
    stats: GenerationStats | None = None
    first_token_s: float | None = None
    prompts = _candidate_prompts(settings.prompt, max(1, settings.best_of))

    with ui.Dashboard(console, info, state, enabled=interactive) as dash:
        for candidate_index, candidate_prompt in enumerate(prompts):
            if candidate_index > 0:
                if not raster.raster_available() and (not candidates or candidates[0].doc.valid):
                    break
                _reset_progress(state, f"Generating candidate {candidate_index + 1}/{len(prompts)}")
                dash.refresh()
            candidate, candidate_stats, error, candidate_first_token = _stream_candidate(
                client=client,
                settings=settings,
                loaded=loaded,
                prompt=candidate_prompt,
                output_path=output_path,
                state=state,
                dash=dash,
            )
            if candidate_index == 0:
                first_token_s = candidate_first_token
            if candidate is None:
                if candidate_index == 0:
                    return ImageResult(
                        image=image_path,
                        output=None,
                        status="error",
                        error=error,
                        stats=candidate_stats,
                        first_token_s=candidate_first_token,
                        elapsed_s=time.monotonic() - started,
                    )
                if error is not None:
                    downgrade_notes.append(f"Candidate {candidate_index + 1} skipped: {error}")
                continue
            candidates.append(candidate)
            stats = candidate.stats

        if not candidates:
            return ImageResult(
                image=image_path,
                output=None,
                status="error",
                error="Generation produced no usable candidate.",
                first_token_s=first_token_s,
                elapsed_s=time.monotonic() - started,
            )

        selected_index = _pick_candidate(candidates)
        selected = candidates[selected_index]
        stats = selected.stats
        doc = selected.doc
        issues = selected.issues
        rendered_png = selected.rendered_png
        similarity = selected.similarity

        notes: list[str] = list(downgrade_notes)
        if selected_index > 0:
            notes.append(f"Selected candidate {selected_index + 1}/{len(candidates)}.")

        state.set_step(2, "Validating SVG")
        dash.refresh()
        try:
            write_svg(output_path, doc, force=settings.force)
        except OSError as exc:
            return ImageResult(
                image=image_path,
                output=None,
                status="error",
                error=f"Cannot write {output_path}: {exc}",
                stats=stats,
                first_token_s=first_token_s,
                elapsed_s=time.monotonic() - started,
            )

        status = "ok"
        error: str | None = None
        if not doc.valid:
            status = "warning"
            error = doc.error
        elif issues:
            status = "warning"
            error = "; ".join(issues)

        png_path: Path | None = None
        preview_text: str | None = None

        if settings.preview:
            phase = "Rendering preview"
        elif settings.export_png:
            phase = "Exporting PNG"
        else:
            phase = "Validating render"
        if len(state.steps) > 3:
            state.set_step(3, phase)
            dash.refresh()

        if doc.valid and raster.raster_available() and rendered_png is None:
            if selected.render_error is not None:
                message = selected.render_error
                if status == "ok":
                    status = "warning"
                    error = message
                else:
                    notes.append(message)
            else:
                try:
                    rendered_png = raster.render_png(doc.text)
                    try:
                        similarity = raster.similarity(rendered_png, loaded.reference_png)
                    except raster.RasterError:
                        pass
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
                    preview_text = raster.ansi_preview_png(rendered_png, cols=settings.preview_cols)
                else:
                    preview_text = raster.ansi_preview(doc.text, cols=settings.preview_cols)
            except raster.RasterError as exc:
                notes.append(f"Preview unavailable: {exc}")

        if settings.verify:
            if rendered_png is None:
                notes.append("Similarity check skipped: SVG was not rasterized.")
            elif similarity is None:
                try:
                    similarity = raster.similarity(rendered_png, loaded.reference_png)
                except raster.RasterError as exc:
                    notes.append(f"Similarity check failed: {exc}")
        else:
            similarity = None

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
        first_token_s=first_token_s,
        elapsed_s=time.monotonic() - started,
        png=png_path,
        preview=preview_text,
        error=error,
        notes=tuple(notes),
        similarity=similarity,
    )
