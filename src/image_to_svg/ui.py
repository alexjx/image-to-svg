"""Rich terminal presentation: live streaming dashboard and final summaries."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

from rich import box
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .models import ImageResult, RunInfo
from .ollama import GenerationStats, ModelInfo

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_BARS = "▁▂▃▄▅▆▇█"


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = size / 1024
    for unit in ("KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}:{remainder:04.1f}"


@dataclass
class ProgressState:
    steps: tuple[str, ...] = ("encode", "generate", "validate")
    step: int = 0
    phase: str = "Encoding image"
    started: float = field(default_factory=time.monotonic)
    first_token_at: float | None = None
    chunks: int = 0
    chars: int = 0
    tail: str = ""
    final_stats: GenerationStats | None = None
    finished: bool = False
    _window: deque[tuple[float, int]] = field(default_factory=deque)
    _speed_history: deque[float] = field(default_factory=lambda: deque(maxlen=36))
    _last_sample_at: float = 0.0

    def set_step(self, step: int, phase: str) -> None:
        self.step = max(0, min(step, len(self.steps) - 1))
        self.phase = phase

    def add_chunk(self, text: str) -> None:
        now = time.monotonic()
        if self.first_token_at is None:
            self.first_token_at = now
        self.chunks += 1
        self.chars += len(text)
        self.tail = (self.tail + text)[-1200:]
        self._window.append((now, self.chunks))
        cutoff = now - 1.0
        while len(self._window) > 2 and self._window[0][0] < cutoff:
            self._window.popleft()

    def live_speed(self, now: float) -> float:
        if len(self._window) < 2:
            return 0.0
        span = now - self._window[0][0]
        if span <= 0:
            return 0.0
        return (self.chunks - self._window[0][1]) / span

    def sample_speed(self, now: float) -> None:
        if self.final_stats is not None or self.chunks == 0:
            return
        if now - self._last_sample_at >= 0.12:
            self._speed_history.append(self.live_speed(now))
            self._last_sample_at = now


def _sparkline(history: Sequence[float]) -> str:
    if not history:
        return ""
    peak = max(history) or 1.0
    return "".join(_BARS[min(7, round((sample / peak) * 7))] for sample in history)


def _spinner_frame(now: float) -> str:
    return _SPINNER[int(now * 12) % len(_SPINNER)]


def _steps_text(state: ProgressState) -> Text:
    text = Text()
    for index, name in enumerate(state.steps):
        if index < state.step:
            style, mark = "green", "✓"
        elif index == state.step:
            style, mark = "bold cyan", "●"
        else:
            style, mark = "dim", "○"
        if index:
            text.append("  ›  ", style="dim")
        text.append(f"{name} ", style=style)
        text.append(mark, style=style)
    return text


def _header_panel(info: RunInfo, state: ProgressState) -> Panel:
    grid = Table.grid(padding=(0, 1))
    grid.add_column()

    model_line = Text()
    model_line.append("model ", style="dim")
    model_line.append(info.model, style="bold cyan")
    model_line.append("  ·  host ", style="dim")
    model_line.append(info.host)

    image_line = Text()
    if info.index is not None and info.total is not None:
        image_line.append(f"image {info.index}/{info.total}  ", style="dim")
    image_line.append(info.image_name, style="bold")
    image_line.append(f"  ·  {info.image_dims}  ·  {info.image_size}", style="dim")
    if info.note:
        image_line.append(f"  ·  {info.note}", style="dim")
    image_line.append("  ·  prompt ", style="dim")
    image_line.append(f'"{info.prompt}"', style="yellow")

    grid.add_row(model_line)
    grid.add_row(image_line)
    grid.add_row(_steps_text(state))
    return Panel(
        grid,
        title=Text("Unlimited-SVG", style="bold"),
        title_align="left",
        border_style="cyan",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def render_live(state: ProgressState, info: RunInfo) -> RenderableType:
    now = time.monotonic()
    header = _header_panel(info, state)

    left = Text()
    if state.finished:
        left.append("✓ ", style="bold green")
        left.append(state.phase, style="bold green")
    else:
        left.append(f"{_spinner_frame(now)} ", style="cyan")
        left.append(state.phase, style="bold")

    right = Text()
    elapsed = now - state.started
    stats = state.final_stats
    if stats is not None and stats.eval_tokens:
        right.append(format_duration(elapsed), style="dim")
        right.append("  ·  ", style="dim")
        right.append(f"{stats.eval_tokens} tok")
        right.append("  ·  ", style="dim")
        right.append(f"{stats.tokens_per_s:.0f} tok/s", style="bold cyan")
    elif state.chunks:
        state.sample_speed(now)
        right.append(format_duration(elapsed), style="dim")
        right.append("  ·  ", style="dim")
        right.append(f"{state.chunks} tok")
        right.append("  ·  ", style="dim")
        right.append(f"{state.live_speed(now):.0f} tok/s", style="bold cyan")
    else:
        right.append(format_duration(elapsed), style="dim")

    spark = _sparkline(state._speed_history)
    if spark:
        right.append("  ")
        right.append(spark, style="cyan")

    status = Table.grid(expand=True, padding=(0, 1))
    status.add_column(ratio=1)
    status.add_column(justify="right", no_wrap=True)
    status.add_row(left, right)

    renderables: list[RenderableType] = [header, status]
    tail_lines = state.tail.splitlines()[-10:]
    if tail_lines:
        padded = [""] * (10 - len(tail_lines)) + tail_lines
        content = Text("\n".join(padded), no_wrap=True, overflow="crop")
        renderables.append(
            Panel(
                content,
                title=Text("live output", style="dim"),
                title_align="left",
                border_style="bright_black",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )
    return Group(*renderables)


class _LiveView:
    """Renderable that rebuilds the dashboard from live state on every frame."""

    def __init__(self, state: ProgressState, info: RunInfo):
        self._state = state
        self._info = info

    def __rich_console__(self, console: Console, options: object):
        yield render_live(self._state, self._info)


class Dashboard:
    """Owns the Rich Live display for one image; no-op when disabled."""

    def __init__(
        self,
        console: Console,
        info: RunInfo,
        state: ProgressState,
        *,
        enabled: bool,
    ):
        self._live: Live | None = None
        if enabled:
            self._live = Live(
                _LiveView(state, info),
                console=console,
                refresh_per_second=12,
                transient=True,
                auto_refresh=True,
            )

    def __enter__(self) -> Self:
        if self._live is not None:
            self._live.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._live is not None:
            self._live.__exit__(exc_type, exc_val, exc_tb)

    def refresh(self) -> None:
        if self._live is not None:
            self._live.refresh()


def _status_marker(result: ImageResult) -> tuple[str, str]:
    if result.status == "ok":
        return "✓", "bold green"
    if result.status == "warning":
        return "⚠", "bold yellow"
    return "✗", "bold red"


def print_image_result(
    console: Console,
    result: ImageResult,
    *,
    show_preview: bool = True,
) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(overflow="fold")

    if result.output is None:
        grid.add_row("Image", Text(str(result.image), style="bold"))
    else:
        grid.add_row("Output", Text(str(result.output), style="bold"))

    doc = result.doc
    if doc is not None:
        details = Text()
        if doc.width and doc.height:
            details.append(f"{doc.width}×{doc.height}  ·  ")
        elif doc.viewbox:
            details.append(f"viewBox {doc.viewbox}  ·  ")
        details.append(f"{doc.elements} elements  ·  {doc.paths} paths")
        details.append(f"  ·  {format_bytes(doc.byte_size)}  ·  ")
        if doc.valid:
            details.append("valid XML", style="green")
        else:
            details.append("invalid XML", style="red")
        grid.add_row("SVG", details)

    stats = result.stats
    if stats is not None:
        tokens = Text()
        tokens.append(
            f"{stats.eval_tokens:,} tok in {format_duration(stats.eval_s)} "
            f"({stats.tokens_per_s:.0f} tok/s)"
        )
        if stats.prompt_tokens:
            tokens.append(
                f"  ·  image/prefill {stats.prompt_tokens:,} tok in "
                f"{format_duration(stats.prompt_eval_s)}",
                style="dim",
            )
        grid.add_row("Tokens", tokens)

        timing = Text()
        timing.append(f"total {format_duration(result.elapsed_s)}")
        if result.first_token_s is not None:
            timing.append(f"  ·  first token {format_duration(result.first_token_s)}")
        timing.append(f"  ·  model load {format_duration(stats.load_s)}", style="dim")
        reason_style = "yellow" if stats.done_reason == "length" else "dim"
        timing.append(f"  ·  stop: {stats.done_reason}", style=reason_style)
        grid.add_row("Timing", timing)
    elif result.elapsed_s:
        grid.add_row("Timing", Text(format_duration(result.elapsed_s)))

    if result.png is not None:
        grid.add_row("PNG", Text(str(result.png), style="bold"))

    if result.similarity is not None:
        grid.add_row("Match", Text(f"{result.similarity * 100:.1f}% similarity to input"))

    if result.error:
        key = "Error" if result.status == "error" else "Issue"
        value_style = "red" if result.status == "error" else "yellow"
        grid.add_row(key, Text(result.error, style=value_style))
    for note in result.notes:
        grid.add_row("Note", Text(note, style="dim"))

    marker, marker_style = _status_marker(result)
    if result.status == "ok":
        title_label = "SVG saved"
        border_style = "green"
    elif result.status == "warning":
        title_label = "saved with issues"
        border_style = "yellow"
    else:
        title_label = "generation failed"
        border_style = "red"
    title = Text(f"{marker} {title_label}", style=marker_style)
    console.print(
        Panel(
            grid,
            title=title,
            title_align="left",
            border_style=border_style,
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    if show_preview and result.preview:
        preview_text = Text.from_ansi(result.preview)
        preview_text.justify = "center"
        console.print(
            Panel(
                preview_text,
                title=Text("preview", style="dim"),
                title_align="left",
                border_style="bright_black",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )


def print_batch_line(
    console: Console,
    result: ImageResult,
    index: int,
    total: int,
) -> None:
    marker, marker_style = _status_marker(result)
    line = Text()
    line.append(marker, style=marker_style)
    line.append(f" [{index}/{total}] ", style="dim")
    line.append(result.image.name, style="bold")
    if result.output is not None:
        line.append(" → ")
        line.append(str(result.output), style="cyan")
        if result.stats is not None and result.stats.eval_tokens:
            line.append(
                f"  ·  {result.stats.eval_tokens} tok · {format_duration(result.elapsed_s)}"
                f" · {result.stats.tokens_per_s:.0f} tok/s",
                style="dim",
            )
        elif result.elapsed_s:
            line.append(f"  ·  {format_duration(result.elapsed_s)}", style="dim")
    if result.error:
        error_style = "red" if result.status == "error" else "yellow"
        line.append(f"  —  {result.error}", style=error_style)
    console.print(line)
    for note in result.notes:
        console.print(Text(f"    note: {note}", style="dim"))


def print_batch_summary(console: Console, results: Sequence[ImageResult]) -> None:
    ok = sum(1 for result in results if result.status == "ok")
    warnings = sum(1 for result in results if result.status == "warning")
    failed = sum(1 for result in results if result.status == "error")
    tokens = sum(result.stats.eval_tokens for result in results if result.stats)
    seconds = sum(result.elapsed_s for result in results)
    parts = [f"{len(results)} images", f"{ok} ok"]
    if warnings:
        parts.append(f"{warnings} warning")
    if failed:
        parts.append(f"{failed} failed")
    if tokens:
        parts.append(f"{tokens:,} tok")
    parts.append(f"elapsed {format_duration(seconds)}")
    console.print(Text("  ·  ".join(parts), style="dim"))


_CAPABILITY_LABELS = {
    "thinking": "think",
    "embedding": "embed",
}


def _compact_capabilities(capabilities: Sequence[str]) -> str:
    extras = [
        _CAPABILITY_LABELS.get(cap, cap) for cap in capabilities if cap != "completion"
    ]
    if extras:
        return " ".join(extras)
    if "completion" in capabilities:
        return "text"
    return "—"


def print_models(
    console: Console,
    models: Sequence[ModelInfo],
    default_model: str,
) -> None:
    table = Table(
        title="Installed Ollama models",
        box=box.SIMPLE_HEAD,
        header_style="bold dim",
        title_style="bold",
    )
    table.padding = (0, 1)
    table.add_column("Model", no_wrap=True)
    table.add_column("Size", justify="right", no_wrap=True)
    table.add_column("Details", no_wrap=True)
    table.add_column("Caps", overflow="fold", min_width=9)

    installed_names = {model.name for model in models}
    for model in models:
        is_default = model.name == default_model
        marker = "★ " if is_default else "  "
        details = " ".join(
            part for part in (model.parameter_size, model.quantization) if part
        ) or "—"
        table.add_row(
            f"{marker}{model.name}",
            format_bytes(model.size) if model.size else "—",
            details,
            _compact_capabilities(model.capabilities),
            style="bold cyan" if is_default else None,
        )
    if not models:
        console.print("[yellow]No models are installed on this Ollama server.[/]")
    else:
        console.print(table)
    if default_model not in installed_names:
        console.print(
            Text(
                f"Default model '{default_model}' is not installed; pass --model or import it first.",
                style="dim",
            )
        )
