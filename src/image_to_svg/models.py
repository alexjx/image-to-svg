"""Shared data structures passed between the CLI, pipeline, and UI layers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from .svgdoc import SvgDocument

Status = Literal["ok", "warning", "error"]


class GenerationError(RuntimeError):
    """A generation backend failed or could not run."""


@dataclass(frozen=True)
class GenerationOptions:
    max_tokens: int = 30000
    temperature: float = 0.0
    seed: int | None = None
    num_ctx: int = 32768

    def as_payload(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "num_predict": self.max_tokens,
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
        }
        if self.seed is not None:
            options["seed"] = self.seed
        return options


@dataclass(frozen=True)
class GenerationStats:
    done_reason: str
    total_s: float
    load_s: float
    prompt_eval_s: float
    eval_s: float
    prompt_tokens: int
    eval_tokens: int

    @property
    def tokens_per_s(self) -> float:
        return self.eval_tokens / self.eval_s if self.eval_s > 0 else 0.0


@dataclass(frozen=True)
class StreamDone:
    stats: GenerationStats


StreamEvent = str | StreamDone


class StreamingClient(Protocol):
    def stream_generate(
        self,
        model: str,
        prompt: str,
        image: bytes,
        options: GenerationOptions,
    ) -> Iterator[StreamEvent]: ...


@dataclass(frozen=True)
class RunInfo:
    model: str
    host: str
    image_name: str
    image_dims: str
    image_size: str
    prompt: str
    index: int | None = None
    total: int | None = None
    note: str | None = None


@dataclass(frozen=True)
class GenerationSettings:
    model: str
    host: str
    prompt: str
    options: GenerationOptions
    export_png: bool = False
    preview: bool = False
    preview_cols: int = 48
    force: bool = False
    verify: bool = False
    best_of: int = 1


@dataclass
class ImageResult:
    image: Path
    output: Path | None
    status: Status
    doc: SvgDocument | None = None
    stats: GenerationStats | None = None
    first_token_s: float | None = None
    elapsed_s: float = 0.0
    png: Path | None = None
    preview: str | None = None
    error: str | None = None
    notes: tuple[str, ...] = ()
    similarity: float | None = None
