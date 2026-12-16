"""Shared data structures passed between the CLI, pipeline, and UI layers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .ollama import GenerationOptions, GenerationStats
from .svgdoc import SvgDocument

Status = Literal["ok", "warning", "error"]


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
