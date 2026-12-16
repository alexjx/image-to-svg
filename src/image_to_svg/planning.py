"""Expand input paths into concrete input/output jobs and validate overwrite rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
)


class PlanningError(RuntimeError):
    """Input, output, or overwrite plan is invalid."""


@dataclass(frozen=True)
class Job:
    image: Path
    output: Path


def expand_inputs(inputs: Sequence[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for item in inputs:
        if item.is_dir():
            candidates = sorted(
                path
                for path in item.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if not candidates:
                raise PlanningError(f"No image files found in directory: {item}")
        else:
            candidates = [item]
        for candidate in candidates:
            key = str(candidate.resolve())
            if key in seen:
                continue
            seen.add(key)
            result.append(candidate)
    return result


def plan_jobs(
    inputs: Sequence[Path],
    *,
    out: Path | None = None,
    out_dir: Path | None = None,
) -> list[Job]:
    if out is not None and out_dir is not None:
        raise PlanningError("--out and --out-dir cannot be used together.")
    sources = expand_inputs(inputs)
    if not sources:
        raise PlanningError("No input images were provided.")
    if out is not None and len(sources) > 1:
        raise PlanningError("--out can only be used with a single image; use --out-dir instead.")
    if out_dir is not None and out_dir.exists() and not out_dir.is_dir():
        raise PlanningError(f"Output directory path is not a directory: {out_dir}")

    jobs: list[Job] = []
    seen_outputs: set[str] = set()
    source_keys = {str(source.resolve()) for source in sources}
    for source in sources:
        if out_dir is not None:
            destination = out_dir / f"{source.stem}.svg"
        elif out is not None and out.exists() and out.is_dir():
            destination = out / f"{source.stem}.svg"
        elif out is not None:
            if not out.parent.exists():
                raise PlanningError(f"Output directory does not exist: {out.parent}")
            destination = out
        else:
            destination = source.with_suffix(".svg")

        key = str(destination.resolve())
        if key in source_keys:
            raise PlanningError(f"Output would overwrite an input image: {destination}")
        if key in seen_outputs:
            raise PlanningError(f"Multiple inputs map to the same output: {destination}")
        seen_outputs.add(key)
        jobs.append(Job(image=source, output=destination))

    if out_dir is not None:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PlanningError(f"Cannot create output directory {out_dir}: {exc}") from exc
    return jobs


def validate_outputs(jobs: Sequence[Job], *, force: bool = False, png: bool = False) -> None:
    source_keys = {str(job.image.resolve()) for job in jobs}
    for job in jobs:
        if job.output.exists():
            if job.output.is_dir():
                raise PlanningError(f"Output path is a directory: {job.output}")
            if not force:
                raise PlanningError(
                    f"Output already exists: {job.output} (use --force to overwrite)"
                )
        if png:
            png_path = job.output.with_suffix(".png")
            if str(png_path.resolve()) in source_keys:
                raise PlanningError(
                    f"PNG output would overwrite an input image: {png_path} "
                    "(choose a different --out/--out-dir)"
                )
            if png_path.exists() and not force:
                raise PlanningError(
                    f"PNG output already exists: {png_path} (use --force to overwrite)"
                )
