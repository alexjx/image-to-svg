from __future__ import annotations

from pathlib import Path

import pytest

from image_to_svg.planning import (
    Job,
    PlanningError,
    expand_inputs,
    plan_jobs,
    validate_outputs,
)


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_expand_directory_sorted_filters_suffixes_and_dedupes(tmp_path):
    a = _touch(tmp_path / "a.jpg")
    b = _touch(tmp_path / "b.PNG")
    _touch(tmp_path / "notes.txt")
    _touch(tmp_path / "sub" / "nested.png")
    expanded = expand_inputs([tmp_path, b, a])
    assert expanded == [a, b]


def test_expand_skips_duplicate_files_by_resolved_path(tmp_path):
    img = _touch(tmp_path / "photo.png")
    link = tmp_path / "link.png"
    link.symlink_to(img)
    assert expand_inputs([img, link]) == [img]


def test_expand_empty_directory_errors(tmp_path):
    with pytest.raises(PlanningError) as exc_info:
        expand_inputs([tmp_path])
    assert "No image files found" in str(exc_info.value)


def test_plan_default_out_next_to_input(tmp_path):
    img = _touch(tmp_path / "photo.jpg")
    jobs = plan_jobs([img])
    assert jobs == [Job(image=img, output=tmp_path / "photo.svg")]


def test_plan_out_file_and_existing_out_dir(tmp_path):
    img = _touch(tmp_path / "photo.png")
    explicit = tmp_path / "custom.svg"
    assert plan_jobs([img], out=explicit)[0].output == explicit
    existing_dir = tmp_path / "out"
    existing_dir.mkdir()
    assert plan_jobs([img], out=existing_dir)[0].output == existing_dir / "photo.svg"


def test_plan_out_dir_created_for_multiple_inputs(tmp_path):
    one = _touch(tmp_path / "one.png")
    two = _touch(tmp_path / "two.png")
    out_dir = tmp_path / "new" / "out"
    jobs = plan_jobs([one, two], out_dir=out_dir)
    assert out_dir.is_dir()
    assert [job.output for job in jobs] == [out_dir / "one.svg", out_dir / "two.svg"]


def test_plan_conflicts_and_errors(tmp_path):
    one = _touch(tmp_path / "one.png")
    two = _touch(tmp_path / "two.png")
    with pytest.raises(PlanningError):
        plan_jobs([one, two], out=tmp_path / "x.svg")
    with pytest.raises(PlanningError):
        plan_jobs([one], out=tmp_path / "x.svg", out_dir=tmp_path / "d")
    with pytest.raises(PlanningError):
        plan_jobs([one], out=tmp_path / "missing" / "x.svg")
    with pytest.raises(PlanningError):
        plan_jobs([one], out=one)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    first = _touch(tmp_path / "a" / "same.png")
    second = _touch(tmp_path / "b" / "same.png")
    with pytest.raises(PlanningError) as exc_info:
        plan_jobs([first, second], out_dir=out_dir)
    assert "same output" in str(exc_info.value)


def test_validate_outputs_overwrite_and_png_rules(tmp_path):
    img = _touch(tmp_path / "source.png")
    job = Job(image=img, output=tmp_path / "photo.svg")
    validate_outputs([job])
    job.output.write_text("old")
    with pytest.raises(PlanningError):
        validate_outputs([job])
    validate_outputs([job], force=True)
    png = tmp_path / "photo.png"
    _touch(png)
    with pytest.raises(PlanningError):
        validate_outputs([job], png=True)
    png.unlink()
    validate_outputs([job], png=True, force=True)
    job.output.unlink()
    job.output.mkdir()
    with pytest.raises(PlanningError):
        validate_outputs([job], force=True)


def test_png_export_never_overwrites_input_image(tmp_path):
    img = _touch(tmp_path / "photo.png")
    job = Job(image=img, output=tmp_path / "photo.svg")
    with pytest.raises(PlanningError) as exc_info:
        validate_outputs([job], png=True)
    assert "overwrite an input image" in str(exc_info.value)
    with pytest.raises(PlanningError):
        validate_outputs([job], png=True, force=True)


def test_output_cannot_overwrite_another_input(tmp_path):
    first = _touch(tmp_path / "a.png")
    second = _touch(tmp_path / "a.svg")
    with pytest.raises(PlanningError) as exc_info:
        plan_jobs([first, second])
    assert "overwrite an input image" in str(exc_info.value)
