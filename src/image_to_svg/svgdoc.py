"""Extraction, validation, and atomic saving of SVG documents from model output."""

from __future__ import annotations

import os
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SVG_START = re.compile(r"<svg(?=[\s/>])", re.IGNORECASE)
_SVG_END = re.compile(r"</svg\s*>", re.IGNORECASE)


def _file_mode() -> int:
    current = os.umask(0)
    os.umask(current)
    return 0o666 & ~current


@dataclass(frozen=True)
class SvgDocument:
    text: str
    valid: bool
    error: str | None = None
    truncated: bool = False
    wrapped: bool = False
    width: str | None = None
    height: str | None = None
    viewbox: str | None = None
    elements: int = 0
    paths: int = 0

    @property
    def byte_size(self) -> int:
        return len(self.text.encode("utf-8"))


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _inspect(text: str) -> tuple[bool, str | None, dict[str, Any]]:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return False, f"invalid XML: {exc}", {}
    if _local_name(root.tag) != "svg":
        return False, f"root element is <{_local_name(root.tag)}>, not <svg>", {}
    elements = 0
    paths = 0
    for node in root.iter():
        elements += 1
        if _local_name(node.tag) == "path":
            paths += 1
    meta: dict[str, Any] = {
        "width": root.attrib.get("width"),
        "height": root.attrib.get("height"),
        "viewbox": root.attrib.get("viewBox"),
        "elements": elements,
        "paths": paths,
    }
    return True, None, meta


def extract(raw: str) -> SvgDocument:
    """Pull the SVG element out of model output and validate it as XML."""
    start = _SVG_START.search(raw)
    if start is None:
        stripped = raw.strip()
        return SvgDocument(
            text=stripped,
            valid=False,
            error="model output contains no <svg> element",
            wrapped=bool(stripped),
        )

    ends = list(_SVG_END.finditer(raw, start.start()))
    truncated = not ends
    if truncated:
        text = raw[start.start() :].strip()
        wrapped = start.start() > 0
        valid, error, meta = _inspect(text)
        reason = "SVG is truncated (missing closing </svg>)"
        error = f"{reason}; {error}" if error else reason
        return SvgDocument(
            text=text,
            valid=False,
            error=error,
            truncated=True,
            wrapped=wrapped,
            **meta,
        )

    chosen_end = ends[-1].end()
    chosen_text = raw[start.start() : chosen_end].strip()
    valid, error, meta = _inspect(chosen_text)
    if not valid and len(ends) > 1:
        # Multiple top-level <svg> blocks: prefer an earlier, complete one.
        for match in reversed(ends[:-1]):
            candidate = raw[start.start() : match.end()].strip()
            cand_valid, cand_error, cand_meta = _inspect(candidate)
            if cand_valid:
                chosen_end, chosen_text = match.end(), candidate
                valid, error, meta = cand_valid, cand_error, cand_meta
                break
    wrapped = start.start() > 0 or bool(raw[chosen_end:].strip())
    return SvgDocument(
        text=chosen_text,
        valid=valid,
        error=error,
        truncated=False,
        wrapped=wrapped,
        **meta,
    )


_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:px)?$")


def _parse_number(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not _NUM.match(text):
        return None
    return float(text[:-2].strip() if text.endswith("px") else text)


def _parse_viewbox(value: str | None) -> tuple[float, float, float, float] | None:
    if not value:
        return None
    parts = [part for part in re.split(r"[\s,]+", value.strip()) if part]
    if len(parts) != 4:
        return None
    try:
        x, y, width, height = (float(part) for part in parts)
    except ValueError:
        return None
    if width <= 0 or height <= 0:
        return None
    return x, y, width, height


def _format_number(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _root_open_tag_bounds(text: str) -> tuple[int, int] | None:
    match = _SVG_START.search(text)
    if match is None:
        return None
    quote: str | None = None
    for index in range(match.start(), len(text)):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char == ">":
            return match.start(), index + 1
    return None


def crop_to_content(document: SvgDocument, box: tuple[float, float, float, float]) -> SvgDocument:
    """Crop padding bars by adjusting the SVG root width/height/viewBox."""
    if not document.valid:
        return document
    x0, y0, x1, y1 = box
    x0, y0 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, y0))
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return document
    if x0 <= 1e-6 and y0 <= 1e-6 and x1 >= 1 - 1e-6 and y1 >= 1 - 1e-6:
        return document

    bounds = _root_open_tag_bounds(document.text)
    if bounds is None:
        return document
    start, end = bounds
    open_tag = document.text[start:end]
    self_closing = open_tag.endswith("/>")
    inner = open_tag[:-2] if self_closing else open_tag[:-1]

    root_attr_match = re.search(r"\bviewBox\s*=\s*(\"[^\"]*\"|'[^']*')", inner)
    attr_viewbox = root_attr_match.group(1)[1:-1] if root_attr_match else None
    viewbox = _parse_viewbox(attr_viewbox)
    root_width = _parse_number(_root_attr(document.text, "width"))
    root_height = _parse_number(_root_attr(document.text, "height"))
    if viewbox is None:
        if root_width and root_height:
            viewbox = (0.0, 0.0, root_width, root_height)
        else:
            return document
    vb_x, vb_y, vb_width, vb_height = viewbox

    crop_x = vb_x + x0 * vb_width
    crop_y = vb_y + y0 * vb_height
    crop_width = (x1 - x0) * vb_width
    crop_height = (y1 - y0) * vb_height
    pixel_width = (
        root_width * (x1 - x0) if root_width else crop_width
    )
    pixel_height = (
        root_height * (y1 - y0) if root_height else crop_height
    )

    cleaned = re.sub(
        r"""\s(?:width|height|viewBox)\s*=\s*(?:"[^"]*"|'[^']*')""",
        "",
        inner,
        flags=re.IGNORECASE,
    ).rstrip()
    attributes = (
        f' width="{_format_number(pixel_width)}"'
        f' height="{_format_number(pixel_height)}"'
        f' viewBox="{_format_number(crop_x)} {_format_number(crop_y)}'
        f' {_format_number(crop_width)} {_format_number(crop_height)}"'
    )
    new_open_tag = cleaned + attributes + (" />" if self_closing else ">")
    new_text = new_open_tag + document.text[end:]
    valid, error, meta = _inspect(new_text)
    if not valid:
        return document
    return SvgDocument(
        text=new_text,
        valid=True,
        error=error,
        truncated=document.truncated,
        wrapped=document.wrapped,
        **meta,
    )


def _root_attr(text: str, name: str) -> str | None:
    bounds = _root_open_tag_bounds(text)
    if bounds is None:
        return None
    open_tag = text[bounds[0] : bounds[1]]
    match = re.search(
        rf"""\s{re.escape(name)}\s*=\s*(?:"([^"]*)"|'([^']*)')""",
        open_tag,
    )
    if match is None:
        return None
    return match.group(1) if match.group(1) is not None else match.group(2)


def write_svg(path: Path, document: SvgDocument, *, force: bool = False) -> None:
    """Atomically write the document; refuse to overwrite unless forced."""
    if path.exists() and not force:
        raise FileExistsError(f"Output already exists: {path} (use --force to overwrite)")
    content = document.text.rstrip() + ("\n" if document.text.strip() else "")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.chmod(temp_name, _file_mode())
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
