"""Semantic sanity checks for generated SVG output.

These checks go beyond XML well-formedness: path data grammar, numeric geometry,
transform syntax, local references, duplicate IDs, and unsafe/external content.
Each issue is a short human-readable string; an empty list means no problems found.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

from .svgdoc import SvgDocument

_PATH_ARGC = {
    "M": 2,
    "L": 2,
    "T": 2,
    "H": 1,
    "V": 1,
    "C": 6,
    "S": 4,
    "Q": 4,
    "A": 7,
    "Z": 0,
}
_DRAWABLE = frozenset(
    {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline", "image", "text", "use"}
)
_UNSAFE_TAGS = frozenset({"script", "foreignObject", "iframe", "object", "embed"})
_TRANSFORM_ARGC = {
    "matrix": {6},
    "translate": {1, 2},
    "scale": {1, 2},
    "rotate": {1, 3},
    "skewX": {1},
    "skewY": {1},
}
_GEOMETRY_ATTRS = frozenset(
    {
        "x",
        "y",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy",
        "r",
        "rx",
        "ry",
        "fx",
        "fy",
        "fr",
        "dx",
        "dy",
        "width",
        "height",
        "stroke-width",
        "stroke-dashoffset",
        "opacity",
        "fill-opacity",
        "stroke-opacity",
        "offset",
    }
)
_NUM_TOKEN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_NONFINITE = re.compile(r"(?i)(?<![\w.-])(?:nan|[+-]?inf(?:inity)?)(?![\w-])")
_LENGTH = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(%|px|pt|pc|mm|cm|in|em|ex)?"
)
_TRANSFORM_CALL = re.compile(r"([A-Za-z]+)\s*\(([^()]*)\)")
_URL_FUNC = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.IGNORECASE)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_numbers(text: str) -> list[float] | None:
    values: list[float] = []
    pos = 0
    length = len(text)
    while pos < length:
        while pos < length and (text[pos].isspace() or text[pos] == ","):
            pos += 1
        if pos >= length:
            break
        match = _NUM_TOKEN.match(text, pos)
        if match is None:
            return None
        value = float(match.group(0))
        if not math.isfinite(value):
            return None
        values.append(value)
        pos = match.end()
    return values


def check_path_data(d: str) -> str | None:
    """Validate SVG path data grammar; return an error message or None."""
    text = d.strip()
    if not text:
        return None
    length = len(text)
    i = 0

    def skip_separators() -> None:
        nonlocal i
        while i < length and (text[i].isspace() or text[i] == ","):
            i += 1

    def read_number() -> float | None:
        nonlocal i
        match = _NUM_TOKEN.match(text, i)
        if match is None:
            return None
        value = float(match.group(0))
        if not math.isfinite(value):
            raise ValueError("non-finite coordinate")
        i = match.end()
        return value

    def read_flag() -> int | None:
        nonlocal i
        if i < length and text[i] in "01":
            value = int(text[i])
            i += 1
            return value
        return None

    skip_separators()
    if i >= length:
        return None
    previous = None
    while True:
        skip_separators()
        if i >= length:
            break
        char = text[i]
        if char.isalpha():
            if char not in "MmLlHhVvCcSsQqTtAaZz":
                return f"invalid path command '{char}'"
            command = char
            i += 1
        else:
            if previous is None:
                return f"expected path command near '{text[i : i + 12]}'"
            if previous in "Zz":
                return f"unexpected data after {previous} near '{text[i : i + 12]}'"
            command = {"M": "L", "m": "l"}.get(previous, previous)
        upper = command.upper()
        if upper == "Z":
            previous = command
            continue
        argc = _PATH_ARGC[upper]
        for arg_index in range(argc):
            skip_separators()
            try:
                if upper == "A" and arg_index in (3, 4):
                    if read_flag() is None:
                        return f"invalid arc flag near '{text[i : i + 12]}'"
                elif read_number() is None:
                    return f"expected number for {command} near '{text[i : i + 12]}'"
            except ValueError:
                return f"non-finite coordinate near '{text[i : i + 12]}'"
        previous = command
    return None


def _check_transform(value: str) -> str | None:
    text = value
    if not text.strip():
        return None
    pos = 0
    length = len(text)
    while pos < length:
        while pos < length and (text[pos].isspace() or text[pos] == ","):
            pos += 1
        if pos >= length:
            break
        match = _TRANSFORM_CALL.match(text, pos)
        if match is None:
            return f"invalid transform syntax near '{text[pos : pos + 16]}'"
        name = match.group(1)
        allowed = _TRANSFORM_ARGC.get(name)
        if allowed is None:
            return f"unknown transform '{name}'"
        numbers = _parse_numbers(match.group(2).strip())
        if numbers is None:
            return f"invalid numbers in transform {name}()"
        if len(numbers) not in allowed:
            return f"transform {name}() expects {sorted(allowed)} arguments, got {len(numbers)}"
        pos = match.end()
    return None


def _check_length(value: str, name: str) -> str | None:
    text = value.strip()
    if not text:
        return f"{name} attribute is empty"
    if _NONFINITE.search(text):
        return f"{name} is not finite: {value!r}"
    match = _LENGTH.fullmatch(text)
    if match is None:
        return f"invalid {name} value: {value!r}"
    number = float(match.group(1))
    if not math.isfinite(number) or number <= 0:
        return f"{name} must be positive: {value!r}"
    return None


def _check_viewbox(value: str) -> str | None:
    parts = [part for part in re.split(r"[\s,]+", value.strip()) if part]
    if len(parts) != 4:
        return f"viewBox must have 4 numbers: {value!r}"
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return f"invalid viewBox numbers: {value!r}"
    if not all(math.isfinite(number) for number in numbers):
        return f"viewBox contains non-finite values: {value!r}"
    if numbers[2] <= 0 or numbers[3] <= 0:
        return f"viewBox width and height must be positive: {value!r}"
    return None


def validate_svg(document: SvgDocument) -> list[str]:
    """Return semantic validation issues for a parsed SVG document."""
    if not document.valid:
        return []
    try:
        root = ET.fromstring(document.text)
    except ET.ParseError as exc:
        return [f"invalid XML: {exc}"]

    issues: list[str] = []
    if _local_name(root.tag) != "svg":
        return [f"root element is <{_local_name(root.tag)}>, not <svg>"]

    width_attr = root.attrib.get("width")
    height_attr = root.attrib.get("height")
    if width_attr is not None:
        problem = _check_length(width_attr, "width")
        if problem:
            issues.append(problem)
    if height_attr is not None:
        problem = _check_length(height_attr, "height")
        if problem:
            issues.append(problem)
    viewbox_attr = root.attrib.get("viewBox")
    if viewbox_attr is not None:
        problem = _check_viewbox(viewbox_attr)
        if problem:
            issues.append(problem)

    ids: dict[str, int] = {}
    references: list[tuple[str, str]] = []
    drawable_count = 0
    path_index = 0

    for element in root.iter():
        tag = _local_name(element.tag)
        if tag in _UNSAFE_TAGS:
            issues.append(f"unsafe element <{tag}> is not allowed in generated SVG")
        if tag in _DRAWABLE:
            drawable_count += 1
        if tag == "path":
            path_index += 1
            d = element.attrib.get("d")
            if d is not None:
                problem = check_path_data(d)
                if problem:
                    issues.append(f"path #{path_index}: {problem}")

        for raw_name, value in element.attrib.items():
            name = _local_name(raw_name)
            if name.lower().startswith("on"):
                issues.append(f"unsafe event handler attribute '{name}' on <{tag}>")
            if name == "id":
                if value in ids:
                    issues.append(f"duplicate id '{value}'")
                ids[value] = ids.get(value, 0) + 1
            if name == "href":
                href = value.strip()
                if href.startswith("#"):
                    references.append((href[1:], f"<{tag}> href"))
                elif href.lower().startswith("javascript:"):
                    issues.append(f"unsafe javascript: link in <{tag}>")
                elif not href.lower().startswith("data:"):
                    issues.append(f"<{tag}> references external resource: {href[:80]}")
            for url_match in _URL_FUNC.finditer(value):
                target = url_match.group(2).strip()
                if target.startswith("#"):
                    references.append((target[1:], f"<{tag}> {name}"))
                elif target:
                    issues.append(f"<{tag}> {name} references external url: {target[:80]}")

            if name in _GEOMETRY_ATTRS and _NONFINITE.search(value):
                issues.append(f"<{tag}> {name} is not finite: {value!r}")
            if name == "points":
                numbers = _parse_numbers(value)
                if numbers is None or len(numbers) < 2 or len(numbers) % 2:
                    issues.append(f"<{tag}> has invalid points data")
            if name == "transform":
                problem = _check_transform(value)
                if problem:
                    issues.append(f"<{tag}>: {problem}")

    for ref_id, context in references:
        if ref_id not in ids:
            issues.append(f"{context} references missing id '#{ref_id}'")
    if drawable_count == 0:
        issues.append("SVG contains no drawable elements")
    return issues
