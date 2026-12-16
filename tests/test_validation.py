from __future__ import annotations

from image_to_svg.svgdoc import extract
from image_to_svg.validation import check_path_data, validate_svg


def _path_error(d: str) -> str:
    error = check_path_data(d)
    assert error is not None
    return error


def _doc(body: str, *, width: int = 64, height: int = 64):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">{body}</svg>'
    )
    return extract(svg)


def test_valid_document_with_gradient_and_paths_has_no_issues():
    doc = _doc(
        '<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#000"/>'
        "</linearGradient></defs>"
        '<rect width="64" height="64" fill="url(#g)"/>'
        '<path d="M0 0h10v10z" transform="translate(1, 2) rotate(45)"/>'
        '<path d="M784 514A272 272 0 1 1 240 514 272 272 0 1 1 784 514Z"/>'
    )
    assert validate_svg(doc) == []


def test_path_parser_accepts_common_syntax():
    assert check_path_data("") is None
    assert check_path_data("M0 0 L10 10") is None
    assert check_path_data("m0 0 10 10") is None
    assert check_path_data("M0,0L10-10") is None
    assert check_path_data("M0 0 C 1 2 3 4 5 6 S 7 8 9 10") is None
    assert check_path_data("M0 0 a10 10 0 0110 10") is None
    assert check_path_data("M0 0 H10 V10 Q1 2 3 4 T5 6 Z") is None


def test_path_parser_rejects_malformed_data():
    assert "invalid path command" in _path_error("M0 0 X 5 5")
    assert "expected path command" in _path_error("0 0 L10 10")
    assert "expected number" in _path_error("M0 0 L5")
    assert "invalid arc flag" in _path_error("M0 0 A10 10 0 2 0 5 5")
    assert "unexpected data after Z" in _path_error("M0 0 Z 5")
    assert "non-finite" in _path_error("M0 0 L 1e999 10")


def test_invalid_path_reports_element_issue():
    issues = validate_svg(_doc('<rect width="64" height="64"/><path d="M0 0 X 5 5"/>'))
    assert any("path #1" in issue and "invalid path command" in issue for issue in issues)


def test_transform_validation():
    assert validate_svg(_doc('<rect width="64" height="64" transform="translate(1) scale(2, 3)"/>')) == []
    unknown = validate_svg(_doc('<rect width="64" height="64" transform="bogus(1)"/>'))
    assert any("unknown transform 'bogus'" in issue for issue in unknown)
    wrong_args = validate_svg(_doc('<rect width="64" height="64" transform="scale(1, 2, 3)"/>'))
    assert any("transform scale() expects" in issue for issue in wrong_args)
    malformed = validate_svg(_doc('<rect width="64" height="64" transform="translate("/>'))
    assert any("invalid transform syntax" in issue for issue in malformed)
    nonfinite = validate_svg(_doc('<rect width="64" height="64" transform="translate(NaN)"/>'))
    assert any("invalid numbers in transform" in issue for issue in nonfinite)


def test_root_dimension_and_viewbox_validation():
    def svg_with(attrs: str):
        return extract(f'<svg xmlns="http://www.w3.org/2000/svg" {attrs}><rect width="1" height="1"/></svg>')

    assert any("width must be positive" in i for i in validate_svg(svg_with('width="0" height="10"')))
    assert any("invalid height value" in i for i in validate_svg(svg_with('width="10" height="huge"')))
    assert any("viewBox must have 4 numbers" in i for i in validate_svg(svg_with('viewBox="0 0 10"')))
    assert any(
        "viewBox contains non-finite" in i
        for i in validate_svg(svg_with('viewBox="0 0 nan 10"'))
    )
    assert any(
        "viewBox width and height must be positive" in i
        for i in validate_svg(svg_with('viewBox="0 0 10 0"'))
    )


def test_geometry_and_points_validation():
    issues = validate_svg(
        _doc('<rect x="NaN" width="64" height="64"/><polygon points="1 2 3"/>')
    )
    assert any("x is not finite" in issue for issue in issues)
    assert any("invalid points data" in issue for issue in issues)


def test_references_duplicates_and_external_resources():
    issues = validate_svg(
        _doc(
            '<rect id="dup" width="10" height="10"/>'
            '<rect id="dup" width="10" height="10"/>'
            '<rect width="10" height="10" fill="url(#missing)"/>'
            '<rect width="10" height="10" style="fill: url(#missing-style)"/>'
            '<use href="#nope"/>'
            '<image href="https://example.com/a.png" width="1" height="1"/>'
        )
    )
    assert any("duplicate id 'dup'" in issue for issue in issues)
    assert any("references missing id '#missing'" in issue for issue in issues)
    assert any("references missing id '#missing-style'" in issue for issue in issues)
    assert any("references missing id '#nope'" in issue for issue in issues)
    assert any("references external resource: https://example.com/a.png" in issue for issue in issues)


def test_unsafe_content_is_flagged():
    issues = validate_svg(
        _doc(
            '<rect width="10" height="10" onclick="alert(1)"/>'
            '<script>alert(1)</script>'
            '<a href="javascript:alert(1)"><text>x</text></a>'
            '<foreignObject width="1" height="1"></foreignObject>'
        )
    )
    assert any("unsafe element <script>" in issue for issue in issues)
    assert any("unsafe element <foreignObject>" in issue for issue in issues)
    assert any("unsafe event handler attribute 'onclick'" in issue for issue in issues)
    assert any("unsafe javascript: link" in issue for issue in issues)


def test_empty_svg_reports_no_drawables_and_invalid_docs_skip():
    issues = validate_svg(_doc("<defs></defs>"))
    assert "SVG contains no drawable elements" in issues
    assert validate_svg(extract("<svg><rect></svg>")) == []


def test_label_based_path_document_is_flagged():
    doc = extract(
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
        '<rect width="64" height="64" fill="red"/><path d="M0 0 L bad"/></svg>'
    )
    issues = validate_svg(doc)
    assert any("expected number for L" in issue for issue in issues)
