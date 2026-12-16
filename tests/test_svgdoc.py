from __future__ import annotations

import pytest

from image_to_svg.svgdoc import SvgDocument, crop_to_content, extract, write_svg

VALID = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="128" height="64" viewBox="0 0 128 64">'
    '<rect width="128" height="64" fill="#fff"/>'
    '<path d="M0 0h10v10z"/>'
    "</svg>"
)


def test_extract_clean_document_reports_metadata():
    doc = extract(VALID)
    assert doc.valid
    assert doc.error is None
    assert doc.truncated is False
    assert doc.wrapped is False
    assert doc.text == VALID
    assert doc.width == "128"
    assert doc.height == "64"
    assert doc.viewbox == "0 0 128 64"
    assert doc.elements == 3
    assert doc.paths == 1
    assert doc.byte_size == len(VALID.encode("utf-8"))


def test_extract_strips_fences_and_prose():
    raw = "Sure, here is the SVG:\n```svg\n" + VALID + "\n```\nHope this helps."
    doc = extract(raw)
    assert doc.valid
    assert doc.wrapped is True
    assert doc.text == VALID


def test_extract_prefers_outer_svg_over_nested():
    nested = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
        '<svg width="5" height="5"><rect width="5" height="5"/></svg>'
        "</svg>"
    )
    doc = extract("prefix " + nested + " suffix")
    assert doc.valid
    assert doc.text == nested
    assert doc.wrapped is True


def test_extract_multiple_top_level_svgs_uses_first_valid():
    raw = VALID + "\n" + VALID.replace("128", "32")
    doc = extract(raw)
    assert doc.valid
    assert doc.text == VALID
    assert doc.wrapped is True


def test_extract_truncated_document():
    raw = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0'
    doc = extract(raw)
    assert doc.valid is False
    assert doc.truncated is True
    assert doc.error is not None
    assert "truncated" in doc.error
    assert doc.text == raw


def test_extract_missing_svg_marker():
    doc = extract("  just some text  ")
    assert doc.valid is False
    assert doc.error == "model output contains no <svg> element"
    assert doc.text == "just some text"
    assert doc.wrapped is True


def test_extract_invalid_xml_reports_parse_error():
    raw = '<svg xmlns="http://www.w3.org/2000/svg"><rect></svg>'
    doc = extract(raw)
    assert doc.valid is False
    assert doc.error is not None
    assert doc.error.startswith("invalid XML:")
    assert doc.text == raw


def test_write_svg_atomic_and_overwrite_rules(tmp_path):
    target = tmp_path / "out.svg"
    doc = extract(VALID)
    write_svg(target, doc)
    assert target.read_text(encoding="utf-8") == VALID + "\n"

    with pytest.raises(FileExistsError):
        write_svg(target, doc)

    updated = SvgDocument(text="<svg/>", valid=True)
    write_svg(target, updated, force=True)
    assert target.read_text(encoding="utf-8") == "<svg/>\n"
    assert list(tmp_path.iterdir()) == [target]


def test_write_svg_missing_parent_raises_oserror(tmp_path):
    target = tmp_path / "missing" / "out.svg"
    with pytest.raises(OSError):
        write_svg(target, extract(VALID))


SQUARE = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'
    '<rect width="1024" height="1024" fill="#fff"/>'
    '<path d="M0 0h10v10z"/>'
    "</svg>"
)


def test_crop_to_content_crops_landscape_padding():
    doc = extract(SQUARE)
    cropped = crop_to_content(doc, (0.0, 0.25, 1.0, 0.75))
    assert cropped.valid
    assert cropped.width == "1024"
    assert cropped.height == "512"
    assert cropped.viewbox == "0 256 1024 512"
    assert 'width="1024"' in cropped.text
    assert 'height="512"' in cropped.text
    assert 'viewBox="0 256 1024 512"' in cropped.text
    assert 'xmlns="http://www.w3.org/2000/svg"' in cropped.text
    assert '<path d="M0 0h10v10z"/>' in cropped.text
    assert cropped.elements == doc.elements


def test_crop_to_content_crops_portrait_padding():
    doc = extract(SQUARE)
    cropped = crop_to_content(doc, (0.25, 0.0, 0.75, 1.0))
    assert cropped.width == "512"
    assert cropped.height == "1024"
    assert cropped.viewbox == "256 0 512 1024"


def test_crop_to_content_noop_for_full_box_and_invalid():
    doc = extract(SQUARE)
    assert crop_to_content(doc, (0.0, 0.0, 1.0, 1.0)).text == doc.text
    broken = extract("<svg><rect></svg>")
    assert crop_to_content(broken, (0.0, 0.25, 1.0, 0.75)).text == broken.text
    assert crop_to_content(doc, (0.5, 0.0, 0.5, 1.0)).text == doc.text


def test_crop_to_content_adds_viewbox_when_missing():
    raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024">'
        '<rect width="1024" height="1024" fill="#fff"/></svg>'
    )
    cropped = crop_to_content(extract(raw), (0.0, 0.25, 1.0, 0.75))
    assert cropped.viewbox == "0 256 1024 512"
    assert cropped.width == "1024"
    assert cropped.height == "512"


def test_crop_to_content_respects_viewbox_origin_and_scale():
    raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" '
        'viewBox="10 20 200 100"><rect x="10" y="20" width="200" height="100"/></svg>'
    )
    cropped = crop_to_content(extract(raw), (0.25, 0.0, 0.75, 1.0))
    assert cropped.viewbox == "60 20 100 100"
    assert cropped.width == "100"
    assert cropped.height == "100"


def test_crop_to_content_ignores_unparseable_geometry():
    doc = extract(SQUARE)
    fake = SvgDocument(text="<svg width='100%' height='100%'><rect/></svg>", valid=True,
                       width="100%", height="100%")
    assert crop_to_content(fake, (0.0, 0.25, 1.0, 0.75)).text == fake.text
    assert crop_to_content(doc, (0.0, 0.25, 0.0, 0.75)).text == doc.text
