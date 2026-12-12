"""icecore's own font and icon are in the built page and next to the helper (tools/make_font.py, make_icons.py)."""
import os
import struct

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


PAGE = os.path.join(ROOT, "web", "dist", "index.html")


@pytest.mark.skipif(not os.path.isfile(PAGE), reason="pages not built (python tools/build.py)")
def test_page_embeds_the_font_and_the_tab_icon():
    with open(PAGE, encoding="utf-8") as fh:
        page = fh.read()
    assert 'font-family: "Icecore Facet"' in page and "url(data:font/woff2;base64," in page
    assert 'rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,' in page
    assert "url(fonts/" not in page, "the page must not load the font from a file (it has to work as one file)"


def test_font_files_are_real():
    with open(os.path.join(ROOT, "web", "src", "fonts", "icecore-facet.woff2"), "rb") as fh:
        assert fh.read(4) == b"wOF2"
    with open(os.path.join(ROOT, "web", "src", "fonts", "icecore-facet.ttf"), "rb") as fh:
        assert fh.read(4) == b"\x00\x01\x00\x00"


def test_shortcut_icons():
    icons = os.path.join(ROOT, "helper", "icecore", "icons")
    with open(os.path.join(icons, "icecore.ico"), "rb") as fh:
        reserved, kind, count = struct.unpack("<HHH", fh.read(6))
        sizes = sorted((struct.unpack("<B", fh.read(16)[:1])[0] or 256) for _ in range(count))
    assert (reserved, kind) == (0, 1) and sizes == [16, 24, 32, 48, 64, 128, 256]
    with open(os.path.join(icons, "icecore.png"), "rb") as fh:
        head = fh.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", head[16:24]) == (256, 256)
