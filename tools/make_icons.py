"""Build icecore's icon: an ice core (a cylinder drilled out of a glacier) with its layers glowing.

    uv run --with pillow python tools/make_icons.py

Writes helper/icecore/icons/icecore.ico (16 to 256 px, the Windows shortcut), icecore.png (256 px, the Linux
launcher) and web/src/favicon.svg (the browser tab). All three come from the one drawing below, and all are
committed, so building icecore never needs this script.
"""
import os

from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONS = os.path.join(ROOT, "helper", "icecore", "icons")

# The drawing, on a 256 grid
TILE = (8, 8, 248, 248, 56)                 # x0, y0, x1, y1, corner radius
BG_TOP, BG_BOTTOM = (0x16, 0x33, 0x4a), (0x0c, 0x19, 0x24)
CORE = (84, 30, 172, 226)                   # the cylinder (a capsule)
# the core's layers from top to bottom: (height share, colour); glow lines go between them
# pale new ice at the top, older and denser ice deeper down
LAYERS = [(.17, (0xb4, 0xe2, 0xf4)), (.21, (0x6e, 0xb4, 0xd9)), (.18, (0x45, 0x8c, 0xb8)), (.24, (0x2b, 0x67, 0x91)),
          (.20, (0x1b, 0x46, 0x68))]
GLOW = (0xa8, 0xec, 0xf7)
LINE = 8                                     # glow line thickness


def rows():
    """(y0, y1, colour) for each layer and each glow line, on the 256 grid."""
    x0, y0, x1, y1 = CORE
    out, y = [], y0
    span = y1 - y0
    for i, (share, col) in enumerate(LAYERS):
        h = share * span
        out.append((y, y + h, col))
        if i < len(LAYERS) - 1:
            out.append((y + h - LINE / 2, y + h + LINE / 2, GLOW))
        y += h
    return out


def draw(size):
    k = 8                                   # draw 8x bigger, then shrink, for smooth edges
    n = size * k
    s = n / 256
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    # tile with a top-to-bottom gradient
    grad = Image.new("RGBA", (1, n))
    for y in range(n):
        t = y / (n - 1)
        grad.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM)) + (255,))
    grad = grad.resize((n, n))
    mask = Image.new("L", (n, n), 0)
    x0, y0, x1, y1, r = TILE
    ImageDraw.Draw(mask).rounded_rectangle([x0 * s, y0 * s, x1 * s, y1 * s], r * s, fill=255)
    img.paste(grad, (0, 0), mask)
    # soft glow behind the core
    cx0, cy0, cx1, cy1 = CORE
    glow = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle([cx0 * s, cy0 * s, cx1 * s, cy1 * s], (cx1 - cx0) / 2 * s,
                                           fill=GLOW + (110,))
    glow = glow.filter(ImageFilter.GaussianBlur(14 * s))
    img = Image.alpha_composite(img, Image.composite(glow, Image.new("RGBA", (n, n)), mask))
    # the core and its layers, clipped to a capsule
    core = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(core)
    for ry0, ry1, col in rows():
        d.rectangle([cx0 * s, ry0 * s, cx1 * s, ry1 * s], fill=col + (255,))
    # a highlight down the left side, so it reads as a cylinder
    hl = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ImageDraw.Draw(hl).rectangle([(cx0 + 16) * s, cy0 * s, (cx0 + 24) * s, cy1 * s], fill=(255, 255, 255, 38))
    core = Image.alpha_composite(core, hl)
    cmask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(cmask).rounded_rectangle([cx0 * s, cy0 * s, cx1 * s, cy1 * s], (cx1 - cx0) / 2 * s, fill=255)
    img.paste(core, (0, 0), Image.composite(core.getchannel("A"), Image.new("L", (n, n), 0), cmask))
    return img.resize((size, size), Image.LANCZOS)


def svg():
    """The same drawing as a vector, for the browser tab."""
    x0, y0, x1, y1, r = TILE
    cx0, cy0, cx1, cy1 = CORE
    rr = (cx1 - cx0) / 2
    hexc = lambda c: "#%02x%02x%02x" % c
    bands = "".join(f'<rect x="{cx0}" y="{ry0:.1f}" width="{cx1 - cx0}" height="{ry1 - ry0:.1f}" fill="{hexc(col)}"/>'
                    for ry0, ry1, col in rows())
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
            f'<defs><linearGradient id="b" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{hexc(BG_TOP)}"/>'
            f'<stop offset="1" stop-color="{hexc(BG_BOTTOM)}"/></linearGradient>'
            f'<clipPath id="c"><rect x="{cx0}" y="{cy0}" width="{cx1 - cx0}" height="{cy1 - cy0}" rx="{rr}"/></clipPath></defs>'
            f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="{r}" fill="url(#b)"/>'
            f'<g clip-path="url(#c)">{bands}<rect x="{cx0 + 16}" y="{cy0}" width="8" height="{cy1 - cy0}" '
            f'fill="#fff" fill-opacity=".15"/></g></svg>\n')


def main():
    os.makedirs(ICONS, exist_ok=True)
    big = draw(256)
    big.save(os.path.join(ICONS, "icecore.png"), optimize=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [draw(n) for n in sizes]
    frames[-1].save(os.path.join(ICONS, "icecore.ico"), sizes=[(n, n) for n in sizes], append_images=frames[:-1])
    with open(os.path.join(ROOT, "web", "src", "favicon.svg"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(svg())
    print("wrote icecore.ico, icecore.png and favicon.svg")


if __name__ == "__main__":
    main()
