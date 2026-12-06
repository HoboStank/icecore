"""Build icecore's own font, "Icecore Facet", from the drawings in this file.

    uv run --with fonttools --with skia-pathops --with brotli python tools/make_font.py

Writes web/src/fonts/icecore-facet.woff2 (the pages embed it) and icecore-facet.ttf (for anyone who wants to install
it). Both are committed, so building icecore never needs this script; it is here so the font can be read, changed
and rebuilt from source. The font is MIT, like the rest of icecore.

How it is drawn: every glyph is a few centre lines on a grid. Each line is swept with an eight-sided nib whose flats
line up with the axes, so straight strokes have flat ends and every 45 degree corner becomes a clean cut facet, like
chipped ice. There are no curves anywhere: a round letter is a box with its corners cut off. The swept shapes are
merged into clean outlines (skia-pathops), so nothing overlaps.
"""
import math
import os

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.roundingPen import RoundingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
import pathops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web", "src", "fonts")
FAMILY = "Icecore Facet"
VERSION = "1.000"

UPM = 1000
S = 92                 # stroke width (flat to flat)
R = S / 2
SB = 46                # space either side of the ink
H = 608                # cap height, measured on the centre lines (ink is H + S = 700)
X = 428                # x-height on the centre lines (ink 520)
ASC = 648              # ascender on the centre lines (ink 740)
DSC = -200 + R         # descender centre line (ink reaches -200)
DOT = 1.18             # dots are a little bigger than the stroke


# ---------------------------------------------------------------- shape helpers (centre lines)
def box(x0, y0, x1, y1, c):
    """A closed box with its four corners cut at 45 degrees."""
    return [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1), (x0 + c, y1), (x0, y1 - c),
            (x0, y0 + c), (x0 + c, y0)]


def dot(x, y):
    return ("dot", x, y)


def glyphs():
    """name -> (unicode or None, centre-line width, [strokes]); a stroke is a list of points or a dot."""
    g = {}
    c = 128                                  # capital corner cut
    m = round(H * .52)                       # capital middle

    def cap(ch, w, *strokes):
        g[ch] = (ord(ch), w, list(strokes))

    cap("A", 420, [(0, 0), (0, H - c), (c, H), (420 - c, H), (420, H - c), (420, 0)], [(0, round(H * .42)), (420, round(H * .42))])
    cap("B", 410, [(0, 0), (0, H), (370 - 104, H), (370, H - 104), (370, m + 104), (370 - 104, m), (0, m)],
        [(0, m), (410 - c, m), (410, m - c), (410, c), (410 - c, 0), (0, 0)])
    cap("C", 400, [(400, H), (c, H), (0, H - c), (0, c), (c, 0), (400, 0)])
    cap("D", 430, [(0, 0), (0, H), (430 - c, H), (430, H - c), (430, c), (430 - c, 0), (0, 0)])
    cap("E", 370, [(370, H), (0, H), (0, 0), (370, 0)], [(0, m), (300, m)])
    cap("F", 360, [(360, H), (0, H), (0, 0)], [(0, m), (300, m)])
    cap("G", 420, [(420, H), (c, H), (0, H - c), (0, c), (c, 0), (420, 0), (420, round(H * .44)), (230, round(H * .44))])
    cap("H", 420, [(0, 0), (0, H)], [(420, 0), (420, H)], [(0, m), (420, m)])
    cap("I", 0, [(0, 0), (0, H)])
    cap("J", 360, [(360, H), (360, c), (360 - c, 0), (c, 0), (0, c), (0, 150)])
    k = 410
    cap("K", k, [(0, 0), (0, H)], [(k, H), (0, round(H * .38))], [(round(k * .38), round(H * .38 + .38 * .62 * H)), (k, 0)])
    cap("L", 360, [(0, H), (0, 0), (360, 0)])
    cap("M", 500, [(0, 0), (0, H), (250, round(H * .42)), (500, H), (500, 0)])
    cap("N", 420, [(0, 0), (0, H), (420, 0), (420, H)])
    cap("O", 450, box(0, 0, 450, H, c))
    pm = round(H * .44)
    cap("P", 400, [(0, 0), (0, H), (400 - 110, H), (400, H - 110), (400, pm + 110), (400 - 110, pm), (0, pm)])
    cap("Q", 450, box(0, 0, 450, H, c), [(290, 150), (450 + 40, -60)])
    cap("R", 400, [(0, 0), (0, H), (400 - 110, H), (400, H - 110), (400, pm + 110), (400 - 110, pm), (0, pm)],
        [(190, pm), (400, 0)])
    sm = round(H * .53)
    cap("S", 400, [(400, H), (c, H), (0, H - c), (0, sm + 112), (112, sm), (400 - 112, sm), (400, sm - 112), (400, c),
                   (400 - c, 0), (0, 0)])
    cap("T", 420, [(0, H), (420, H)], [(210, H), (210, 0)])
    cap("U", 420, [(0, H), (0, c), (c, 0), (420 - c, 0), (420, c), (420, H)])
    cap("V", 440, [(0, H), (220, 0), (440, H)])
    cap("W", 640, [(0, H), (150, 0), (320, round(H * .62)), (490, 0), (640, H)])
    cap("X", 420, [(0, H), (420, 0)], [(0, 0), (420, H)])
    ym = round(H * .46)
    cap("Y", 440, [(0, H), (220, ym), (440, H)], [(220, ym), (220, 0)])
    cap("Z", 400, [(0, H), (400, H), (0, 0), (400, 0)])

    # ---- lowercase
    c = 100
    xm = round(X * .5)

    def low(ch, w, *strokes):
        g[ch] = (ord(ch), w, list(strokes))

    bowl_r = lambda w: [(0, X), (w - c, X), (w, X - c), (w, c), (w - c, 0), (0, 0)]      # opens to the left
    bowl_l = lambda w: [(w, X), (c, X), (0, X - c), (0, c), (c, 0), (w, 0)]              # opens to the right
    low("a", 340, bowl_l(340), [(340, X), (340, 0)])
    low("b", 340, [(0, ASC), (0, 0)], bowl_r(340))
    low("c", 320, bowl_l(320))
    low("d", 340, [(340, ASC), (340, 0)], bowl_l(340))
    low("e", 340, [(0, xm), (340, xm), (340, X - c), (340 - c, X), (c, X), (0, X - c), (0, c), (c, 0), (330, 0)])
    low("f", 250, [(250, ASC), (70 + 92, ASC), (70, ASC - 92), (70, 0)], [(0, X), (230, X)])
    low("g", 340, bowl_l(340), [(340, X), (340, DSC + c), (340 - c, DSC), (20, DSC)])
    low("h", 330, [(0, ASC), (0, 0)], [(0, X), (330 - c, X), (330, X - c), (330, 0)])
    low("i", 0, [(0, 0), (0, X)], dot(0, X + 150))
    low("j", 110, [(110, X), (110, DSC + 90), (20, DSC), (0, DSC)], dot(110, X + 150))
    kk = 330
    low("k", kk, [(0, ASC), (0, 0)], [(kk, X), (0, round(X * .36))], [(round(kk * .4), round(X * .36 + .4 * .64 * X)), (kk, 0)])
    low("l", 0, [(0, ASC), (0, 0)])
    low("m", 540, [(0, X), (0, 0)], [(0, X), (270 - 80, X), (270, X - 80), (270, 0)],
        [(270, X - 80), (270 + 80, X), (540 - 80, X), (540, X - 80), (540, 0)])
    low("n", 330, [(0, X), (0, 0)], [(0, X), (330 - c, X), (330, X - c), (330, 0)])
    low("o", 350, box(0, 0, 350, X, c))
    low("p", 340, [(0, X), (0, DSC)], bowl_r(340))
    low("q", 340, [(340, X), (340, DSC)], bowl_l(340))
    low("r", 230, [(0, X), (0, 0)], [(0, X - 20), (230 - 80, X), (230, X)])
    low("s", 320, [(320, X), (90, X), (0, X - 90), (0, xm + 80), (80, xm), (320 - 80, xm), (320, xm - 80), (320, 90),
                   (320 - 90, 0), (0, 0)])
    low("t", 240, [(70, ASC - 70), (70, 90), (160, 0), (240, 0)], [(0, X), (230, X)])
    low("u", 330, [(0, X), (0, c), (c, 0), (330, 0)], [(330, X), (330, 0)])
    low("v", 360, [(0, X), (180, 0), (360, X)])
    low("w", 560, [(0, X), (130, 0), (280, round(X * .66)), (430, 0), (560, X)])
    low("x", 340, [(0, X), (340, 0)], [(0, 0), (340, X)])
    low("y", 330, [(0, X), (0, c), (c, 0), (330, 0)], [(330, X), (330, DSC + c), (330 - c, DSC), (10, DSC)])
    low("z", 320, [(0, X), (320, X), (0, 0), (320, 0)])

    # ---- figures (same height as capitals)
    c = 118
    w = 380

    def fig(ch, *strokes, width=w):
        g[ch] = (ord(ch), width, list(strokes))

    fig("0", box(0, 0, w, H, c), [(110, 190), (w - 110, H - 190)])
    fig("1", [(40, H - 150), (190, H), (190, 0)], [(30, 0), (350, 0)], width=w)
    fig("2", [(0, H - c), (c, H), (w - c, H), (w, H - c), (w, round(H * .56)), (0, 0), (w, 0)])
    tm = round(H * .53)
    fig("3", [(0, H), (w - c, H), (w, H - c), (w, tm + 100), (w - 100, tm), (110, tm)],
        [(w - 100, tm), (w, tm - 100), (w, c), (w - c, 0), (0, 0)])
    fig("4", [(285, 0), (285, H), (0, round(H * .3)), (w, round(H * .3))])
    fm = round(H * .56)
    fig("5", [(w, H), (0, H), (0, fm), (w - 110, fm), (w, fm - 110), (w, c), (w - c, 0), (0, 0)])
    fig("6", [(w - 30, H), (c, H), (0, H - c), (0, c), (c, 0), (w - c, 0), (w, c), (w, fm - 110), (w - 110, fm), (0, fm)])
    fig("7", [(0, H), (w, H), (120, 0)])
    em = round(H * .54)
    fig("8", box(24, em, w - 24, H, 100), box(0, 0, w, em, c))
    nm = round(H * .44)
    fig("9", [(30, 0), (w - c, 0), (w, c), (w, H - c), (w - c, H), (c, H), (0, H - c), (0, nm + 110), (110, nm), (w, nm)])

    # ---- punctuation
    def sym(name, uni, width, *strokes):
        g[name] = (uni, width, list(strokes))

    dy = round(R * DOT) - R                  # a dot's centre, so its ink sits on the baseline
    sym("period", ord("."), 0, dot(0, dy))
    sym("comma", ord(","), 40, [(40, dy + 10), (0, -130)])
    sym("colon", ord(":"), 0, dot(0, dy), dot(0, X - dy))
    sym("semicolon", ord(";"), 40, dot(40, X - dy), [(40, dy + 10), (0, -130)])
    sym("exclam", ord("!"), 0, [(0, H), (0, 190)], dot(0, dy))
    q = 340
    sym("question", ord("?"), q, [(0, H - 110), (110, H), (q - 110, H), (q, H - 110), (q, round(H * .62)),
                                  (q - 100, round(H * .5)), (170, round(H * .5)), (170, 190)], dot(170, dy))
    sym("quotesingle", ord("'"), 0, [(0, H + 20), (0, H - 170)])
    sym("quotedbl", ord('"'), 140, [(0, H + 20), (0, H - 170)], [(140, H + 20), (140, H - 170)])
    sym("quoteright", 0x2019, 40, [(40, H + 20), (0, H - 170)])
    sym("hyphen", ord("-"), 230, [(0, 260), (230, 260)])
    sym("endash", 0x2013, 420, [(0, 260), (420, 260)])
    sym("parenleft", ord("("), 110, [(110, ASC + 40), (0, ASC - 110), (0, DSC + 110), (110, DSC - 30)])
    sym("parenright", ord(")"), 110, [(0, ASC + 40), (110, ASC - 110), (110, DSC + 110), (0, DSC - 30)])
    sym("slash", ord("/"), 330, [(0, DSC + 40), (330, ASC)])
    sym("plus", ord("+"), 380, [(0, 270), (380, 270)], [(190, 80), (190, 460)])
    sym("equal", ord("="), 380, [(0, 180), (380, 180)], [(0, 360), (380, 360)])
    sym("less", ord("<"), 340, [(340, 470), (0, 270), (340, 70)])
    sym("greater", ord(">"), 340, [(0, 470), (340, 270), (0, 70)])
    sym("underscore", ord("_"), 420, [(0, -110), (420, -110)])
    sym("bar", ord("|"), 0, [(0, ASC + 40), (0, DSC)])
    sym("percent", ord("%"), 520, box(0, H - 230, 160, H, 50), box(360, 0, 520, 230, 50), [(10, 0), (510, H)])
    sym("ampersand", ord("&"), 460, [(460, 0), (100, H - 250), (100, H - 70), (170, H), (290, H), (360, H - 70),
                                     (360, H - 190), (0, 230), (0, 90), (90, 0), (260, 0), (460, 250)])
    sym("numbersign", ord("#"), 440, [(130, 0), (170, H)], [(290, 0), (330, H)], [(10, 210), (440, 210)], [(0, 410), (430, 410)])
    sym("asterisk", ord("*"), 300, [(150, H), (150, H - 300)], [(10, H - 80), (290, H - 220)], [(10, H - 220), (290, H - 80)])
    sym("bracketleft", ord("["), 130, [(130, ASC + 40), (0, ASC + 40), (0, DSC - 30), (130, DSC - 30)])
    sym("bracketright", ord("]"), 130, [(0, ASC + 40), (130, ASC + 40), (130, DSC - 30), (0, DSC - 30)])
    sym("at", ord("@"), 560, [(560 - 110, 0), (110, 0), (0, 110), (0, H - 110), (110, H), (560 - 110, H), (560, H - 110),
                              (560, 190)] + [(560, 190), (480, 140)], box(170, 140, 400, 440, 70))
    sym("multiply", 0xD7, 320, [(0, 110), (320, 430)], [(0, 430), (320, 110)])
    sym("arrowright", 0x2192, 520, [(0, 270), (510, 270)], [(330, 450), (510, 270), (330, 90)])
    sym("middot", 0xB7, 0, dot(0, 270))
    return g


# ---------------------------------------------------------------- strokes to outlines
def nib(x, y, scale=1.0):
    """The eight-sided nib: flats on the axes, so 45 degree corners line up with its faces."""
    rad = R * scale / math.cos(math.pi / 8)
    return [(x + rad * math.cos(math.pi / 8 + k * math.pi / 4), y + rad * math.sin(math.pi / 8 + k * math.pi / 4))
            for k in range(8)]


def hull(points):
    """Convex hull, counter-clockwise (monotone chain)."""
    pts = sorted(set((round(x, 3), round(y, 3)) for x, y in points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def outline(strokes, dx, dy):
    path = pathops.Path()
    pen = path.getPen()
    shapes = []
    for st in strokes:
        if isinstance(st, tuple) and st[0] == "dot":
            shapes.append(hull(nib(st[1] + dx, st[2] + dy, DOT)))
            continue
        pts = [(x + dx, y + dy) for x, y in st]
        if len(pts) == 1:
            shapes.append(hull(nib(*pts[0])))
        for a, b in zip(pts, pts[1:]):
            shapes.append(hull(nib(*a) + nib(*b)))
    for poly in shapes:
        pen.moveTo(poly[0])
        for p in poly[1:]:
            pen.lineTo(p)
        pen.closePath()
    path.simplify(fix_winding=True, clockwise=True)     # merge overlaps; TrueType wants clockwise outer contours
    return path


def build():
    order = [".notdef", "space"]
    cmap = {32: "space", 0xA0: "space"}
    glyf, hmtx = {}, {}

    def finish(name, path, advance):
        tt = TTGlyphPen(None)
        path.draw(RoundingPen(tt))
        glyf[name] = tt.glyph()
        hmtx[name] = (advance, round(path.bounds[0]) if name != "space" else 0)

    # .notdef: an empty box
    nd = pathops.Path()
    p = nd.getPen()
    for poly in ([(60, 0), (60, 700), (440, 700), (440, 0)], [(130, 70), (370, 70), (370, 630), (130, 630)]):
        p.moveTo(poly[0])
        for q in poly[1:]:
            p.lineTo(q)
        p.closePath()
    finish(".notdef", nd, 500)
    finish("space", pathops.Path(), 250)

    for name, (uni, width, strokes) in glyphs().items():
        xmin = min([pt[0] for st in strokes if not (isinstance(st, tuple) and st[0] == "dot") for pt in st] +
                   [st[1] for st in strokes if isinstance(st, tuple) and st[0] == "dot"])
        dx = SB + R - xmin
        path = outline(strokes, dx, R)
        finish(name, path, round(width + S + 2 * SB))
        order.append(name)
        if uni:
            cmap[uni] = name

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=900, descent=-260, lineGap=0)
    fb.setupNameTable({
        "familyName": FAMILY, "styleName": "SemiBold", "uniqueFontIdentifier": f"{FAMILY} SemiBold {VERSION}",
        "fullName": f"{FAMILY} SemiBold", "psName": "IcecoreFacet-SemiBold", "version": f"Version {VERSION}",
        "copyright": "Copyright (c) 2026 HoboStank", "licenseDescription": "MIT License",
        "designer": "HoboStank", "description": "icecore's own font: straight strokes, cut facets, no curves.",
    })
    fb.setupOS2(sTypoAscender=900, sTypoDescender=-260, sTypoLineGap=0, usWinAscent=960, usWinDescent=300,
                sxHeight=round(X + S), sCapHeight=round(H + S), usWeightClass=600, achVendID="ICEC",
                fsType=0, fsSelection=0x40)
    fb.setupPost()
    fb.setupHead(fontRevision=float(VERSION))
    os.makedirs(OUT, exist_ok=True)
    ttf = os.path.join(OUT, "icecore-facet.ttf")
    fb.font["head"].created = fb.font["head"].modified = 3881952000     # fixed date (1 Jan 2027), same bytes every build
    fb.font.recalcTimestamp = False
    fb.save(ttf)
    font = TTFont(ttf, recalcTimestamp=False)
    font.flavor = "woff2"
    font.save(os.path.join(OUT, "icecore-facet.woff2"))
    print(f"{FAMILY}: {len(order)} glyphs ->", ttf, os.path.getsize(ttf), "bytes; woff2",
          os.path.getsize(os.path.join(OUT, "icecore-facet.woff2")), "bytes")


if __name__ == "__main__":
    build()
