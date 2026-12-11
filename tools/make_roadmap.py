"""Draw docs/roadmap/cutaway.svg: icecore's floors as a building with the wall taken off.

Run: python tools/make_roadmap.py
Standard library only. To change a floor's state, edit FLOORS below and run it again; docs/roadmap/ROADMAP.md says
what each state is based on (file and line).
"""
import os
from xml.sax.saxutils import escape

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "roadmap", "cutaway.svg")

# bottom to top: (number, name, analogy, state, next)
# state: "built" (icecore shows it), "part" (some of it is shown), "none" (nothing yet)
FLOORS = [
    (0, "The machine", "the ground the building stands on", "built", False),
    (1, "The file", "a warehouse of packed boxes", "built", False),
    (2, "Loading and placement", "which boxes go on the desk, which stay in the cellar", "built", False),
    (3, "Prompt and chat template", "the envelope your letter goes in", "built", False),
    (4, "Tokenizer", "cutting the letter into numbered bricks", "built", False),
    (5, "The model", "the factory floor", "built", False),
    (6, "KV cache and context", "the notepad of everything said so far", "built", False),
    (7, "Next word and sampling", "the dice roll at the end of the line", "built", False),
    (8, "Runtime and serving", "the shop counter", "built", False),
    (9, "Apps on top: RAG, tools, agents", "helpers who can look things up and use tools", "built", False),
    (10, "Changing a model: fine-tune, LoRA", "the renovation crew", "built", False),
    (11, "Evals", "the building inspector", "built", False),
]

STATE = {
    "built": ("shown in icecore", "#1f7a6d", "#ffffff", "#d7efe9"),
    "part": ("partly shown", "#b7791f", "#ffffff", "#fbf0dc"),
    "none": ("not started", "#6b7280", "#ffffff", "#f3f4f6"),
}

W, FH, GAP, TOP, LEFT, BW = 1000, 50, 6, 120, 70, 700


def floor_y(i):
    return TOP + (len(FLOORS) - 1 - i) * (FH + GAP)


def main():
    h = floor_y(0) + FH + 130
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" '
         'font-family="Segoe UI, Helvetica, Arial, sans-serif" role="img" '
         'aria-label="icecore as a building: twelve floors of local AI, from the machine at the bottom to evals at the top">']
    o.append(f'<rect width="{W}" height="{h}" fill="#ffffff"/>')
    o.append('<text x="30" y="40" font-size="24" font-weight="700" fill="#111827">icecore: local AI with the wall taken off</text>')
    o.append('<text x="30" y="64" font-size="14" fill="#374151">One prompt climbs every floor. Each floor shows what happened to it there.'
             ' Read bottom to top.</text>')

    # roof
    rx0, rx1, ry = LEFT - 10, LEFT + BW + 10, TOP - 14
    o.append(f'<polygon points="{rx0},{ry} {(rx0 + rx1) // 2},{ry - 26} {rx1},{ry}" fill="#e5e7eb" stroke="#9ca3af"/>')
    o.append(f'<text x="{(rx0 + rx1) // 2}" y="{ry - 4}" text-anchor="middle" font-size="12" fill="#374151">'
             'is it any good?</text>')

    for n, name, analogy, state, nxt in FLOORS:
        y = floor_y(n)
        label, stroke, ink, fill = STATE[state]
        dash = ' stroke-dasharray="6 4"' if state == "none" else ""
        o.append(f'<rect x="{LEFT}" y="{y}" width="{BW}" height="{FH}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>')
        if state == "part":  # half filled: the left half is solid
            o.append(f'<rect x="{LEFT + 2}" y="{y + 2}" width="10" height="{FH - 4}" fill="{stroke}"/>')
        elif state == "built":
            o.append(f'<rect x="{LEFT + 2}" y="{y + 2}" width="22" height="{FH - 4}" fill="{stroke}"/>')
        o.append(f'<text x="{LEFT - 14}" y="{y + 31}" text-anchor="end" font-size="18" font-weight="700" fill="#111827">{n}</text>')
        o.append(f'<text x="{LEFT + 36}" y="{y + 22}" font-size="16" font-weight="600" fill="#111827">{escape(name)}</text>')
        o.append(f'<text x="{LEFT + 36}" y="{y + 40}" font-size="12.5" fill="#4b5563" font-style="italic">{escape(analogy)}</text>')
        px = LEFT + BW - 150
        o.append(f'<rect x="{px}" y="{y + 14}" width="136" height="22" rx="11" fill="{stroke}"/>')
        o.append(f'<text x="{px + 68}" y="{y + 29}" text-anchor="middle" font-size="12" fill="{ink}">{label}</text>')
        if nxt:
            o.append(f'<text x="{LEFT + BW + 20}" y="{y + 31}" font-size="14" font-weight="700" fill="#b91c1c">&#9664; build next</text>')

    # the trace: one prompt, a red line through every floor
    tx = LEFT + BW - 200
    o.append(f'<line x1="{tx}" y1="{floor_y(0) + FH + 30}" x2="{tx}" y2="{TOP - 4}" stroke="#dc2626" stroke-width="3"/>')
    o.append(f'<polygon points="{tx - 7},{TOP + 4} {tx},{TOP - 8} {tx + 7},{TOP + 4}" fill="#dc2626"/>')
    for n, *_ in FLOORS:
        o.append(f'<circle cx="{tx}" cy="{floor_y(n) + FH // 2}" r="5" fill="#dc2626"/>')
    o.append(f'<text x="{tx + 10}" y="{floor_y(0) + FH + 30}" font-size="13" fill="#dc2626" font-weight="600">one prompt\'s trace</text>')

    # ground and legend
    gy = floor_y(0) + FH + 8
    o.append(f'<line x1="{LEFT - 40}" y1="{gy}" x2="{LEFT + BW + 40}" y2="{gy}" stroke="#374151" stroke-width="3"/>')
    ly = gy + 52
    x = LEFT
    for key in ("built", "part", "none"):
        label, stroke, _ink, fill = STATE[key]
        dash = ' stroke-dasharray="6 4"' if key == "none" else ""
        o.append(f'<rect x="{x}" y="{ly - 14}" width="36" height="18" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>')
        o.append(f'<text x="{x + 44}" y="{ly}" font-size="13" fill="#111827">{label}</text>')
        x += 190
    o.append(f'<text x="{LEFT}" y="{ly + 28}" font-size="12.5" fill="#4b5563">State checked against the code on 9 Dec 2026: see ROADMAP.md</text>')
    o.append("</svg>")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(o) + "\n")
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
