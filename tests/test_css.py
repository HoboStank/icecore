"""style.css has no stray lines. A leftover "color: x; }" with no selector makes the browser throw away the NEXT
rule without a word (that is how the breadcrumbs lost their spacing), so the build checks every rule's selector."""
import os
import re

CSS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "src", "style.css")


def test_every_rule_has_a_clean_selector():
    with open(CSS, encoding="utf-8") as fh:
        css = re.sub(r"/\*.*?\*/", "", fh.read(), flags=re.S)
    depth, start, bad = 0, 0, []
    for i, ch in enumerate(css):
        if ch == "{":
            if depth == 0:
                prelude = css[start:i].strip()
                if not prelude or ";" in prelude or "}" in prelude:
                    bad.append(f"line {css[:i].count(chr(10)) + 1}: {prelude[-60:]!r}")
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                bad.append(f"line {css[:i].count(chr(10)) + 1}: a closing brace with nothing open")
                depth = 0
            if depth == 0:
                start = i + 1
    assert depth == 0, "a rule is never closed"
    assert not bad, "broken CSS:\n" + "\n".join(bad)
