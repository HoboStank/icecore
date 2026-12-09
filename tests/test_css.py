"""style.css has no stray lines. A leftover "color: x; }" with no selector makes the browser throw away the NEXT
rule without a word (that is how the breadcrumbs lost their spacing), so the build checks every rule's selector.
And the top bar fits at every width."""
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS, PAGE = os.path.join(ROOT, "web", "src", "style.css"), os.path.join(ROOT, "web", "dist", "index.html")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from check_screens import audit, bar_faults, find_browser  # noqa: E402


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


@pytest.mark.skipif(not os.path.isfile(PAGE) or not find_browser(), reason="needs the built page and Chrome or Edge")
@pytest.mark.parametrize("wide", [False, True])
def test_the_top_bar_fits_at_every_width(wide):
    """981 to 1920, one by one, in the built page (auditBar in web/src/audit.js): "Start here" is never cut off. The bar
    stays on one line: at every width with Windows' own font, at the three usual sizes with a wider one."""
    with open(CSS, encoding="utf-8") as fh, open(PAGE, encoding="utf-8") as page:
        assert fh.read().split("*/")[-1] in page.read(), "web/dist/index.html is older than web/src: run python tools/build.py"
    res = audit(find_browser(), "file:///" + PAGE.replace("\\", "/").lstrip("/") + f"?bar=1{'&wide=1' * wide}#/model", (1366, 768))
    assert res, "the check did not finish"
    assert bar_faults(res, wide or sys.platform != "win32") == []
