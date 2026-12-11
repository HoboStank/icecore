"""Add everyone who helped to CONTRIBUTORS.md: each person who opened an issue or had a pull request merged, and isn't
listed yet, gets one line. Run by .github/workflows/contributors.yml, which opens a pull request with the change.

    python tools/contributors.py --repo OWNER/NAME [--dry-run]

Reads the repository's issues and pull requests from GitHub's API (GITHUB_TOKEN if set). Leaves out the owner and bots.
Lines already in the file are never changed, so a line written by hand stays as it is.
"""
import argparse
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FILE = os.path.join(ROOT, "CONTRIBUTORS.md")


def listed(text):
    """GitHub names already in the table, lower case."""
    return {m.lower() for m in re.findall(r"^\|\s*\[[^\]]*\]\(https://github\.com/([A-Za-z0-9-]+)\)", text, re.M)}


def clean(s, n=80):
    """A title made safe for one table cell: no table, link or code marks, one line, at most n characters."""
    s = re.sub(r"[|<>\[\]`*_\\\"]", " ", s or "")
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def how(item):
    """What a person did, from their first issue or merged pull request."""
    n, title = item["number"], item.get("title") or ""
    if item.get("pull_request"):
        return "pull request #%d: %s" % (n, clean(title))
    m = re.match(r"\s*(tester|test)\s*:\s*(.+)", title, re.I)
    if m:
        return "tester: %s (#%d)" % (clean(m.group(2)), n)
    return "reported #%d: %s" % (n, clean(title))


def new_rows(items, owner, already):
    """One (login, line) per new person, from their earliest counted item, oldest first."""
    first = {}
    for it in sorted(items, key=lambda x: x["number"]):
        u = it.get("user") or {}
        login = u.get("login") or ""
        if not login or u.get("type") == "Bot" or login.endswith("[bot]") or login.lower() == owner.lower():
            continue
        if it.get("pull_request") and not (it["pull_request"].get("merged_at")):
            continue
        if login.lower() in already or login.lower() in first:
            continue
        first[login.lower()] = (login, how(it))
    return list(first.values())


def add(text, rows):
    """The file with the rows added at the end of the table."""
    lines = text.split("\n")
    last = max(i for i, l in enumerate(lines) if l.startswith("|"))
    new = ["| [%s](https://github.com/%s) | %s |" % (login, login, line) for login, line in rows]
    return "\n".join(lines[:last + 1] + new + lines[last + 1:])


def fetch(repo):
    items, page = [], 1
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    while True:
        req = urllib.request.Request("https://api.github.com/repos/%s/issues?state=all&per_page=100&page=%d" % (repo, page),
                                     headers={"Accept": "application/vnd.github+json", "User-Agent": "icecore-contributors"})
        if token:
            req.add_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(req, timeout=30) as r:
            got = json.load(r)
        items += got
        if len(got) < 100:
            return items
        page += 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    with open(FILE, encoding="utf-8") as fh:
        text = fh.read()
    rows = new_rows(fetch(a.repo), a.repo.split("/")[0], listed(text))
    for login, line in rows:
        print("new: %s, %s" % (login, line))
    if not rows:
        print("nobody new")
    elif not a.dry_run:
        with open(FILE, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(add(text, rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
