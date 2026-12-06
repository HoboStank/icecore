# Helping with icecore

Beginner or expert, theres something here for you. Most of the useful help needs no code at all.

## No code needed

| You want to... | Do this |
|---|---|
| test it on your card | Open a **Tester: my card** issue. Every new card helps, AMD, Intel, older NVIDIA and Linux most of all |
| report something broken | Open a **Something is broken** issue. Say what you did and what you saw. A screenshot beats a long description |
| suggest something | Open an **Idea or request** issue. New pages, clearer wording, things you wish you could see inside a model |
| ask how something works | Open a **Question** issue, or ask in the [Facebook group](https://www.facebook.com/groups/icecorelab). If you're confused, someone else is too, so the answer helps everyone |
| fix a word or an explanation | Open an issue with the page and the better wording. If a sentence lost you, thats a bug too |

Issues are under the **Issues** tab, then **New issue**. You need a free GitHub account.

## Writing code

icecore is plain Python (standard library only) and plain JavaScript, so there is no big framework to learn first.

1. Fork the repo and clone it.
2. Install [uv](https://docs.astral.sh/uv/). Then run the tests: `uv run --group dev pytest -q`
3. Make your change. To see it, build the pages and run the dev helper:
   - `python tools/build.py`
   - `python tools/dev_serve.py`, then open http://127.0.0.1:8710
4. Run `python tools/build.py` again before you push, because it runs the checks.
5. Open a pull request saying what you changed and why. Small ones get looked at fastest.

New to pull requests? Look for issues labelled **good first issue**, and ask in the issue if you get stuck. Nobody minds.

### The one rule: real numbers only

Every number on a page is read from the model file, measured on the PC, or worked out from those. Each one is marked with its kind and shows its source on hover. If a number isnt available, the page says "not available on this machine".

So no made-up or example values, no random numbers, no "about" guesses on screen. The build checks this and fails if it finds one. The page code shows how to mark a number: `rd()` for read, `ms()` for measured, `wk()` for worked out and `na()` for not available.

### From pull request to release

- `main` is where work happens. Every change, mine too, goes in through a pull request, the tests have to pass, and I review it before it's merged.
- Add a line for your change under **Unreleased** in [CHANGELOG.md](CHANGELOG.md).
- `main` isnt what people download. A release is a tagged snapshot (`v1.0.0`, `v1.0.1`...) with its own start scripts, and every file those scripts download is pinned by its sha256, so a release never changes after it's out. Your change reaches everyone in the next release.

### Where things are

- `helper/`: the local helper. It reads GGUF files, the machine and llama.cpp's tools, and serves the pages and a JSON API on 127.0.0.1
- `web/src/`: the pages. `tools/build.py` puts them together into one `web/dist/index.html`
- `probe/`: `icecore-probe` (C++), which traces a prompt layer by layer on llama.cpp's own libraries
- `icecore-windows.bat`, `icecore-linux.sh`: the start scripts. Their download pins come from `pins.json` through `scripts/sync_pins.py`
- `tools/check_*.py`: the checks behind each release test
- `tools/make_font.py`, `tools/make_icons.py`: icecore's own font (Icecore Facet) and icon, drawn in code. Rebuild them after a change and commit the files they write

## Thanks

Everyone who tests, reports, suggests or fixes something goes in [CONTRIBUTORS.md](CONTRIBUTORS.md), unless you'd rather not be listed.

Be kind in issues and pull requests. Everyone here is learning, including me. The [code of conduct](CODE_OF_CONDUCT.md) is short and worth a read.
