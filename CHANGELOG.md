# Changelog

What changed in each release. Newest first. Version numbers follow [Semantic Versioning](https://semver.org): `1.0.1`
fixes bugs, `1.1.0` adds things without breaking any, `2.0.0` changes something in a way that could break things.

## [Unreleased]

Changes merged into `main` since the last release go here, under **Added**, **Changed** or **Fixed**.

### Added

- The dice tray (floor 7): how the next word is picked, on your own model. Your model's real chances for the next word,
  then what each of llama.cpp's samplers does to them, one at a time (top-k, top-p, temperature), and the seeded die
  itself: roll it once or a thousand times, see the tally, and write the same answer greedy and with your dials, side by
  side. Open it from Live's "next word" box, or at `#/dice`. It needs the new icecore-probe below.
- icecore-probe 1.1.0: a `dice` request in `live` (llama.cpp's samplers one at a time on the real scores, and the die
  thrown as often as asked), and `top_k` and `top_p` for answers written with a temperature.
- The README has a short "Support icecore" section, with links to GitHub Sponsors and Ko-fi. The app itself has not changed.

## [1.0.1] - 2026-12-08

### Fixed

- NVIDIA cards that llama.cpp's CUDA build lists but can't run on (issue #4: RTX 20, GTX 16 and Quadro RTX cards with a
  driver older than CUDA 13.5) crashed on the first word. The start scripts now make the CUDA build compute something
  on the card before they call it ready. If it fails, crashes or hangs, they say why and use the Vulkan build.
- An icecore that is already set up gets the same test at its next start, once, and switches to Vulkan if it fails.
- When llama.cpp gives up on the card, Follow one word and Live say so in plain words, with how to switch, instead of
  "not JSON", a crash dump or "Live was switched off".
- Busy, temperature and used-memory readings for Quadro cards — and any NVIDIA card whose llama.cpp name
  drops the "NVIDIA" brand (a Quadro RTX 4000 is listed as just "Quadro RTX 4000"). The machine read only
  asked NVML about cards with "nvidia" in their name, so those cards never got their NVML readings; NVML
  is now asked whenever a card is present, and its cards are matched by name as before.
- The Linux start script now really adds icecore to the applications menu and the desktop. A typo in 1.0.0 stopped it.
- icecore-probe only loads llama.cpp's libraries from icecore's own folders. On Linux, 1.0.0's also looked outside them.
- The helper takes requests that change something (switching Live on or off, for example) from its own pages only. In
  1.0.0, a page served by another program on the same PC could send them too.
- Live: on the whole-model page, the next-word chances now have their own space. On many models the line to the final
  norm ran through them, or they ran into the boxes on the right.

### Changed

- A newer start script now also updates the icecore helper and icecore-probe in an existing icecore folder.
- `ICECORE_BACKEND=cuda`, `vulkan` or `cpu` also switches an icecore that is already set up. With `cuda`, a failed test
  is said, but your choice is kept.

### Added

- `icecore-probe check`: a small calculation on the card, compared with the CPU's answer. It needs no model.

## [1.0.0] - 2026-12-06

The first release, for Windows and Linux.

### Added

- Start scripts for Windows (`icecore-windows.bat`) and Linux (`icecore-linux.sh`). The first run downloads uv,
  the icecore helper and the official llama.cpp build b13019 (CUDA, Vulkan or CPU), checks each against its sha256,
  and makes a desktop shortcut once.
- A check for Microsoft's Visual C++ runtime, which llama.cpp needs on Windows: if it's missing, the start script
  stops before downloading anything, and the helper (Live, Follow one word, the card list) says so, each with
  Microsoft's link, instead of a bare exit code.
- 6 pages: Start, Explore (model > layer > part > expert > neuron), Follow one word, How it's stored, Your project
  and Quiz, plus Live on Explore.
- Plain English explanations for Llama, Qwen 2 / 2.5 / 3, the Qwen 3 mixture of experts, Gemma 3, Phi and Qwen4. Any
  other GGUF opens with every table shown.
- Real weights decoded from F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, MXFP4,
  IQ4_NL, IQ4_XS and TQ2_0.
- Every number marked as read from your file, measured on your PC or worked out, with its source on hover.
- Live: a switch at the top of Explore. Switch it on and ask the model something: as it writes, each word climbs
  the model, every layer glows as the word passes, and each layer lights up the experts its router really picked
  for that word (white) and for earlier words (green). Your question's own words come first, as the model reads
  them, with their own lights (the chat template's words shown small). The same lights show on a layer's expert grid, on each
  expert's page (with every word that woke it) and on each layer's page. Pause, step a word back or on (space and
  the arrow keys work too), set the pace, catch up, and replay an answer, including earlier answers kept on your
  PC, with Live off too (the ↻ button next to the switch: nothing is loaded, the lights are that run's kept picks). The bar at the bottom shows how fast the model writes on your PC with Live on and with Live off, and why
  watching costs speed (the answer is word for word the same). Has a "let it think first" switch for models that
  think before they answer. Switching Live off unloads the model.
- icecore's own font (Icecore Facet) and icon.
- `THIRD-PARTY-NOTICES.md`, with llama.cpp's MIT licence, in the helper and icecore-probe downloads.
- `icecore-probe live`: keeps a model loaded and streams each token as it is read or written, with every layer's
  picked experts and router weights and the top next words. The helper runs it while Live is on, streams its
  lines to the page (`/api/live/stream`) and keeps every answer for replay in icecore's own folder (`data/live/`).
