# Changelog

What changed in each release. Newest first. Version numbers follow [Semantic Versioning](https://semver.org): `1.0.1`
fixes bugs, `1.1.0` adds things without breaking any, `2.0.0` changes something in a way that could break things.

## [Unreleased]

Changes merged into `main` since the last release go here, under **Added**, **Changed** or **Fixed**.

### Fixed

- Busy, temperature and used-memory readings for Quadro cards — and any NVIDIA card whose llama.cpp name
  drops the "NVIDIA" brand (a Quadro RTX 4000 is listed as just "Quadro RTX 4000"). The machine read only
  asked NVML about cards with "nvidia" in their name, so those cards never got their NVML readings; NVML
  is now asked whenever a card is present, and its cards are matched by name as before.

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
