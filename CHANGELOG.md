# Changelog

What changed in each release. Newest first. Version numbers follow [Semantic Versioning](https://semver.org): `1.0.1`
fixes bugs, `1.1.0` adds things without breaking any, `2.0.0` changes something in a way that could break things.

## [Unreleased]

Changes merged into `main` since the last release go here, under **Added**, **Changed** or **Fixed**.

## [1.0.0] - not released yet

The first release, for Windows and Linux.

### Added

- Start scripts for Windows (`icecore-windows.bat`) and Linux (`icecore-linux.sh`). The first run downloads uv,
  the icecore helper and the official llama.cpp build b13019 (CUDA, Vulkan or CPU), checks each against its sha256,
  and makes a desktop shortcut once.
- 7 pages: Start, Explore (model > layer > part > expert > neuron), Follow one word, How it's stored, Your project,
  Live and Quiz.
- Plain English explanations for Llama, Qwen 2 / 2.5 / 3, the Qwen 3 mixture of experts, Gemma 3, Phi and Qwen4. Any
  other GGUF opens with every table shown.
- Real weights decoded from F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, MXFP4,
  IQ4_NL, IQ4_XS and TQ2_0.
- Every number marked as read from your file, measured on your PC or worked out, with its source on hover.
- Live: chat through llama.cpp's own server, with a "let it think first" switch for models that think before they
  answer.
- icecore's own font (Icecore Facet) and icon.
- `THIRD-PARTY-NOTICES.md`, with llama.cpp's MIT licence, in the helper and icecore-probe downloads.
- `icecore-probe live`: keeps a model loaded and streams each token as it is read or written, with every layer's
  picked experts and router weights and the top next words (the ground work for Live mode on Explore).
- Live mode's engine in the helper: switching Live on starts `icecore-probe live` on the chosen model (settings from
  llama.cpp's fit calculator) and measures the writing speed on your PC with Live off and on; switching it off
  stops it. Each answer's lines stream to the page as they come (`/api/live/stream`) and every answer is kept for
  replay in icecore's own folder (`data/live/`).
- Live on Explore: a Live switch in the top bar and a bar at the bottom to ask the model something. As it writes,
  each word climbs the whole-model view, every layer glows as the word passes, and each expert layer lights up the
  experts its router really picked (this word in white, earlier words in green). The right-hand panel shows a
  layer's picks with their weights, the next-word chances and both measured speeds (Live on and off). Hover a
  layer to see its picks; click a word to hold it.
- Live goes deeper: a layer's expert grid lights up the experts picked for the word on screen (hover one to see
  which words of the answer woke it), each expert's page shows its weight for this word and every word that woke
  it, and each layer's page names its picks. Pause, step a word back or on (or use space and the arrow keys),
  set the pace, catch up, and replay an answer, including earlier answers kept on your PC.
