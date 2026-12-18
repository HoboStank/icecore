# Changelog

What changed in each release. Newest first. Version numbers follow [Semantic Versioning](https://semver.org): `1.0.1`
fixes bugs, `1.1.0` adds things without breaking any, `2.0.0` changes something in a way that could break things.

## [Unreleased]

Changes merged into `main` since the last release go here, under **Added**, **Changed** or **Fixed**.

### Fixed
- **Models found on this PC: no more `'NoneType' object is not iterable`** (#62). An empty entry in the list of added
  folders, or an Ollama manifest whose layers are `null`, stopped the whole search. Both are now skipped. A folder you
  add that is an Ollama store (it has `blobs` and `manifests`, like a moved `OLLAMA_MODELS` folder) is now searched as
  one, with the model names from its manifests; before, its blobs were passed over because they have no `.gguf` ending.

### Added
- **The tapes: straight to the end.** A ⏭ button (or the End key) jumps both runs to their last call, where the task's
  own tests say pass or fail. The address `#/tapes?at=end` opens the room there, so a link can show the verdicts
  straight away; `#/tapes?at=7` opens it at call 7. The address now carries options after a `?`, and the screen check
  walks and shoots the end view too.
- **The tapes: agents forget on purpose.** When a harness throws most of its history away and sends the model something
  shorter instead (compaction), the row marks that call with ❄ and a line down to the cliff, and the call shows how far
  the prompt fell (tokens and messages) and what the harness sent instead, as the board's record has it. "❄ next cut"
  jumps from cut to cut, and `#/tapes?at=cut` opens on the first. A cut is icecore's own rule: the prompt falls by more
  than 40% and the message count falls too, so a small side call (a title, a subagent) doesn't count. Rows now fit runs
  of any length: the gap and the bars shrink, with one tool mark per call under 6 px and bars under a pixel past 640 calls.

## [1.4.0] - 2026-12-17

Mostly fixes from testers: a start script that names what is missing, loading without memory mapping, and messages that
say what really went wrong. And floor 2 can show icecore-engine's expert cache while it writes.

### Added
- **Floor 2, the shelf:** icecore-engine's expert cache, watched while it writes. The room has a second view, "The shelf,
  live": it opens the model with icecore-engine (you say where it is, and how many experts of each layer the card keeps)
  and draws which expert sits in each slot, how long ago it was used, the ones that just arrived from RAM, and the one
  that leaves next unless the next word uses it. Click a slot and the engine's rule is worked through with its numbers.
  The slots and the counters are the engine's own, from its new `GET /moe-cache`. No icecore-engine release has that
  yet (0.1.0 to 0.1.2 don't): it needs a build of its `icecore` branch for now, and the room says so before it loads
  anything. The shelf closes by itself 10 minutes after you leave the room, and on Windows its engine also ends when
  icecore's window is closed.
- **Start page, in a container (Docker):** when a container may use less than the whole PC, the Start page now shows its
  RAM limit, what is free within it, and its core limit, next to the PC's own numbers (#48). "Fits?" doesn't count
  with that limit yet.
- **Loading without memory mapping:** set `ICECORE_NO_MMAP=1` before starting icecore and every model is read into
  memory once instead of being mapped from its file: in Live, Follow one word, chat and the floors that run a model. A
  tester's 35B model on a 24 GB card didn't finish loading on Windows until mapping was off (#23, reported by
  Gymnast4777). The probe takes llama.cpp's own `--load-mode` and says which mode it used in its `settings`. With an
  icecore-probe from before this, icecore says so and what to do about it.

### Fixed
- **Floor 2, small screens:** the table map fits a 1366x768 screen without its lower edge cut off.
- **Live, several cards:** the message on a plan spread over several cards said "0 is the first card". On a laptop
  Vulkan lists the chip in the processor first, so that picked the wrong one. It now names the card next to each
  number, like "0 is Intel(R) UHD Graphics, 1 is NVIDIA GeForce RTX 2070" (#30).
- **Start file:** when the card test says the NVIDIA driver is too old for the CUDA build, it now says which
  driver would do: one whose `nvidia-smi` shows the build's CUDA version or higher (#30).
  It reads both the older `CUDA Version` and the newer `CUDA UMD Version` in `nvidia-smi`, and says nothing when the
  driver's number is missing, unclear or already high enough.
- **Start file, Linux:** on a Linux without the OpenMP library (`libgomp1` on Debian and Ubuntu) no llama.cpp build can
  start. The script took that for "no card", blamed the driver and called a CPU build ready that could not start. It now
  starts each build once, names the missing library, shows the line to type, and stops. After you install it, the next
  start goes on without a second download. A CPU build that an older script chose this way is chosen again (#45).
- **Small screens:** the dice tray, Start here and the tapes fit a 1366x768 laptop again without scrolling, also with
  the wider fonts many Linux systems have. The tapes were too tall on Windows too, once a tape was downloaded (#47).
- **Live and "Fits?":** when llama.cpp's fit calculator can't start, crashes or can't read the model file, the message
  now says so and why (like "could not start: error while loading shared libraries: libgomp.so.1"). Before, it said that
  no settings fit and to close other programs. That advice now shows only when the model really doesn't fit (#46).

### Changed
- **README:** the tested list has the 1.3.0 speeds on an 8 GB Quadro RTX 4000 (#3, measured by RayJoeMan), and says that
  older NVIDIA cards the CUDA build can't run on move to Vulkan by themselves (#4, #30, #42).

## [1.3.0] - 2026-12-12

The tapes: two real coding agents around the same open model, replayed call by call. And the renovation turned up past
full strength.

### Added

- **Floor 10, the renovation:** a choice of strengths. Besides no, half and full strength, the room can now run the
  adapter at no, full and double strength, which shows a gentle adapter's pull more clearly.
- **Floor 9, the tapes (`#/tapes`):** two real coding agents, Pi and Mistral Vibe, around the same open model
  (Qwen4 35B A3B) on the same task, replayed call by call from the Harness Leaderboard's public runs. Each bar is one
  call, as tall as the prompt the model was sent; under it, the tools it called; on the right, what it wrote and what
  came back. The tests' verdict shows when the tape reaches the end. The runs (0.6 MB) download from Hugging Face only
  when you click, pinned by sha256.

### Changed

- **Floor 10, the renovation:** the line on reading the answer in one pass now says why it can differ from writing it
  word by word by a few points: with quantized tables llama.cpp rounds a batch of words differently than one word at a
  time. On Qwen3 0.6B Q8_0 the gap was 3.60 points; on an F16 copy of the same model, 0.02; on the expert model
  Qwen3 30B A3B Q4_K_M, 17.18.
- **README:** opens with one line on what icecore is for: most people think AI needs a data centre and is a black box;
  icecore runs it on your PC and opens it up.

### Fixed

- **The connection log** named a line of Python's own web library as the reason for a download
  (`client.py:1003 connect`). It now names the line of icecore's code that asked for it.
- **Floor 10, the renovation:** after opening another model, the room kept the adapter picked for the model before
  (now listed as "found next to another model"), so the next run failed with "llama.cpp could not load the adapter".
  It now starts from the opened model's own adapter, and clears the answers of the model before. A run still going
  when the model or the adapter changes is dropped, so its answers never show up in the wrong room.
- **Start here** said icecore never goes online after the first run, and that the first run opens that page. It now
  names the one download you click for (the tapes), and says icecore opens on the building.
- **Tests:** on a fresh clone, `test_brand` failed because the pages weren't built yet. It now skips that check until
  `python tools/build.py` has run, like the other tests that read the built page (#31).

## [1.2.0] - 2026-12-11

The building: a new home screen that draws local AI as twelve floors, and a room of its own for every one of them.

### Added

- **Floor 6: look inside the notepad.** The notepad room shows the KV cache as the running model really holds it:
  one row per word with the word written beside it, every stored number a stripe of colour, and hovering shows the
  exact number. While Live writes, a row appears for each new word; when the answer ends, icecore reads the notes and
  the rows get their colours ("Watch it fill" plays it again). Layers that keep a note for every word are told apart
  from layers that keep one running summary of fixed size (on Qwen4, 10 and 30 of its 40 layers). Read by the probe's
  new `kv` request from llama.cpp's own saved memory, every byte accounted for, and checked each time: the stored notes
  equal what llama.cpp computes for one more word, loading the bytes back gives the same next-word scores, zeroing a
  layer changes them, and wrong ways of reading the bytes are refused. The memory is then put back exactly. How big it
  is, the check and how it works sit behind three buttons under the picture, and the notepad can open in its own window.
- **A Chat tab on floor 6.** Ask the model from the notepad's own page. A few ready-written answers from icecore
  explain what you see, marked apart from the model's own words.
- **Floor 9, helpers in the shop** (retrieval, tool calls, agents), its own room in the building. One question run
  four ways through Live: alone, with notes from a small filing cabinet pasted in, with a calculator the model can call,
  and as an agent that can look things up and calculate in turn. Each step shows how big the envelope got, how much of
  it the notepad already held, and what the model wrote; the bill compares the helpers' cost (words read and written,
  the notepad's real size, time). Answers are graded against the number worked out from the notes.
- **Floor 10, the renovation** (LoRA), its own room in the building. Pick an adapter, and the base model and the
  adapter at half and full strength each carry on the same words, side by side, with where each one leaves the base
  model's path. The base model's answer is also scored at every strength, word by word (click a word for each
  strength's top choices). The adapter's wallpaper is shown too: which tables it covers, its rank, and how many
  numbers it adds. Run by the probe's new `lora` command, with llama.cpp's own adapter loading. If an adapter was found
  next to another model, the room says so and offers to open that model.
- **Floor 1, the warehouse** (the model file), its own room in the building. The whole file drawn front to back: the
  header (the label shelf) and every table where its offset puts it, coloured by how it is packed. Click a table for its
  label (name, shape, storage type, bits per number, where it starts) and jump to one real block of it in "How it's
  stored"; click a storage type to find its tables. Read from the file's header; no model has to be loaded.
- **Floor 6, the notepad** (the KV cache), its own room in the building. One note's size worked out from the file's
  own key and value tables, the notepad layer by layer for any chat length (window layers wiping old notes, running
  memories that never grow), and, after a Live answer, the notepad llama.cpp really holds next to the worked-out size.
- **Floor 5, looking back** (attention), its own room in the building. Pick any word of the prompt and see how much
  of its attention every attention layer and every head gave each earlier word, read from llama.cpp's own attention
  on your PC (icecore-probe's new `attn` request, `POST /api/live/attn`), with window layers and attention sinks
  pointed out.
- **Floor 2, the desk and the cellar** (loading and placement), its own room in the building. Every table of the
  model, layer by layer, coloured by where llama.cpp really put it once Live loaded it (the probe's `weights_on` now
  names every table under its place), how full each card is, and how much of one word's reading has to come from
  normal memory.
- **Floor 3, the envelope** (the chat template) and **floor 4, numbered bricks** (the tokenizer), each its own room in
  the building. Floor 3: what you typed next to what the model really reads, thinking on and off, the marker tokens,
  and which of llama.cpp's built-in templates wrote it (llama.cpp doesn't run the file's own template text; the room
  shows that text too). Floor 4: your text cut into bricks with their numbers, and the same word written a few ways,
  each cut by llama.cpp. New: icecore-probe `chat`, and `POST /api/chat` and `POST /api/tokenize` in the helper.
- **Floor 11, the inspector** (evals), its own room in the building. How surprised the model is by a fixed paragraph,
  word by word (perplexity, with each word's chance and what it expected instead), and a short question set with
  known answers, answered greedily and graded. Run the same list on two files side by side, such as a quant against
  its bigger sibling. New: icecore-probe `eval`, and `POST /api/eval` in the helper.
- **Floor 0, the ground** (`#/floor/0`). The memory roads, measured: how fast each card and the processor read their
  own memory, and each card's link, timed with one table of the model's own storage type times one column (the step
  writing a word is made of). A speed-limit bar divides the bytes one word reads, where Live really put each table,
  by those speeds, with Live's measured speed as a dot under it. New probe command `roads`, helper job
  `POST /api/roads`, and `tables_on` in Live's ready event.
- **Floor 8, the counter** (`#/floor/8`). Reading speed and writing speed, measured apart in the loaded model:
  your prompt read and answered with every `llama_decode` call timed and laid end to end, and one text read in
  pieces of 1 to n_ubatch words per call, which shows why a trip that carries many words costs barely more than one
  that carries a single word. New Live request `speed` (icecore-probe 1.2.0) and `POST /api/live/speed`.
- **The building**, icecore's new home screen. Local AI drawn as twelve floors with the front wall off, from your
  machine at the bottom to evals on the roof. An ice core carries one prompt up through every floor, with the open
  model's own numbers on each; "Follow the prompt up" walks it floor by floor. **Today** shows where icecore stands
  (floors not started are scaffolding), **Finished** shows every floor built. Click a floor to walk in: each floor
  links to the pages that already show it and says what is not built yet. New floors plug in with one call
  (`registerFloor`, `web/src/floors.js`).
- The dice tray (floor 7): how the next word is picked, on your own model. Your model's real chances for the next word,
  then what each of llama.cpp's samplers does to them, one at a time (top-k, top-p, temperature), and the seeded die
  itself: roll it once or a thousand times, see the tally, and write the same answer greedy and with your dials, side by
  side. Open it from Live's "next word" box, or at `#/dice`. It needs icecore-probe 1.2.0.
- icecore-probe 1.2.0 also has a `dice` request in `live` (llama.cpp's samplers one at a time on the real scores, and the die
  thrown as often as asked), and `top_k` and `top_p` for answers written with a temperature.

### Changed

- Small screens: the dice tray, floor 6's "How big is it?" drawer, the model picker and the question box fit a
  1366x768 screen. With no model loaded the dice tray's five steps sit side by side, and the drawer comes in two steps
  when it can't fit at full size. Big screens are unchanged.
- CONTRIBUTORS.md adds new helpers by itself, and lists zwehn and Gymnast4777.

## [1.1.0] - 2026-12-09

Bigger models on smaller cards.

### Added

- Live runs models with experts that are bigger than your graphics card. It follows the plan of llama.cpp's fit calculator,
  which keeps some of the model's tables in normal memory. Until now Live refused such a plan. (Issue #5, reported by
  RayJoeMan.)
- "Follow one word" works with models that are bigger than your graphics card, with the same plan as Live. It used to ask
  for the whole model on the card.
- Both pages say how much of the model is on the card and how much is in normal memory.
- `icecore-probe devices`: every device llama.cpp finds, with its PCI bus id. `trace` and `live` take llama.cpp's `-ot`.
- The README has a short "Support icecore" section, with links to GitHub Sponsors and Ko-fi.

### Changed

- Live and "Follow one word" leave room for what other programs hold on an NVIDIA card. On Windows they used to plan for the
  whole card.
- If the fit calculator spreads a model over several cards, icecore says how to use one card.
- Live can only be switched on once a model is open.

### Fixed

- With several NVIDIA cards of the same name, busy, temperature and used memory now belong to the right card. (Reported by
  RayJoeMan.)
- The helper no longer stalls when many requests arrive at once.
- If your model can't be loaded, the page tries again, then tells you and offers "Try again". It used to stay on the built-in
  example without a word.
- "Start here" is no longer cut off at some window widths.
- Live's longer messages are shown in full.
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
