# icecore V1: how the parts fit (developer notes)

The REAL rule: every number on a page is one of three kinds, and says which:
`read` (from the model file), `measured` (on this machine), `worked` (worked out from read or measured numbers, with
the sum shown). If a number can't be one of these on a machine, the page says "not available on this machine".
No random-number generator in page code, never a guess.

## Layout
```
icecore-windows.bat, icecore-linux.sh   start scripts (first run sets up one folder, later runs just start)
pins.json                               pinned downloads: uv, llama.cpp build, icecore-probe; url + sha256 each
pyproject.toml                          the helper package (runtime: Python standard library only)
helper/icecore/                         the helper (Python, serves on 127.0.0.1 only)
  __main__.py   start: python -m icecore [--port N] [--home DIR] [--no-browser]
  server.py     HTTP server (127.0.0.1 only) + serves web/dist/index.html
  api.py        the JSON API: every /api/... route the pages use
  gguf.py       GGUF reader (header, metadata, tensor table; never loads weights)
  dequant.py    decode real rows / blocks of a tensor (byte-exact against the gguf package)
  classify.py   model / vision helper / MTP draft / imatrix / LoRA adapter, from the header
  finder.py     finds GGUF files: Ollama store, LM Studio, Hugging Face cache, Downloads, user-added paths
  machine.py    OS, CPU, RAM, a container's limits (cgroup v2), disk; cards from `llama-server --list-devices`; NVML (NVIDIA
                only) for busy/temp; cards with the same name are matched to NVML by PCI bus id (`icecore-probe devices`)
  fit.py        what fits, from llama.cpp's own `llama-fit-params`; `fit_now` also counts the card memory other
                programs hold (NVML, by bus id)
  runner.py     starts/stops llama-server on 127.0.0.1 (floor 2's shelf, and tools/check_fit_load.py);
                the server stops when the helper does
  shelf.py      floor 2's shelf: runs icecore-engine's llama-server and passes on its GET /moe-cache; closes when left
  live.py       Live mode's engine: one `icecore-probe live` while Live is on; streams, keeps answers, both speeds
  probe.py      runs icecore-probe (version, devices, tokenize, chat, eval, roads, trace, weights, lora)
  diff.py       Your project: a fine-tune compared with its starting model, table by table; a LoRA adapter's targets
  shortcut.py   the desktop shortcut the start script makes on the first run
  winrt.py      Windows only: checks for Microsoft's Visual C++ runtime that llama.cpp and icecore-probe need
  cardcheck.py  what the pages say when llama.cpp's build can't run on this card
  netlog.py     the helper's own connection log (every outgoing connection, with the line of icecore that asked)
  replay.py     the tapes: downloads pinned runs of the Harness Leaderboard on a click, reads one run call by call
probe/                                  icecore-probe (C++, llama.cpp library at the pinned build)
web/src/                                the pages (template, css, js); tools/build.py makes web/dist/index.html
  floors.js     the building's twelve floors (docs/roadmap/ROADMAP.md) and registerFloor(), where a new floor plugs in
  building.js   the building: the home screen (#/building) and each floor's page (#/floor/N)
  floor_tapes.js  floor 9's second room, the tapes (#/tapes)
tools/check_forbidden.py                fails the build on private words (M0-2)
tools/check_real.py                     fails the build on RNGs, "PRETEND", or a number without its kind (M7-1)
tests/                                  pytest
```

## Python interfaces (helper/icecore)
```python
# gguf.py
def is_gguf(path) -> bool                      # magic bytes b"GGUF" (Ollama blobs have no .gguf ending)
def read_gguf(path, load_big_arrays=True) -> GGUFFile
class TensorInfo:  name: str; shape: list[int]  # ggml order (ne0 first), same as gguf.GGUFReader .shape
                   type_name: str; type_id: int; offset: int  # absolute file offset of the data
                   n_elements: int; n_bytes: int
class GGUFFile:    path; version; alignment; data_offset; file_size
                   kv: dict[str, value]; kv_types: dict[str, str]; tensors: list[TensorInfo]; by_name: dict
                   arch -> str (general.architecture)
# dequant.py
def read_rows(gf, tensor_name, rows: list[int]) -> list[list[float]]   # row = ne0 values
def read_block(gf, tensor_name, block_index) -> dict    # raw bytes (hex), decoded fields, the values
# classify.py
def classify(gf) -> dict  # {"kind": "model"|"vision-helper"|"mtp-draft"|"imatrix"|"lora"|"unknown", "why": str, ...}
# finder.py
def find_models(extra_paths=()) -> dict  # {"models": [...], "helpers": [...], "unmatched_helpers": [...]}
# machine.py
def read_machine(llama_dir=None) -> dict  # every value: {"value": v, "kind": "measured" or "worked", "how": "..."} or
                                          # {"value": None, "kind": "not-available", "why": "..."}
```

## The JSON API (helper/icecore/api.py)
Every route the pages use. A model is named by its `id` from `/api/models`. A "job" answers `{job: id}` at once and
is polled with `GET /api/job?id=`. Live's routes, the notepad's (`/api/live/kv`) and the tapes' (`/api/replay/...`)
are in their own sections below.
```
GET  /api/models[?refresh=1]         the models and helper files found (finder.py), cached until refresh
POST /api/models/add   {path}        add a file or folder to look in (kept in <home>/data), then scan again
GET  /api/model?id=                  the file's header: metadata, tensor table, and what kind of file it is (classify.py)
GET  /api/machine                    the machine, measured (machine.py)
GET  /api/netlog                     the connections since the helper started: count, how many left this PC, the last 30, the log file (netlog.py)
GET  /api/about                      the install folder, the llama.cpp folder, Python's version, the system
GET  /api/rows?id=&t=&rows=a,b       real rows of one table, decoded (at most 16); &column=K[&expert=E]: one column
GET  /api/block?id=&t=&i=N           one block of a table, byte by byte (How it's stored)
POST /api/fit          {id}          a job: llama.cpp's fit calculator for this model (fit.py)
POST /api/trace        {id, prompt, top, chat}   a job: Follow one word (icecore-probe trace)
POST /api/chat         {id, messages | text}     floor 3: what the model really reads, and the file's own template
POST /api/tokenize     {id, text | texts, parse_special}   floor 4: the text cut into tokens (at most 8 texts)
POST /api/eval         {id, id2?, text, questions, max}    a job: floor 11, the inspector, on one or two files
POST /api/roads        {type, mib}   a job: floor 0, the memory roads timed (no model is loaded)
POST /api/lora         {id, lora, prompt, scales, max}     a job: floor 10, the base model and the adapter at up to
                                     4 strengths (0 to 2), and the tables the adapter covers
POST /api/project/compare  {a, b}    a job: Your project, two files compared table by table (diff.py)
GET  /api/project/notes              Your project's notes and log; POST {notes?, log?} saves them
GET  /api/job?id=                    a job's state, progress, result or error
POST /api/shelf/on     {id, engine_dir?, slots?}   a job: floor 2's shelf; switches Live off, then icecore-engine loads the
                                     model with `slots` experts of each layer on the card (shelf.py)
POST /api/shelf/off                  stops the engine
GET  /api/shelf/state                the server, the writing so far, and the shelf as the engine reports it
POST /api/shelf/write  {prompt, n_predict?}   writes in the background while the shelf is read; 409 if it can't
```

## Pinned llama.cpp
Build `b13019` (ggml-org/llama.cpp release). Assets and sha256 come from GitHub's release listing; see pins.json.
Windows: `llama-b13019-bin-win-cuda-13.5-x64.zip` + `cudart-llama-bin-win-cuda-13.5-x64.zip` (NVIDIA),
`llama-b13019-bin-win-vulkan-x64.zip`, `llama-b13019-bin-win-cpu-x64.zip`.
Linux: `llama-b13019-bin-ubuntu-cuda-13.5-x64.tar.gz` (+ cudart), `-ubuntu-vulkan-x64`, `-ubuntu-x64`.

## Install folder
Windows `%LOCALAPPDATA%\icecore`, Linux `~/.local/share/icecore`; override with env `ICECORE_HOME` (tests).
```
<home>/uv/          uv binary
<home>/app/         the helper + pages (from the release, or a local checkout with ICECORE_SOURCE)
<home>/llama/       llama.cpp build (one backend); icecore-build.txt: which; icecore-card-check.txt: the CUDA build
                    passed `icecore-probe check` on this card; icecore-asked.txt: what ICECORE_BACKEND asked for
<home>/probe/       icecore-probe
<home>/logs/        start log, helper log, connection log
<home>/data/        user notes, project logs, settings
```

## Live mode's engine (helper/icecore/live.py)
One `icecore-probe live` process while Live is switched on, none while it is off. Switching Live on closes
floor 2's shelf (`shelf.py`, the llama-server that `runner.py` started) and the other way round, one load at a time, so
the two never share the card. Live has no page of its own since Live step
5: the old `#/live` address (old links) opens Explore's whole model and switches Live on, without adding a back-button
entry; without the helper it says what Live needs.
```
POST /api/live/on      {id, args?}   a job: fit calculator (-c 8192) -> probe loads -> speed runs -> ready
POST /api/live/off                   stops the process; answers {process_gone, pid, exit_code, state}
GET  /api/live/state                 phase: off | loading | measuring | ready | writing | crashed; speeds; engine
POST /api/live/ask     {messages | prompt, max, think, temp, seed, top_k, top_p, top}   409 unless ready; {answer: id, meta}
POST /api/live/dice    {messages | prompt, think, top_k, top_p, temp, seed, rolls}   409 unless ready; the dice tray:
                                     {dice, done, model, probe}, nothing kept (probe request `dice`, probe/README.md)
POST /api/live/attn    {messages | prompt, think, word}   409 unless ready; floor 5: one word's attention to every
                                     earlier word, every attention layer and head (probe request `attn`), nothing kept
POST /api/live/speed   {messages | prompt, think, max, sweep, tokens}   409 unless ready; floor 8: reading and writing
                                     speed measured apart (probe request `speed`), nothing kept
GET  /api/live/stream?answer=ID[&from=N]   server-sent events: "id: N" + the probe's own JSON line, then "end";
                                     the browser's EventSource resumes after Last-Event-ID by itself
GET  /api/live/answer?id=ID[&from=N] the whole answer (meta, request, events), from memory or from its file
GET  /api/live/answers               finished answers, newest first (data/live/index.jsonl)
POST /api/live/kv      {check?}      409 unless ready; the probe's `kv` request: reads llama.cpp's saved memory for the
                                     conversation, accounts for every byte, checks it (second way, reload, planted),
                                     writes the stored rows to data/live/kv/notepad.bin; answers {kv, model, probe, read_at, words, after}
GET  /api/live/kv/part?i=N[&from=R&rows=K]   one part's stored numbers exactly as stored (F16/BF16/F32 bytes)
GET  /api/live/kv                    the last read again (data/live/kv/notepad.json), with the word at each row
                                     from Live's saved answers; 404 if none. Also used by the notepad in its own window
```
- Where the model goes: `live.plan` is the one way to decide it, for Live and for `POST /api/trace`. It asks `fit.fit_now`
  and passes the calculator's `-c`, `-ngl`, `--n-cpu-moe`, `-fa` and `-ot` on to the probe. A plan over several cards
  (`-ts`) stops with a message that says how to use one card. The probe's `weights_on` then says where the tables really
  are; both pages show it (`whereRan` in follow.js).
- Speeds: when Live is switched on, after a 32-token warm-up, the same 64-token answer is written 4 times, greedy,
  alternating: twice with the request's `"watch": false` (the callback asks for nothing: Live off) and twice
  watching the routers (Live on). Each speed is the mean of its two runs (both kept in `runs`), from the probe's
  decode timings, `kind: measured`; `same_answer` says whether all four runs wrote the same words.
- Answers are kept in `<home>/data/live/<id>.jsonl`: a header line (meta, request), then the probe's lines exactly
  as it sent them. A replay is that run's picks (`picks_are: "this run's picks"`). The meta also keeps where it ran
  (`engine`: the probe's build, its devices, `n_expert`, `weights_on`) and both speeds (`speeds`), so a replay with
  Live off can say so; `index.jsonl` (the list) leaves those two out.
- If the helper dies, the probe reads the end of its stdin and stops (tested: `tests/test_live.py`).

### Floor 7, the dice tray (web/src/floor_sampling.js)
- `#/dice` (and room 7 of the cutaway building through `registerFloor`, when `floors.js` is there). Needs Live on for
  the open model; otherwise it offers the same switch. Every dial move asks `POST /api/live/dice` again (one request at
  a time; a move meanwhile asks once more when it is back). The prompt stays in the engine's memory, so a dial move
  reads one token again.
- The tray: one row per word top-k kept (14 shown, the rest summed), the next words past top-k's cut, and the rest of
  the vocabulary in one row. Columns: the model's chance (`p_vocab`, measured), after top-k (`p_vocab / mass_top_k`,
  worked), after top-p (top-p's own `p_topk` and its running sum, the cut line where it stopped), after temperature
  (`p_final`, the die's own chance; the outline is the share before temperature, worked).
- The die: a strip of slices as wide as `p_final`. "Roll" asks for one more throw: the probe throws all of them again
  from the seed (`DT.rolls`, at most 2000), so the same seed and dials always give the same throws, and moving a dial
  shows the same die numbers landing on new slices. The needle stands at the die's own number `u` when the probe
  could reproduce it, else in the middle of the slice it hit.
- The tally: landed counts against chance × rolls. "Live today": llama.cpp's greedy pick, and "Write the answer both
  ways": two real answers through `/api/live/ask` (greedy, then the dials and seed), with the words where the die did
  not take the top word lit (rank from the previous step's `next`).
- `DT_SRC` cites the lines the page's claims rest on; `tests/test_dice.py` checks they still say it.

### Live on Explore (web/src/live_explore.js)
- The Live switch sits in the top bar. On: `POST /api/live/on` for the open model, then the dock (a footer under the
  page) shows the conversation's words as chips and a box to ask. Picking another model switches Live off first.
- `lxOn()` is true only while the engine is ready or writing **and** runs the model the page has open, so an old
  answer is never drawn on another model's layers.
- Asking opens an `EventSource` on `/api/live/stream`; each `write` event becomes one step (word, picks per layer,
  router weights, next-word chances). Words between `<think>` and `</think>` are marked as thinking.
- The whole-model view (`views_model.js` keeps its drawing geometry in `MODEL_GEOM`; plates carry `data-il`):
  `lxDecorate` adds the spots group, the climbing word marker and the next-word box; `lxLights` draws one step:
  white spots for this word's picks, green for picks of earlier words of the answer (brighter when picked more
  often), plates glow in turn as the word climbs.
- The right-hand panel (`lxInfo`) shows one layer's picks with their router weights, that layer's experts over the
  answer so far, the next-word chances and the answer's counts. Hovering a plate moves it to that layer. A model
  with no experts says so; its plates still glow.
- The words play at a steady pace behind the engine (`LX.pace`, slider steps `PACES`, default 4 a second). The dock's
  controls: first word, one back, pause / play, one on, catch up, pace, replay. Keys: space, left and right arrows
  (not while typing in a box). A chip click holds that word.
- `lxShow(i)` puts word i on screen and calls `lxPaint`, which lights whichever page is open: the whole model
  (`lxLights` + `lxInfo`), a layer (`lxLayer`: one line with its picks), the layer's expert grid (`lxGrid`: squares
  carry `data-e`; white = this word, green = earlier words, hover = the words that woke it) or one expert
  (`lxExpert`: a card with its weight for this word and every word of the answer that woke it). After a page change
  a `STOPPERS` hook paints the new page.
- Replays: "replay" plays the answer on screen again. The intro panel lists earlier answers on the same model
  (`/api/live/answers`); `lxOpenSaved` reads one (`/api/live/answer`) and feeds its lines through the same
  `lxEvent` as the stream (`live = false`: it never joins the conversation).
- The question's words: the probe's `read` lines become steps too (`read: true`), drawn as chips before a "Model:"
  divider; `read-end` puts the answer's first-word chances on the last of them. `lxReadDone` finds the user's own
  words (the last place the question's text appears in the read pieces; the rest is the chat template, `tpl`) and
  starts play at the first of them (`youStart`; replay starts there too). Play waits until the whole question is in
  (it comes in one burst). Read words have no picks on the last layer (llama.cpp works on it only for the words whose
  next-word chances it needs: the question's last word): `lxNone` says so. A follow-up question reads only what the
  engine doesn't already hold (`reused_tokens`), so the read part stays short.
- Replay with Live off: the top bar's `#live-replays` (only on Explore pages, Live off, and the open model has kept
  answers; just its ↻ up to 1620 px wide, where the bar is full) sets `LX.replay` and shows the list. `lxLit()` (Live
  runs this model, or `lxReplaying()`: a replay of the open model) gates the lights and the panel; `lxOn()` still
  gates asking. During a replay the dock's question box gives way to `#dk-close`, its line shows that run's own speeds
  (`lxReplayState`), and the panel says where it ran from the kept meta (`lxEngine`). Nothing calls the engine:
  `/api/live/answers` and `/api/live/answer` read the files. Switching Live on, or another model, ends the replay.
- A short screen: if the Live panel is still too tall at its smallest zoom, `#info.lx-tight` leaves out the engine
  line and the small expert grid (the plates and the grid page show the same picks).
- One screen with the dock: its words row is hidden until the first question (CSS `:has(#dk-you:empty)`). If a
  page is still too tall at `FIT.min` zoom, `fitPane` gives the dock the `compact` class (one row) for that page;
  `render` and a resize take it off again.

## The building (web/src/floors.js, web/src/building.js)
The home screen: local AI as twelve floors, the machine at the bottom (0) to evals on the roof (11), with the floor
table from `docs/roadmap/ROADMAP.md`. A page with no address opens it.
```
#/building        the whole building: the tower, a preview of the floor in focus, the ice core strip
#/building/N      the same with floor N picked; the walk, the strip and the arrow keys set it with replaceState
#/floor/N         inside floor N: a module's own room, or what exists today and what is not built yet
```
- `FLOORS` (floors.js): one entry per floor: name, analogy, `state` (`shown` | `partly` | `none`, as the roadmap
  found it), `links` (pages that already show it: lit windows in the tower), `code` (files and lines it stands on,
  shown as text, never fetched) and `next` (still to build: dark windows).
- `FLOOR_REAL[n]` gives each floor's numbers from the open model `M` (and `STATE.machine`, `LX.state` when they
  exist): `trace` (the strip), `cap` (one step of the walk) and `facts` (the floor's page). Every number goes
  through `rd` / `ms` / `wk` / `na`, so the M7-1 audit covers them: it visits `#/building`, every `#/building/N` and
  every `#/floor/N`.
- A floor module plugs in from its own file, loaded after floors.js in `JS_ORDER`:
  `registerFloor(n, { room(el, route), stop(), links, state })`, every key optional. `room` draws into a div under the
  floor's title on `#/floor/N`; it is shrunk to fit one screen (down to 70%). `stop` runs when the page changes.
  `links` are added to the floor's pages; `state` replaces the roadmap's state.
- Today / Finished (kept in localStorage): Today hatches partly built floors and draws floors not started as
  scaffolding; Finished lights every floor and window.
- The prompt on the building is the user's own text (marked `data-nonum`). Floors 3 to 5 hand it to Follow one word.

## The tapes (helper/icecore/replay.py, web/src/floor_tapes.js)
Floor 9's second room, `#/tapes`: two real coding agents around the same open model on the same task, replayed call by
call from the [Harness Leaderboard](https://huggingface.co/spaces/harness-hub/harness-leaderboard)'s public files
(Apache-2.0). Nothing runs: the runs happened on Hugging Face's servers.
- `PACKS` lists the runs icecore offers: release, task, model, and per run its path in the bucket and each file's size
  and sha256. Only this list ships; the files (about 0.6 MB for the first pack) are downloaded when the user clicks,
  into `<home>/data/replay/<release>/<trial id>/`, and kept only if size and sha256 match.
- A run is read from the board's own files, the same for every harness: the meter (`agent/hlb-meter.jsonl`: one line
  per model call, with the tokens the provider reported) and the record (`hlb-record.jsonl`: every request and answer,
  hash-chained; the chain is checked and a break is shown). The harness's trajectory (`agent/trajectory.json`, ATIF)
  only fills in the full text of tool results. `verifier/ctrf.json` gives the tests, shown only once the tape reaches
  the end.
- Routes: `GET /api/replay/packs`, `POST /api/replay/fetch` (a job, polled with `/api/job`), `POST /api/replay/remove`,
  `GET /api/replay/run?pack=&trial=`.
- The dock steps one call at a time, plays, or jumps to the end (⏭, End key). The address can say where to open:
  `#/tapes?at=end` (the last call, with the tests' verdict) or `#/tapes?at=7` (call 7). `parseRoute()` in `app.js`
  reads anything after `?` in the address as options (`r.query`, a `URLSearchParams`); the audit walks `#/tapes?at=end`.
- Cuts (compaction): `find_cuts()` finds the calls where the prompt fell by more than `CUT_FALL` (40%) and the record's
  message count `n` fell too; `cuts_kept()` adds what the harness sent instead: the first request's messages the record
  had not seen before, each with its role, capped at `KEPT_CAP` characters (the record writes a message once, so the
  system prompt it repeats is not among them). The page marks each cut with ❄ and a dashed line, shows the drop and the
  kept messages at that call (`tapeCutBox`), and "❄ next cut" / `#/tapes?at=cut` step from cut to cut. Rows scale to any
  length: no gap past 160 calls, one tool mark per call under 6 px.
- Numbers from a run's files are `rd` with the label "Read from the run's files" (`num()`'s optional label). Text from a
  run is shown as plain text (`esc`), never as HTML; `tests/test_floor_tapes.py` checks every run field the page uses.
