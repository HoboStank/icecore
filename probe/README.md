# icecore-probe

A small C++ program on llama.cpp's own library, at the pinned build `b13019`. It gives icecore the real numbers
that only the engine can give: the model's own tokens, the router's real expert picks, the size of each layer's
output, the real next-word scores, and real weight rows decoded with ggml's own decoders.

## How it is built (the way that was used)

**Linked against the shared libraries in the OFFICIAL release archives**, with headers from the llama.cpp source at
the same tag. Nothing of llama.cpp is compiled here.

- Headers: `git clone --depth 1 --branch b13019 https://github.com/ggml-org/llama.cpp` (only `include/` and
  `ggml/include/` are used).
- Libraries: the probe calls three of them, `llama`, `ggml` (backend loader, devices) and `ggml-base` (tensors,
  type decoders, the GGUF reader). The backends (CPU variants, CUDA, Vulkan) are loaded at run time from the same
  folder with `ggml_backend_load_all_from_path`, so one probe binary works with the official CPU, CUDA and Vulkan
  builds (checked on Windows with all three).
- Windows: the release zips carry DLLs but no import libraries. `CMakeLists.txt` makes them at configure time from
  each DLL's own export table: `dumpbin /exports` -> `.def` -> `lib /def /machine:x64` (MSVC's own tools). The API
  is declared `dllimport` (`LLAMA_SHARED`, `GGML_SHARED`), and the C runtime is the DLL one (`/MD`), like the
  release.
- Linux: links to `libllama.so`, `libggml.so`, `libggml-base.so` from the `ubuntu-x64` tarball; rpath `$ORIGIN` and
  `$ORIGIN/../llama`.
- The fallback in the plan (building llama.cpp at the tag with `GGML_BACKEND_DL`) was not needed.

Build on Windows (Visual Studio 2022 or its Build Tools with the C++ workload; uses its bundled CMake and Ninja):

    probe\build-windows.cmd [LLAMA_SRC] [LLAMA_LIB_DIR]
    (defaults: local\llama.cpp-src and local\llama\cpu; output probe\build\icecore-probe.exe)

Build on Linux:

    cmake -S probe -B probe/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC=... -DLLAMA_LIB_DIR=...
    cmake --build probe/build

### A stand-in card (test build only)
To test plans that split a model between a card and normal memory without using a card, llama.cpp's own
`ggml-rpc-server` (in the official CPU build) runs on 127.0.0.1. llama.cpp treats it as a card; the processor does the
work. A probe built with `-DICECORE_TEST_RPC=ON` connects to it when `ICECORE_TEST_RPC_PORT` is set. The released probe
is built without it and has no code that connects to anything. `tests/standin.py` starts and stops the server; the
tests that need it skip without this build.

    probe\build-windows.cmd "" "" test-rpc        (output build\probe-rpc\icecore-probe.exe)
    cmake -S probe -B build/probe-rpc -DICECORE_TEST_RPC=ON ...   (Linux, then cmake --build build/probe-rpc)

CI: `.github/workflows/probe.yml` downloads the release archive (sha256 checked), builds for Windows x64 and Linux
x64, checks `tokenize` against the release's own `llama-tokenize`, and uploads the binaries as workflow artifacts.

## Running it

The probe needs llama.cpp's libraries: put it next to them (`<home>/llama/`), or put that folder on `PATH` (Windows)
/ `LD_LIBRARY_PATH` (Linux). The backends are loaded from `--llama-dir DIR`, else env `ICECORE_LLAMA_DIR`, else the
folder llama's own library was loaded from. The helper does all this in `helper/icecore/probe.py`.

Every command prints one JSON object (or writes it to `--out FILE`). An error is
`{"ok": false, "command": ..., "error": "<plain message>"}` with exit code 1. `-v` shows llama.cpp's log on stderr.

When llama.cpp itself gives up (ggml's `GGML_ABORT`, for example on a CUDA error), the probe still answers, through
`ggml_set_abort_callback`, and then stops. That answer also has `"crash"` (`card`: this build can't run on this card;
`memory`; `other`), `"why"` (a few plain words) and `"engine_error"` (llama.cpp's own words). In `live` it is the last
event: `{"event": "error", "fatal": true, ...}`.

### `chat -m MODEL --file REQUEST.json`
The chat template at work (floor 3's room). REQUEST is `{"messages": [{"role", "content"}...]}`. Only the vocabulary
is loaded, not the weights. The messages are rendered twice, thinking on and off, by the same steps as a Live request:
`llama_chat_apply_template` with the file's template, then the empty think block for thinking off when `<think>` is one
special token. Each render is cut into tokens as Live does. It also lists every built-in llama.cpp template that gives
exactly the same text: llama.cpp recognises the file's template and writes the envelope with its own built-in copy, so
it does not run the file's Jinja text.

    {"ok", "command": "chat", "probe", "model", "arch", "n_vocab", "add_bos", "think_token", "template_chars",
     "builtin_same": [name...], "same_as",
     "renders": [{"think": true|false, "text", "how", "n_tokens", "tokens": [{"id", "piece", ("piece_hex"), "attr"}]}]}

`attr` is `control`, `user_defined`, `byte`, `unknown` or `normal`. The helper serves it as `POST /api/chat` and adds
`file_template`, the file's own template text.

### `eval -m MODEL --file JOB.json [-ngl N] [-c N] [--n-cpu-moe N] [-ot PLAN] [-fa auto]`
Floor 11, the inspector. JOB is `{"text": str, "questions": [{"id", "ask", "answer"}], "max": 48, "think": false, "top": 3}`.
It does two things:
- **Perplexity**: the text is read once, and each word's chance comes from the full softmax at temperature 1.
  Surprise is `-ln(chance)`, and perplexity is `exp(mean surprise)`. The first token is not scored.
- **Questions**: each one goes through the model's own chat template (thinking off, as in Live) and is answered
  greedily. Its known answer is also scored word by word (teacher forcing).

Grading is done by the helper (`POST /api/eval`), and the page says how.

    {"ok", "command": "eval", "probe", "model": {"path", "arch", "desc", "n_vocab", "n_params", "size_bytes"},
     "settings": {..., "max", "think", "top", "sampler"}, "load_ms",
     "perplexity": null | {"tokens_in_text", "cut_to_context", "scored", "nll_sum", "nll_mean", "ppl", "bos", "read_ms",
                           "how", "tokens": [{"i", "id", "piece", ("p", "nll", "rank", "entropy", "top")}]},
     "questions": [{"id", "ask", "prompt_how", "prompt_tokens", "answer", "reason", "write_ms",
                    "steps": [{"i", "id", "piece", "p", "margin", "entropy", "eog", "top"}],
                    "known": null | {"text", "nll_sum", "p_all", "split_how", "tokens": [...]}}]}

### `tokenize -m MODEL (-p TEXT | --file FILE)`
The model's own tokenizer with **`llama-tokenize`'s defaults**: BOS added when the model's `add_bos` flag asks for
it, special tokens parsed (`<|im_start|>` becomes one token), and `\n`-style escapes processed. `--no-bos`,
`--no-parse-special`, `--no-escape` change that. `--file` holds one text per line. Pieces are printed with special
tokens shown; a piece that is not whole UTF-8 (part of a character) also gets `piece_hex`.

### A model bigger than the card: `-ot PLAN` and `--n-cpu-moe N` (`trace` and `live`)
- `-ot "pattern=place,..."` is llama.cpp's own option (`--override-tensor`): a table whose name matches the pattern goes
  to that place; the first match wins. llama.cpp's fit calculator answers with such a plan when a model doesn't fit on
  the card, and Live passes it on unchanged. Places are the names of this build's memory types (`CPU`, `CUDA0`, ...).
- `--n-cpu-moe N`: the expert tables of the first N layers stay in normal memory. It becomes the same kind of list.
- `weights_on` in the answer (`trace`) and in the `ready` event (`live`) says where the tables really are, read from the
  loaded tensors that the graph uses in the discovery pass, not from the plan (`null` if there was no such pass).
  `tables` names every one of those tables under its place (a word table that is also the output table can be under two
  places). Floor 2 of the building (`web/src/floor_placement.js`) draws each table there. Probes before it send no `tables`:

      {"places": [{"name": "CUDA0", "system_memory": false, "tensors", "layer_tensors", "bytes"},
                  {"name": "CPU_Mapped", ...}],
       "tables": {"CUDA0": ["blk.0.attn_q.weight", ...], "CPU_Mapped": ["token_embd.weight", ...]},
       "plan": null | {"tensors": {"CPU_Mapped": ["blk.0.ffn_down_exps.weight", ...]}, "not_as_planned": []}}

  A plan's `CPU` means normal memory; llama.cpp picks the kind (`CPU_Mapped`, `CPU_REPACK`). `not_as_planned` lists
  tables the plan names that ended up somewhere else. `layer_tensors` counts the tables that belong to a layer: 0 in
  normal memory means every layer is on the card (llama.cpp always keeps the word table in normal memory).

### Reading the file instead of mapping it: `--load-mode MODE` (`trace`, `live`, `eval`, `lora`)
- llama.cpp's own option, with its names: `auto` (the default: map the file, unless a device can't), `none` (read the file
  into memory), `mmap`, `mlock`, `mmap+mlock`, `dio`. Any other name is a plain error: llama.cpp's own reader would stop
  the program.
- `settings.load_mode` in the answer (and in `live`'s `ready` event) says which was asked for. With `none`, `weights_on`
  shows `CPU` where a mapped load shows `CPU_Mapped`.
- The helper adds `--load-mode none` to these commands, and to llama-server, when `ICECORE_NO_MMAP=1` is set (#23).
  Probes before it don't know the option.

### `devices`
Every device llama.cpp finds: `{"name", "description", "type", "memory_free_bytes", "memory_total_bytes", "bus_id"}`.
`bus_id` is the card's PCI bus id from llama.cpp's device properties, like `0000:01:00.0`, or `null`. At b13019 the CUDA
build has it, and the Vulkan build when the driver offers `VK_EXT_pci_bus_info`. The helper uses it to tell cards with
the same name apart. The same list is in `trace` (`system.devices`) and `live` (`ready`).

### `trace -m MODEL -p PROMPT [-ngl N] [--top K] [--chat] [-c 2048] [-b 512] [-ub 512] [-fa auto] ...`
One prompt through the model with llama.cpp's eval callback (`cb_eval`). The prompt is used as given (no escapes;
`--file` reads it from a file byte for byte), tokenised like llama-server (BOS if the model asks, special tokens
parsed). `--chat` renders it first with `llama_chat_apply_template` (llama.cpp's built-in templates).

**It reads the prompt exactly the way llama-server does, and proves that looking changed nothing:**
- `--split server` (default): the prompt is cut into the same graph runs as llama-server b13019. For models whose
  memory cannot be rolled back (recurrent or hybrid layers, like Qwen4) or that use sliding-window attention (like
  Gemma 3), the server ends a batch 4 + n_ubatch and 4 tokens before the end (to save a checkpoint there), so the
  last 4 tokens are a run of their own. This matters: Qwen4's numbers depend on how the prompt is batched (one
  21-token prompt read in one batch gave a top probability of 0.53 to 0.55, read as 17 + 4 tokens 0.69).
  `--split none`: runs of n_ubatch tokens. `settings.graph_runs` lists the run sizes used.
- Output only at the last token (default, like llama-server), so llama.cpp runs the last layer for that token only
  and earlier tokens show `null` there. `--all-outputs` runs every token through the last layer (the full grid, as
  llama-expert-log does); the next-word numbers can then move slightly for batch-sensitive models.
- What is observed: each layer's output (`l_out-<layer>`; `l_last-<layer>` for `qwen4exp`) and the END of each
  router chain (the final router weights, after their reshape). The expert ids are read from the
  `ffn_moe_topk-<layer>` tensor through the sources of that end node, without observing it. Observing
  `ffn_moe_topk` itself splits the graph inside the fused top-k kernel and changes the result (on Qwen4, a 4-token
  batch went from 0.69 to 0.49); `--observe router-split,out` does it that way anyway (how llama-expert-log reads).
  A discovery pass (one token, nothing observed, then forgotten) finds the end node's name per layer.
- `observation_check`: the prompt is run a second time with the callback observing nothing and every logit of the
  last token is compared bit for bit with the traced run (`logits_identical`, `max_abs_logit_diff`). `next.top`
  comes from that unobserved run. `--no-check` skips it.
  With Vulkan and a model that is partly in normal memory, the two runs can differ in the last digit (seen: up to 0.000006 on
  scores around 27): llama.cpp's Vulkan backend joins some steps into one, and observing cuts those joins. With
  `GGML_VK_DISABLE_FUSION=1` they were the same.

What the numbers are:
- Router picks: the experts chosen for each token, in the router's order, and the weights from the last of
  `ffn_moe_weights`, `_softmax`, `_norm`, `_scaled` the graph has (the number each expert's output is multiplied
  by). Same names for `qwen3moe` and `qwen4exp` at b13019 (`build_moe_ffn`).
- Layer output size: the L2 norm (square root of the sum of squares, summed in float64) of one token's row of the
  layer output: n_embd values for most models; for `qwen4exp`, whose residual is hc copies wide, all n_embd x hc
  values (`out_values_per_token` says how many; it is measured on layer 0).
- Next words: the last token's logits, softmax over the whole vocabulary in float64 (temperature 1), top K by logit.
- `ran_on` is the buffer type the observed tensor lived in (for example `CUDA0`, `Vulkan0`, `CPU`).

Output shape:

    {"ok": true, "command": "trace", "probe": {"name", "version", "llama_build"},
     "model": {"path", "arch", "desc", "n_layer", "n_embd", "n_vocab", "n_expert", "n_expert_used",
               "recurrent_or_hybrid", "n_swa"},
     "settings": {"n_gpu_layers", "n_cpu_moe", "override_tensor", "n_ctx", "n_batch", "n_ubatch", "flash_attn", "threads", "chat",
                  "chat_template", "add_special", "parse_special", "split", "graph_runs": [int], "outputs",
                  "callback", "observe"},
     "system": {"backends_from", "system_info", "devices": [{"name", "description", "type",
                "memory_free_bytes", "memory_total_bytes", "bus_id"}]},
     "weights_on": see above,
     "prompt": str, "text": str (what was tokenised),
     "tokens": [{"i", "id", "piece", ("piece_hex")}],
     "layer_out_norm_is": str, "router_weights_are": str, "null_means": str,
     "layers": [{"layer", "out_tensor", "out_values_per_token", "ran_on",
                 "out_norm": [float | null per token],
                 "router": null (dense layer) | {"weights_tensor", "ran_on",
                                                 "experts": [[k ints] | null per token],
                                                 "weights": [[k floats] | null per token]}}],
     "next": {"after_token", "probs_are", "top": [{"id", "piece", ("piece_hex"), "logit", "logprob", "prob"}]},
     "observation_check": {"done", "logits_identical", "max_abs_logit_diff", "what"},
     "timing_ms": {"load", "decode", "note"}}

### `live -m MODEL [-ngl N] [-c 2048] [--observe router[,out]] [--no-callback] [--n-cpu-moe N] [-ot PLAN]`
Loads the model once, then answers requests one at a time: one JSON object per line on stdin, one JSON event per
line on stdout (flushed after every line). This is what icecore's Live mode reads from.

A request: `{"messages": [{"role", "content"}...]}` (rendered with `llama_chat_apply_template`) or `{"prompt": str}`
(used as given), plus `"max"` (new tokens, default 256), `"temp"` (0 = greedy, the default; above 0: top-k
`"top_k"` (default 40), top-p `"top_p"` (default 0.95), temperature, then the die, seeded with `"seed"`, default 1), `"top"` (next-word scores per step, default 5), `"read_picks"`
(default true: stream the picks of the prompt's tokens too) and `"think"` (default true; false adds the empty
`<think></think>` block llama-server's Qwen3 template adds for `enable_thinking: false`, when the model has that
token), and `"watch"` (default true; false runs this one request with the callback asking for nothing, so the engine
never stops at a router and no picks are sent: the "Live off" speed, measured in the same loaded process; the
`done` event says `"watched": false`). `{"quit": true}` ends it. At the end of stdin (the helper closed it, or
died), it ends too.

Events:

    {"event": "ready", "probe", "model": {..., "n_expert", "router_ends_found", "no_rollback"}, "settings", "devices",
     "weights_on", "tables_on", "load_ms"}
    {"event": "step", "phase": "read",  "pos", "token": {"id", "piece"}, "experts", "weights", ("out_norm")}
    {"event": "step", "phase": "read-end", "pos", "next": [{"id", "piece", "prob"}], "chosen": {"id", "piece"}}
    {"event": "step", "phase": "write", "pos", "token", "experts", "weights", ("out_norm"), "next", "chosen"}
    {"event": "done", "reason", "watched", "text", "prompt_how", "prompt_tokens", "reused_tokens",
     "memory": {"pos_min", "pos_max", "n_ctx", "state_bytes"}, "read": {"tokens", "decode_ms", "wall_ms", "tok_s"}, "write": {..., "wall_tok_s"}, "timing_is"}
    {"event": "error", "error"}

The `ready` event's `probe` says which live requests this probe knows beyond the basic ones: `"features": ["attn", "speed", "dice", "top_k_top_p", "kv"]`.

**The dice tray**: `{"dice": {"messages" | "prompt", "think": false, "top_k": 40, "top_p": 0.95, "temp": 0.8,
"seed": 1, "rolls": 1, "show": 200, "beyond": 12}}` reads the prompt (sharing memory with the last request, like an
answer), then runs llama.cpp's own samplers on the last token's scores, one at a time with `llama_sampler_apply` on
one candidate array, in the order Live's chain runs them: `top_k`, `top_p` (min_keep 1), `temp`, `dist`. It sends
what each one left, throws the same seeded die `rolls` times on fresh copies of what `temp` left, and runs llama.cpp's
greedy sampler on the same scores (what an answer with `temp` 0 writes). Nothing is written. Answer:

    {"event": "dice", "pos", "n_vocab", "settings": {...}, "chain": [sampler names], "top_p_ran",
     "sizes": {"vocab", "top_k", "top_p", "temp"}, "mass_top_k", "greedy": {"id", "piece", "at"},
     "cands": [{"id", "piece", "logit", "p_vocab", "p_topk", "kept_p", "logit_t", "p_final"}], "shown",
     "beyond": [{"id", "piece", "logit", "p_vocab"}], "rolls": [index into cands], "u": [float] | null, "u_check",
     "dice_ms"}
    {"event": "done", "reason": "dice", "prompt_tokens", "reused_tokens", "read": {...}}

- `cands`: what top-k kept, in llama.cpp's order (highest score first). `p_vocab`: the chance over the whole
  vocabulary at temperature 1 (float64, as `next`). `p_topk`: top-p's own chances (its softmax over what top-k kept),
  `null` when top-p did nothing (`top_p` 1). `kept_p`: top-p kept it. `logit_t`: the score after temperature
  (`"-inf"`: temperature 0 dropped it). `p_final`: the die's own chance (its softmax after temperature), from its
  first throw.
- `beyond`: the next words by score after top-k's cut. `mass_top_k`: the chance top-k kept, out of 1.
- `u`: the die's number for each throw, reproduced with a `std::mt19937` on the same seed and the same
  `uniform_real_distribution<double>` as `llama_sampler_dist_apply`, and sent only if it lands on llama.cpp's pick on
  every throw (`u_check` says which).
- The first throw is the word an answer with the same `temp`, `top_k`, `top_p` and `seed` writes first (tested:
  `tests/test_dice.py`).

- `experts` / `weights`: one list per layer, as in `trace` (`null` for a dense layer, and for the last layer of a
  prompt token whose scores were not asked for). A model without experts sends no `experts` key.
- The prompt is read in pieces of n_ubatch with scores for the last token only, then each new token is one decode,
  like llama-server. The memory of the tokens a request shares with the last one is kept (`reused_tokens`), except
  for models whose memory cannot be rolled back.
- `memory`: the notepad (KV cache and any running memory) after the answer. `pos_min` and `pos_max` are
  `llama_memory_seq_pos_min/max` of sequence 0 (-1 when empty), `state_bytes` is `llama_state_seq_get_size(ctx, 0)`:
  what llama.cpp would write to save this sequence (its notes, any running memory, and a little bookkeeping).
- `--observe` defaults to `router` here. `out` (layer output sizes) costs a lot when reading a long prompt (below).
- `decode_ms` is `llama_decode` plus synchronize only; `wall_ms` also counts scoring the next words, sampling and
  sending the lines.

The counter (floor 8): `{"speed": {...}}` times reading and writing apart, in the loaded process. Both are the same
call, `llama_decode`; only the number of tokens in one call differs. The `ready` event's `probe.features` lists
`"speed"` from icecore-probe 1.2.0.

    {"speed": {"sweep": {"text", "tokens": 256, "repeat": 1, ("sizes": [1, 2, ...])},
               "messages" | "prompt", "max": 64, "think": false}}

- `sweep`: the text (repeated until there are `tokens` tokens) read from an empty memory in pieces of each size, 1,
  2, 4 ... n_ubatch by default, with scores for the last token only. One warm-up pass first, not counted; the
  fastest of `repeat` passes is kept.
- `messages` / `prompt`: read the way Live reads (pieces of n_ubatch), then up to `max` tokens written greedily, one
  `llama_decode` each, every call timed on its own.
- Every time is `llama_decode` plus `llama_synchronize`, from `std::chrono::steady_clock`; the callback asks for
  nothing meanwhile. The memory is emptied before and after, so the next answer reads its whole prompt again.

Answer:

    {"event": "speed", "n_ubatch", "n_ctx", "timing_is",
     "sweep": {"tokens", "first_tokens", "repeat", "kept", "warmup_ms",
               "runs": [{"size", "calls", "decode_ms", "tok_s", "repeats_ms", "call_ms"}]},
     "serve": {"prompt_how", "prompt_tokens", "reason",
               "read": {"tokens", "calls", "decode_ms", "tok_s", "call_ms"},
               "write": {"tokens", "decode_ms", "tok_s", "call_ms", "words"}}}
    {"event": "done", "reason": "speed"}

What watching costs (RTX 5090, CUDA, b13019, `-c 4096`, greedy, 6 Dec 2026; tokens per second, decode only):

| | Qwen3 30B A3B Q4_K_M writing | reading 1738 tokens | Qwen3 0.6B Q8_0 writing | reading 1738 tokens |
| --- | ---: | ---: | ---: | ---: |
| `llama-bench` (tg256, pp1738) | 362 | 13324 | 845 | 49713 |
| `live --no-callback` | 355 | 12283 | 807 | 41205 |
| `live` (routers) | 178 | 10379 | 773 | 40726 |
| `live --observe router,out` | 161 | 1736 | 404 | 6332 |

Writing speeds are the mean of a 256-token and a 210-token (132 for 0.6B) answer. The three `live` settings wrote
the same answers, token for token, on all six requests. Watching the routers halves writing on the MoE model
because the callback splits the graph at every layer's router (48 stops per token); a dense model has no routers
to stop at.

#### The look-back table: `{"attn": {"messages": [...] | "prompt": str, "think": false, "word": -1}}`

One word's attention to every word before it, in every attention layer and every head (floor 5's room). `word` is a
token index; a negative one counts from the end, and it must be one of the first 512 tokens. The probe runs the text once
on a second, small context with flash attention off, since flash attention fuses the step and leaves no node to read.
It also sets `swa_full` so that cell i is token i in every layer. It reads the word's row of each `kq_soft_max-<layer>`
node, every head, through the eval callback. Live's own context and memory are not touched.

    {"event": "attn", "word", "prompt_tokens", "tokens": [{"i", "id", "piece"}...], "n_layer", "layers_seen",
     "layers": [{"il", "seen", "n_head", "n_kv", "visible", "first_visible", "mask_type", "outside", "sum_min",
                 "sum_max", "ran_on", "heads": [[share per earlier token]...]}...], "decode_ms", "attn_ms", ...}
    {"event": "done", "reason": "attn", ...}

- `visible` / `first_visible`: the cells the word's mask row leaves open (fewer than the word's position in a window layer).
- `outside`: the most any head gave to cells after the word. The mask makes it zero; it is sent so a page can check that.
- `sum_min` / `sum_max`: each head's row sum. It is 1, unless the model keeps an attention sink.
- The ready event's `probe.features` lists `attn`; the helper (`POST /api/live/attn`) checks it first.

#### Look inside the notepad: `{"kv": {"file": "<path>", "check": true}}`

The memory Live's context holds for the conversation right now (floor 6's room), as llama.cpp holds it. The probe asks
for sequence 0's saved bytes (`llama_state_seq_get_data`, the bytes llama-server writes when it saves a slot) and
reads them with llama.cpp b13019's own layout: `llama_kv_cache::state_write` (cells, then every layer's keys, then
its values, row by row or, with `v_trans`, column by column), `llama_memory_recurrent::state_write` (one cell, then
every recurrent layer's conv rows, PLE rows where the file has PLE, then its state), and the hybrid memories, which
write the attention part, then the recurrent part, then the indexer's keys. A window model writes two notepads, the
layers that keep every word first. Which layer is attention, recurrent or indexer comes from the file's own tables
(`attn_k`, `ssm_*`, `indexer.k_proj`). Every byte must be accounted for: a layout that leaves bytes over or runs short
is refused with the reason, and nothing is drawn.

The rows of every part go to `file`, one part after another, each row after row in the type llama.cpp stores
(F16, BF16 or F32, little-endian). A transposed value is put back row by row; no number is changed.

    {"event": "kv", "bytes", "file", "file_bytes", "layout", "pos_min", "pos_max", "cell_ext",
     "layers": {"attention", "indexer", "running", "total"},
     "sections": [{"kind": "kv" | "kv_k_only" | "recurrent", "cells", "n_layer", "v_trans", "bytes", "pos": [...]}],
     "parts": [{"group": "notes" | "index" | "summary", "what": "key" | "value" | "conv" | "ple_conv" | "state",
                "section", "slot", "il", "type", "rows", "cols", "row_bytes", "transposed", "offset",
                "min", "max", "mean_abs", "not_finite"}],
     "check": null | {...}, "read_ms", "all_ms", "source"}
    {"event": "done", "reason": "kv"}

- `il` is the model layer, `null` where the file alone doesn't say (the two notepads of a window model).
- `rows` are cells: one per word kept for notes (`sections[].pos` says which words), one for a running memory.

`check` proves the bytes are the live memory, then puts the memory back byte for byte (`memory_restored`):

- `second_way`: one more token (the BOS token, at `pos_max + 1`) is read while the eval callback catches each
  attention layer's last `Kcur-<il>` and `Vcur-<il>` (after RoPE, the tensors llama.cpp stores). Rounded to the stored
  type they must equal the new stored row exactly (`layers_equal` of `layers_checked`, `numbers_checked`), and every
  older row must be unchanged (`old_rows_unchanged`). Needs the callback (not `--no-callback`). With two notepads
  (a full one and a window one, e.g. Gemma 3) the saved bytes don't say which layer each slot is: each key slot is
  matched to the one caught layer whose keys it equals exactly, only as a clean one-to-one fit (`matched_by_value`;
  slots with no single match or a shared match count in `unmatched` and are not checked). The values of a matched
  slot are then compared on their own, so they stay an independent check.
- `reload`: the memory is wiped (`llama_memory_clear`), the bytes are loaded back (`llama_state_seq_set_data`) and the
  same token is read again: the scores must be identical (`scores_identical`, `max_diff`).
- `planted`: the first notes layer's keys, and the first running memory's state, zeroed before loading back: the
  scores must change (`scores_changed`).
- `planted_layout`: the bytes cut short, with extra bytes, the cells read with the wrong extra-position rule, and the
  wrong kind of memory: the reader must refuse each (`refused`, `why`).
- The ready event's `probe.features` lists `kv`; the helper (`POST /api/live/kv`, rows from `GET /api/live/kv/part`)
  checks it first.

### `roads [--type q4_K] [--mib 512]`
The memory roads (floor 0). No model is loaded. On each device a table of `--type` (the open model's biggest
storage type) times one column, rows of 4096 numbers, about `--mib` MiB in all: the very step writing one word is
made of, run with `ggml_backend_graph_compute` and timed. For a card the link is timed too (`ggml_backend_tensor_set`
and `ggml_backend_tensor_get`). The processor is timed with llama.cpp's default thread count (what Live uses, since
Live never passes `--threads`) and again with every thread.

    {"ok": true, "command": "roads", "type": "q4_K", "row_values": 4096, "live_threads", "all_threads",
     "devices": [{"name", "description", "type", "read": {"bytes", "runs", "threads", "best_ms", "median_ms",
                  "gb_s_best", "gb_s_median"}, "read_all_threads" (processor), "link": {"to_card", "from_card"} (card)}]}

`tables_on` in the `ready` event lists every table the graph used, by the place it was read from.

### `weights -m MODEL -t TENSOR --rows i,j,...`
Real rows of a tensor straight from the file (the GGUF header is read with ggml's `gguf` reader; no model load),
decoded with `ggml_get_type_traits(type)->to_float` (F32 copied as is). A row is `ne0` values; rows count across
the other dimensions. Floats are printed with `%.9g`, which gives every float32 back exactly.

### `check [--backend CUDA] [--seconds 120] [--why FILE]`
Can this llama.cpp build really compute on the card? No model needed. `llama-server --list-devices` can't tell: it only
asks the driver for the card's name, and the build's own code is first loaded at the first calculation. `check` runs
one small graph (get_rows, a Q4_0 mul_mat, add, soft_max) on every card of that backend through ggml's normal path, and
compares the result with the CPU's. The start scripts run it before they call the CUDA build ready.

- Exit code 0: it computes (`devices`: each card's `ms` and `max_rel_diff_from_cpu`). 1: it can't, or it gave no answer
  within `--seconds` (a watchdog thread ends it). 3: this says nothing about the build (the card's memory is full, or no
  card was found). Anything else: it crashed, so there is no answer at all.
- `--why FILE`: the reason on one line, in characters that mean nothing to cmd or bash.
- `ICECORE_TEST_CARD_CHECK=fail|crash|hang|memory` (tests only) makes it end that way.

Why it matters at b13019: the official CUDA 13.5 files hold ready machine code for sm_86, sm_89, sm_103, sm_120a and
sm_121a only. For sm_75 (Turing), sm_80 and sm_90 they hold PTX 9.5, which a driver older than CUDA 13.5 refuses ("the
provided PTX was compiled with an unsupported toolchain"). Older cards have nothing. Read with `cuobjdump --list-elf` and
`--list-ptx`; Windows and Linux are the same.

### `lora -m MODEL --file JOB.json [-ngl N] [-c N] [--n-cpu-moe N] [-ot PLAN] [-fa auto]`
Floor 10, the renovation. JOB is `{"lora": "/path/adapter.gguf", "prompt": str, "scales": [0, 1], "max": 40, "top": 5}`.
The adapter is loaded once with `llama_adapter_lora_init`; before each run `llama_set_adapters_lora` sets its scale
(scale 0 takes it off the context, so that run is the base model exactly). Scale 0 always runs, even if not asked.
- **Answers**: at each scale the prompt (as given, with the start token the model asks for) is answered greedily.
- **The same words**: every scale reads the base model's answer in one pass and scores each of its words.

    {"ok", "command": "lora", "probe", "model": {"path", "desc", "n_vocab"},
     "adapter": {"path", "load_ms", "meta": {key: value as text}}, "settings": {..., "max", "top", "sampler", "how"},
     "load_ms", "prompt": [{"i", "id", "piece"}],
     "runs": [{"scale", "text", "reason", "ms", "steps": [{"i", "id", "piece", "p", "entropy", "top"}]}],
     "same_words": null | [{"scale", "words": [{"i", "id", "piece", "p", "rank", "top"}]}]}

## Checks
- `probe/check_tokenize.py`: 15 varied sentences against `llama-tokenize` (M1-4): 30 of 30 on a BPE model
  (Qwen4) and a SentencePiece model (Gemma 3), and 30 of 30 on llama.cpp's own vocab files (qwen2, llama-spm).
- M4-1, router picks against the lab's `llama-expert-log` (Qwen4, CUDA, same prompts and settings): the probe's
  source built against the same engine as `llama-expert-log` matches it pick for pick (30720 of 30720, router
  weights equal). The official b13019 build routes 66% of token-layer cells the same as that older engine
  (59b7165): llama.cpp changed its CUDA small-batch matmul kernels in between, layer outputs differ from layer 0 on
  (relative 1.8e-4), and the first flip per token is almost always the lowest-ranked of the 8 picks (a near-tie).
  So picks are only comparable within one llama.cpp build; the probe states its build in every answer.
  (Run then the way llama-expert-log reads: `--split none --all-outputs --observe router-split,out`.)
- L-1, `live` against `trace` (Qwen3 30B A3B, CUDA, greedy): a one-token prompt and 30 written tokens, against
  `trace -b 1 -ub 1 --all-outputs` of the same text (so both runs do one token per decode): 1488 of 1488
  token-layer cells pick the same 8 experts in the same order, router weights within 5e-5 (live prints 4
  significant digits). Two `live` runs of the same request are identical. Batching changes the picks, as in M4-1:
  `trace` of one 31-token text read in one batch and one token per decode agree on 83% of cells; a `live` answer
  whose 7-token prompt was read in one batch agrees with a one-batch `trace` of the whole text on 80%. So a
  replay shows the picks of that run, which a later one-batch trace of the same words need not repeat.
- `tests/test_probe.py`: version, errors, tokenize, weights against the `gguf` package (max difference 0), a CPU
  trace; a MoE trace with `ICECORE_TEST_MOE=1`. Skips when the probe, the libraries or the models are missing.
