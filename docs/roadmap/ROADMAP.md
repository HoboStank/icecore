# icecore roadmap: local AI, one floor at a time

icecore started as a way to see inside one model file. This page plans how it grows into a full, end-to-end view of
local AI: everything that happens between "I have a PC and a file" and "is this answer any good?".

Think of local AI as a building with the front wall taken off. Each floor does one job. A prompt goes in at the
bottom and climbs to the top, and on each floor you can stop and look at what happened to it there.

![icecore as a building: twelve floors, from the machine at the bottom to evals at the top](cutaway.svg)

The picture is drawn by [`tools/make_roadmap.py`](../../tools/make_roadmap.py). To change a floor's state, edit its
`FLOORS` table and run `python tools/make_roadmap.py`.

**Update for 1.2.0 (11 Dec 2026):** every floor now has its own room in icecore's home screen, the building
(`#/floor/0` to `#/floor/11`), and the build order below is done. The short table shows today's state; the floor
details further down are the plan as it was read on 9 Dec, kept as written.

**Update for 1.3.0 (12 Dec 2026):** floor 9 has a second room, the tapes (`#/tapes`): two real coding agents around the
same open model on the same task, replayed call by call from the Harness Leaderboard's public runs. Floor 10's room can
turn the adapter past full strength, to double.

**Update for 1.4.0 (Dec 2026):** floor 2 has a second view, the shelf: icecore-engine's expert cache, drawn while it
writes. It needs an icecore-engine build with `GET /moe-cache`, which no icecore-engine release has yet.

**Unreleased (goal 4, the tapes grow):** a ⏭ button and the address `#/tapes?at=end` open the tapes at the end, on
the tests' verdict. Cuts (compaction, "agents forget on purpose"): ❄ on the call, how far the prompt fell, and what the
harness sent instead.

## Three rules

1. **One trace runs through every floor.** One prompt, followed all the way up. Every floor adds its own view of that
   same prompt, so the floors join up instead of being twelve separate lessons.
2. **Build a floor only when you need it.** The floors are a map, not a to-do list. Pick the next one because you
   want to understand it, not because it is next in the list.
3. **Real numbers only, as today.** Every new number is `read`, `measured` or `worked`, and says which
   ([ARCHITECTURE.md](../ARCHITECTURE.md)). A floor that can't get a real number says "not available on this
   machine".

## How each floor was checked

Every "already there" line below cites the file and line it comes from, read on 9 Dec 2026 at icecore commit
`427e564` and icecore-engine commit `692c9af`. A floor is marked missing only after a search of both repos found
nothing. The three states:

| State | Means |
|---|---|
| shown in icecore | a page shows it, with real numbers |
| partly shown | some of it is on a page, or the code has it but no page shows it |
| not started | a search of both repos found nothing for it |

## The floors

Short form first, then each floor in detail.

| # | Floor | Analogy | State | Where it lives today |
|---|---|---|---|---|
| 0 | The machine | the ground the building stands on | shown | floor 0 room (memory roads), Start page |
| 1 | The file | a warehouse of packed boxes | shown | floor 1 room (the warehouse), Explore, How it's stored, Quiz |
| 2 | Loading and placement | which boxes go on the desk, which stay in the cellar | shown | floor 2 room (desk and cellar), Start page (fit) |
| 3 | Prompt and chat template | the envelope your letter goes in | shown | floor 3 room (the envelope), Live marks template words |
| 4 | Tokenizer | cutting the letter into numbered bricks | shown | floor 4 room (numbered bricks), Follow one word, Live chips |
| 5 | The model | the factory floor | shown | Explore, Follow one word, Live; floor 5 room (looking back: attention) |
| 6 | KV cache and context | the notepad of everything said so far | shown | floor 6 room (the notepad, and a look inside it) |
| 7 | Next word and sampling | the dice roll at the end of the line | shown | floor 7 room (the dice tray, `#/dice`) |
| 8 | Runtime and serving | the shop counter | shown | floor 8 room (the counter), Live speeds |
| 9 | Apps on top: RAG, tools, agents | helpers who look things up and use tools | shown | floor 9 rooms (helpers in the shop; the tapes, `#/tapes`) |
| 10 | Changing a model: fine-tune, LoRA | the renovation crew | shown | floor 10 room (the renovation), Your project |
| 11 | Evals | the building inspector | shown | floor 11 room (the inspector) |

### 0. The machine

*Analogy: the ground. A tall building on soft ground sinks. A big model on a slow memory bus crawls.*

Already there:
- OS, CPU, RAM and disk, each `measured`: [`machine.py#L36-L199`](../../helper/icecore/machine.py#L36-L199).
- Cards from llama.cpp's own `--list-devices`, plus busy and temperature from NVML on NVIDIA:
  [`machine.py#L215-L381`](../../helper/icecore/machine.py#L215-L381). Shown on the Start page by `machineRows`:
  [`start.js#L26-L39`](../../web/src/start.js#L26-L39).

Missing (searched `bandwidth`, `GB/s`, `PCIe` in `helper/`, `web/src/`, `probe/`: no hits):
- Memory speed (bandwidth) of the card and of RAM, and the PCIe link between them.
- The link from bandwidth to speed: writing one word means reading every active weight once, so
  `words per second <= bandwidth / bytes read per word`. That is a `worked` number icecore could show next to the
  measured speed.

White-box idea: a "speed limit" bar on the Start page. Measured bandwidth on one side, the model's bytes per word on
the other, and the measured Live speed as a dot under the limit.

### 1. The file

*Analogy: a warehouse. Every box (tensor) has a label (name, shape, type) and is packed tight (quantized).*

Already there, and the deepest floor today:
- GGUF reader for header, metadata and tensor table: [`gguf.py#L294`](../../helper/icecore/gguf.py#L294).
- Byte-exact decoders for F32, F16, BF16, Q8_0, Q4_0/1, Q5_0/1, Q2_K to Q6_K, MXFP4, IQ4_NL, IQ4_XS, TQ2_0:
  [`dequant.py#L44-L279`](../../helper/icecore/dequant.py#L44-L279), one block at a time:
  [`dequant.py#L345`](../../helper/icecore/dequant.py#L345).
- "How it's stored": one real block, byte by byte, with each value's rounding step:
  [`storage.js`](../../web/src/storage.js), field layouts at [`storage.js#L6`](../../web/src/storage.js#L6).
- What kind of file it is (model, vision helper, MTP draft, imatrix, LoRA, control vector):
  [`classify.py#L58`](../../helper/icecore/classify.py#L58).
- The Quiz, built from the file's own header: [`quiz.js`](../../web/src/quiz.js).

Missing: making a quant yourself (F16 in, Q4_K out) and seeing what was lost. That belongs with floor 11, since
"what was lost" is an eval.

### 2. Loading and placement

*Analogy: a small desk and a big cellar. The card's memory is the desk: fast, small. RAM is the cellar: big, slow to
fetch from. Loading decides which boxes go on the desk.*

This floor is new. It was not in the first plan, but both repos already have a lot of it.

Already there:
- llama.cpp's own fit calculator, read row by row: model, context and working memory per device:
  [`fit.py#L17-L51`](../../helper/icecore/fit.py#L17-L51), drawn on the Start page:
  [`start.js#L117-L127`](../../web/src/start.js#L117-L127).
- Live starts with the settings the fit calculator chose: [`live.py#L46`](../../helper/icecore/live.py#L46).
- In icecore-engine: the expert cache, which keeps the most used experts on the card and fetches the rest from RAM
  without waiting for the CPU:
  [`src/llama-moe-cache.cpp#L1520-L1603`](https://github.com/HoboStank/icecore-engine/blob/28bc516f1120b66615ce99ce5c7d3f0324f4d858/src/llama-moe-cache.cpp#L1520-L1603) (the lookup of each layer),
  switched on by `--moe-cache-mib` and `--moe-cache-nopause`:
  [`common/arg.cpp#L2764-L2795`](https://github.com/HoboStank/icecore-engine/blob/692c9afa92301d84104afd8024959c9734dc03f8/common/arg.cpp#L2764-L2795).
  Its measured speeds are in [`experimental/MORE.md`](https://github.com/HoboStank/icecore-engine/blob/692c9afa92301d84104afd8024959c9734dc03f8/experimental/MORE.md#what-i-measured).
- The shelf (Dec 17): the engine hands out its cache as JSON, every slot's expert, age and class and the hit and miss
  counters ([`state_json`](https://github.com/HoboStank/icecore-engine/blob/28bc516f1120b66615ce99ce5c7d3f0324f4d858/src/llama-moe-cache.cpp#L1060-L1225), llama-server
  `GET /moe-cache`), and the floor 2 room draws it live while the engine writes:
  [`shelf.py#L42-L47`](../../helper/icecore/shelf.py#L42-L47) starts the engine with its own command.

Missing:
- No page shows which tables sit on the card and which in RAM. The fit rows are totals per device.
- Live's plates don't yet say "on the card" or "fetched" for the experts each word picks
  ([`live_explore.js`](../../web/src/live_explore.js)): Live runs the official llama.cpp, the shelf runs icecore-engine.

### 3. Prompt and chat template

*Analogy: the envelope. Your message goes inside an envelope with "From: user, To: assistant" written on it. The
model only ever sees the envelope.*

Also new: the first plan had it inside the tokenizer, but the code treats it as its own step.

Already there:
- The probe wraps the prompt with the model's own chat template, `llama_chat_apply_template`:
  [`icecore-probe.cpp#L916-L935`](../../probe/icecore-probe.cpp#L916-L935) for a trace and
  [`#L1499-L1528`](../../probe/icecore-probe.cpp#L1499-L1528) for Live.
- Live tells your words apart from the template's words and marks the template ones:
  [`live_explore.js#L344`](../../web/src/live_explore.js#L344), [`#L362-L366`](../../web/src/live_explore.js#L362-L366).

Missing: the template itself (the Jinja text in the file) and a side-by-side of "what you typed" and "what the model
read". Thinking on and off changes the envelope too ([`#L1524`](../../probe/icecore-probe.cpp#L1524)), which would be
a good first example.

### 4. Tokenizer

*Analogy: cutting a letter into numbered bricks. The model never sees letters, only brick numbers.*

Already there:
- `icecore-probe tokenize`: [`icecore-probe.cpp#L543`](../../probe/icecore-probe.cpp#L543), checked id for id
  against the official `llama-tokenize`: [`probe/check_tokenize.py`](../../probe/check_tokenize.py).
- Each token as a chip with its id: Follow one word [`follow.js#L59-L60`](../../web/src/follow.js#L59-L60), and the
  Live dock.
- The helper can call it ([`probe.py#L127`](../../helper/icecore/probe.py#L127)), but there is no `/api/tokenize`
  route ([`api.py`](../../helper/icecore/api.py) has none), so no page can ask "how does this text split?" on its own.

Missing: why a word splits where it does. The merges table and the vocabulary are in the file header; a page could
replay the merges for one word, step by step.

### 5. The model

*Analogy: the factory floor. Each layer is a work station; the word's numbers go in, get changed a little, and move
up to the next station.*

Already there, and shown in depth:
- Whole model, layer, part, expert and one neuron's weights: [`views_model.js#L15`](../../web/src/views_model.js#L15),
  [`views_layer.js#L22`](../../web/src/views_layer.js#L22), [`views_neuron.js#L21`](../../web/src/views_neuron.js#L21),
  block map from the header: [`arch.js`](../../web/src/arch.js), plain-English notes:
  [`content.js#L79-L91`](../../web/src/content.js#L79-L91).
- Follow one word: each layer's output size and the router's picks, read from llama.cpp's tensors:
  `cmd_trace` at [`icecore-probe.cpp#L873`](../../probe/icecore-probe.cpp#L873).
- Live: the experts each word wakes, word by word: [`live_explore.js`](../../web/src/live_explore.js).

Missing: attention. The probe watches only `router` and `out`
([`icecore-probe.cpp#L900-L911`](../../probe/icecore-probe.cpp#L900-L911)), so "which earlier words did this word
look at" is not shown. That view also explains floor 6, so it is worth doing with it.

### 6. KV cache and context

*Analogy: a notepad. Each word the model reads, it writes a short note about (a key and a value). For the next word
it reads the notepad instead of re-reading the whole chat. The notepad has a fixed number of pages: the context.*

Already there:
- The context's memory in MiB, per device, from the fit calculator: [`start.js#L121`](../../web/src/start.js#L121),
  [`fit.py#L28-L31`](../../helper/icecore/fit.py#L28-L31).
- A one-line explanation: [`content.js#L87-L88`](../../web/src/content.js#L87-L88).
- Live keeps the notepad between questions and only reads what is new:
  [`icecore-probe.cpp#L1540-L1549`](../../probe/icecore-probe.cpp#L1540-L1549), reported as `reused_tokens`
  ([`#L1641`](../../probe/icecore-probe.cpp#L1641)). It stops with "context full" at the end
  ([`#L1611`](../../probe/icecore-probe.cpp#L1611)).

Missing:
- A picture of the notepad filling: one cell per token per layer, coloured "reused", "new" and "free".
- The `worked` size per token: 2 (key and value) x layers with attention x key/value heads x head size x bytes. All
  of these are in the header, and floor 1 already reads them.
- What sliding-window and linear-attention layers do to it (they keep less). `content.js` already tells those layers
  apart ([`#L42`](../../web/src/content.js#L42), [`#L91`](../../web/src/content.js#L91)).

### 7. Next word and sampling

*Analogy: a dice roll. The model gives every possible next brick a chance. Sampling first throws out the long shots,
then rolls a weighted die. Temperature makes the die fairer or more lopsided.*

Already there:
- The real next-word chances, softmax over the whole vocabulary in float64 at temperature 1:
  [`icecore-probe.cpp#L1063-L1075`](../../probe/icecore-probe.cpp#L1063-L1075) (trace) and
  [`#L1332-L1349`](../../probe/icecore-probe.cpp#L1332-L1349) (Live), shown at
  [`live_explore.js#L578`](../../web/src/live_explore.js#L578).
- A full sampler chain in the probe: top-k 40, top-p 0.95, temperature, then a seeded die
  ([`icecore-probe.cpp#L1591-L1604`](../../probe/icecore-probe.cpp#L1591-L1604)).

Missing, and found only by reading the code:
- **Live never uses that chain.** The page sends no `temp` ([`live_explore.js#L213`](../../web/src/live_explore.js#L213)),
  the helper passes one on only when it is sent ([`live.py#L221-L222`](../../helper/icecore/live.py#L221-L222)), the probe's default is 0 ([`#L1483-L1484`](../../probe/icecore-probe.cpp#L1483-L1484)), and 0 means greedy
  ([`#L1592`](../../probe/icecore-probe.cpp#L1592)). So every Live answer today is "always take the top word".
- The chances shown are before sampling. Nothing shows what top-k and top-p cut, or how temperature reshapes them.

White-box idea: a "dice tray" in the Live panel. Four columns for one word: raw chances, after top-k, after top-p,
after temperature, then the die and the word it landed on. Each column can be real: llama.cpp's
`llama_sampler_apply` runs one sampler on a list of candidates, so the probe can run the chain one step at a time and
send each list.

### 8. Runtime and serving

*Analogy: the shop counter. The kitchen (model) can make one word at a time; the counter decides who is served, in
what order, and how fast the words reach the customer.*

Already there:
- The write loop, one word per `llama_decode`, streamed to the page: `cmd_live`
  [`icecore-probe.cpp#L1354`](../../probe/icecore-probe.cpp#L1354), the helper's side
  [`live.py#L106`](../../helper/icecore/live.py#L106), the API [`api.py#L201-L231`](../../helper/icecore/api.py#L201-L231).
- Measured writing speed, Live off and on: [`live.py#L430-L458`](../../helper/icecore/live.py#L430-L458).
- `llama-server` start and stop, for floor 2's shelf and a check tool: [`runner.py#L54`](../../helper/icecore/runner.py#L54).
- In icecore-engine: guessing ahead with an MTP helper file (speculative decoding), measured 304 against 219 words a
  second: [`MORE.md#guessing-ahead-mtp`](https://github.com/HoboStank/icecore-engine/blob/692c9afa92301d84104afd8024959c9734dc03f8/experimental/MORE.md#guessing-ahead-mtp).
  icecore already recognises those helper files ([`classify.py#L4-L6`](../../helper/icecore/classify.py#L4-L6)).

Missing: reading speed against writing speed as two separate numbers on screen, batching (several users at once),
the OpenAI-style API that chat apps talk to, and a view of guessing ahead (which guesses were kept).

### 9. Apps on top: RAG, tools, agents

*Analogy: helpers in the shop. One fetches pages from a filing cabinet before answering (RAG), one can use a
calculator (tools), one plans several steps (agent). All of them only ever add words to the envelope on floor 3.*

Not started. A search for `tool_call`, `retriev`, `rerank`, `agent` and `embedding model` in `helper/` and
`web/src/` found nothing.

The useful lesson here is that it all lands on floors 3 and 6: RAG and tools are more text in the prompt, and that
text costs notepad pages. So this floor is much easier to see once floors 3 and 6 have views.

### 10. Changing a model: fine-tune, LoRA

*Analogy: a renovation. A fine-tune repaints whole rooms; a LoRA adds a thin layer of new wallpaper on top of some
walls and leaves the walls as they were.*

Already there:
- "Your project": your file against its starting model, every changed table, byte for byte:
  [`diff.py#L84`](../../helper/icecore/diff.py#L84), [`project.js`](../../web/src/project.js).
- A LoRA adapter's target tables: [`diff.py#L59-L82`](../../helper/icecore/diff.py#L59-L82); LoRA and control
  vectors recognised: [`classify.py#L78-L90`](../../helper/icecore/classify.py#L78-L90).

Missing: training itself (no training code in either repo), and what a LoRA does to a word's path. Follow one word
with and without the adapter, side by side, would show it.

### 11. Evals

*Analogy: the building inspector. Not "does it look nice", but "measured against a list, does it pass".*

Not started for answer quality. What exists checks that icecore's own numbers are right, not that the model is good:
- Watching does not change the answer: every logit compared bit for bit
  ([`icecore-probe.cpp#L1040-L1050`](../../probe/icecore-probe.cpp#L1040-L1050)), and Live's four speed runs must
  write the same words ([`live.py#L443`](../../helper/icecore/live.py#L443)).
- The Quiz tests you, not the model ([`quiz.js#L1-L3`](../../web/src/quiz.js#L1-L3)).

Missing: perplexity on a fixed text (how surprised the model is by real writing), a small question set with known
answers, and the same set run on two files (a quant against its F16, a fine-tune against its base). That last one
joins floors 1, 10 and 11.

## What changed from the first plan

The first plan had ten floors. Reading the code changed three things:

1. **Two new floors: 2 (loading and placement) and 3 (prompt and chat template).** Both already have real code: the
   fit calculator and the engine's expert cache for 2, the template step and Live's template marking for 3. Leaving
   them out would hide work that already exists.
2. **The KV cache sits below sampling.** In one step the model reads and writes the notepad while it works, and the
   dice roll comes after. So the floors follow that order.
3. **Floors 1 and 5 are already built.** The first plan treated "the model" as the one finished floor. The file floor
   is just as deep (17 number types decoded byte by byte).

## What to build next

Done in 1.2.0: all of the steps below, so every floor has a room. Kept as the plan it was.

Build order is not floor order. This is the order that reuses the most of what already exists:

```mermaid
flowchart LR
    S["7: dice tray<br/>sampling made visible"] --> K["6: the notepad<br/>KV cache filling"]
    K --> A["5: attention<br/>which words it looked at"]
    A --> P["2: on the card or fetched<br/>expert cache on the plates"]
    P --> T["3 and 4: envelope and bricks<br/>template and tokenizer pages"]
    T --> E["11: the inspector<br/>first evals"]
```

1. **Floor 7, sampling. Smallest step, biggest surprise.** The probe already has the chain and the page already draws
   the chances. It needs a temperature control on the Live dock and the probe sending each step's list. You would see
   that today's Live is always greedy, and what changes when it is not.
2. **Floor 6, the KV cache.** The size per token is `worked` from the header, and Live already reports
   `reused_tokens`. A notepad strip under the Live dock that fills as words come in.
3. **Floor 5, attention.** It explains why the notepad exists, so it fits right after 6.
4. **Floor 2, placement.** This is where icecore-engine's expert cache becomes visible in icecore, which joins the two
   repos.
5. **Floors 3 and 4**, then **11**, then **9** and **10** as you need them.

The first plan said "the model's neighbours next". The code agrees, but says to start with sampling: it is the
cheapest to make real, and today's Live hides it.
