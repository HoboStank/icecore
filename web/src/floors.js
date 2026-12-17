"use strict";
// The building: local AI as twelve floors with the front wall off, from the machine at the bottom to evals on the roof.
// This file is the floor table (docs/roadmap/ROADMAP.md) and the one place a new floor plugs in. building.js draws it.
//
// A floor module plugs in with one call, from its own file, loaded after this one (tools/build.py JS_ORDER):
//   registerFloor(7, {
//     room(el, route) { ... },   // draw the floor's own room into el (a div on #/floor/7, below the floor's title,
//                                // as wide as the page; it shrinks to fit one screen, down to 70%); optional
//     stop() { ... },            // called when the page changes; optional
//     info(panel) { ... },       // inside the floor: add to the right-hand panel after it is drawn (before its tabs); optional
//     links: [["Dice tray", "#/dice"]],   // pages this floor opens, added to the floor's own list; optional
//     state: "shown",            // "shown" | "partly" | "none": how far the floor is built today; optional
//   });
// Without a room, the floor's page shows what already exists (with links to those pages) and what is not built yet.

// what "today" means on a floor: every "partly" and "none" was checked against both repos (ROADMAP.md, "How each
// floor was checked"), at icecore 427e564 and icecore-engine 692c9af
const FLOOR_STATE = {
  shown: { label: "shown in icecore", short: "shown", tip: "A page shows this floor, with real numbers." },
  partly: { label: "partly shown", short: "partly", tip: "Some of this floor is on a page, or the code has it but no page shows it yet." },
  none: { label: "not started", short: "not started", tip: "A search of both repos found nothing for this floor yet." },
};

// text in name/an/analogy/see is plain; the code and next lists are HTML (names with digits wrapped in nm())
// the code each floor already stands on: shown as plain text (icecore works offline, so these are not web links)
// path#Lstart-Lend, as cited in docs/roadmap/ROADMAP.md
const FLOORS = [
  { n: 0, name: "The machine", short: "Machine", an: "the ground the building stands on", state: "partly",
    analogy: "The ground. A tall building on soft ground sinks; a big model on a slow memory road crawls.",
    see: "Your card, your RAM and the roads between them. Writing one word means reading every weight the word uses once, so the memory road sets a speed limit.",
    links: [["Start: your machine", "#/start"]],
    code: [["OS, CPU, RAM and disk, each measured", "helper/icecore/machine.py#L37-L200"],
      ["Cards from llama.cpp's own list, NVML busy and heat", "helper/icecore/machine.py#L216-L426"],
      ["Drawn on the Start page", "web/src/start.js#L26-L39"],
      ["The memory roads, timed", "probe/icecore-probe.cpp#L3168-L3296"]],
    next: ["Heat and clocks while Live writes: does the card slow down when it gets hot?",
      "Disk speed while a model loads, next to the load time Live measures"] },
  { n: 1, name: "The file", short: "File", an: "a warehouse of packed boxes", state: "shown",
    analogy: "A warehouse. Every box (tensor) has a label (name, shape, type) and is packed tight (quantized).",
    see: "The model file's own header: every table's name, shape and storage type, and real blocks decoded byte by byte.",
    links: [["Explore the model", "#/model"], ["How it's stored", "#/storage"], ["Quiz", "#/quiz"]],
    code: [["GGUF reader: header, metadata, tensor table", "helper/icecore/gguf.py#L294"],
      ["Byte-exact decoders, one block at a time", "helper/icecore/dequant.py#L44-L279"],
      ["How it's stored: field layouts", "web/src/storage.js#L6"],
      ["What kind of file it is", "helper/icecore/classify.py#L58"]],
    next: [`Make a quant yourself (${nm("F16")} in, ${nm("Q4_K")} out) and see what was lost: joins the inspector on the roof`,
      "The metadata itself, entry by entry, beside the table labels"] },
  { n: 2, name: "Loading and placement", short: "Loading", an: "the desk and the cellar", state: "partly",
    analogy: "A small desk and a big cellar. The card's memory is the desk: fast and small. RAM is the cellar: big, slow to fetch from.",
    see: "What goes on the card and what stays in RAM. llama.cpp's own fit calculator answers it per device.",
    links: [["Start: what fits", "#/start"]],
    code: [["llama.cpp's fit calculator, row by row", "helper/icecore/fit.py#L38-L72"],
      ["Fit drawn on the Start page", "web/src/start.js#L117-L127"],
      ["Live starts with the fit calculator's settings", "helper/icecore/live.py#L76"],
      ["The engine's expert cache: each layer's lookup (icecore-engine)", "src/llama-moe-cache.cpp#L1490-L1573"],
      ["The cache's shelf, handed out as JSON (icecore-engine)", "src/llama-moe-cache.cpp#L1060-L1195"],
      ["The shelf, watched while it writes", "helper/icecore/shelf.py#L42-L47"]],
    next: ["The shelf's hits and misses lit on Live's plates too: on the card, or fetched",
      "How fast the cellar is: the measured trip time per word (with the machine floor's memory road)"] },
  { n: 3, name: "Prompt and chat template", short: "Template", an: "the envelope your letter goes in", state: "partly",
    analogy: "The envelope. Your message goes inside an envelope that says who is talking. The model only ever reads the envelope.",
    see: "The chat template wraps your words with markers for who is speaking. Live already marks those template words.",
    links: [["Live: template words marked", "#/model"], ["Follow one word, as a chat message", "#/follow"]],
    code: [["The probe applies the model's own template (trace)", "probe/icecore-probe.cpp#L1054-L1073"],
      ["The same for Live", "probe/icecore-probe.cpp#L2312-L2341"],
      ["Live tells your words from the template's", "web/src/live_explore.js#L365-L369"]],
    next: ["Several turns: how the envelope grows over a whole chat", "Tool calls and system prompts in the envelope (with the helpers floor)"] },
  { n: 4, name: "Tokenizer", short: "Tokenizer", an: "cutting the letter into numbered bricks", state: "partly",
    analogy: "Cutting the letter into numbered bricks. The model never sees letters, only brick numbers.",
    see: "Your text cut into tokens, each a number in the file's vocabulary. Follow one word shows them as chips.",
    links: [["Follow one word: token chips", "#/follow"], ["The tokenizer in the file", "#/model/tokenizer"]],
    code: [["icecore-probe tokenize", "probe/icecore-probe.cpp#L617"],
      ["Checked id for id against llama-tokenize", "probe/check_tokenize.py"],
      ["Token chips in Follow one word", "web/src/follow.js#L82-L83"]],
    next: ["Why a word splits where it does: replay its merges, pair by pair"] },
  { n: 5, name: "The model", short: "Model", an: "the factory floor", state: "shown",
    analogy: "The factory floor. Each layer is a work station: the word's numbers go in, get changed a little, and move up to the next.",
    see: "The whole model, one layer, one part, one expert, one neuron's weights. Live lights up the experts each word really wakes.",
    links: [["Explore the model", "#/model"], ["Follow one word", "#/follow"]],
    code: [["Whole model view", "web/src/views_model.js#L15"], ["Layer view", "web/src/views_layer.js#L22"],
      ["One neuron's weights", "web/src/views_neuron.js#L21"], ["The trace: cmd_trace", "probe/icecore-probe.cpp#L1021"],
      ["Live: the experts each word wakes", "web/src/live_explore.js"],
      ["Attention: one word's look-back, every layer and head", "probe/icecore-probe.cpp#L1606-L1686"]],
    next: ["Attention over a whole answer, word by word, as Live writes it"] },
  { n: 6, name: "KV cache and context", short: "KV cache", an: "the notepad", state: "partly",
    analogy: "A notepad. For each word the model writes a short note (a key and a value). For the next word it reads the notepad instead of the whole chat.",
    see: "How much notepad your context costs on each device, and Live reusing the notepad between questions.",
    links: [["Start: context memory", "#/start"], ["Live: reused words", "#/model"]],
    code: [["Context MiB per device", "web/src/start.js#L121"], ["From the fit calculator", "helper/icecore/fit.py#L49-L52"],
      ["Live keeps the notepad between questions", "probe/icecore-probe.cpp#L2353-L2362"],
      ["Reported as reused_tokens", "probe/icecore-probe.cpp#L2458"]],
    next: ["The notepad filling: one cell per word per layer, reused, new and free", "Its size per word, worked out from the header",
      "What window and fast-memory layers do to it (they keep less)"] },
  { n: 7, name: "Next word and sampling", short: "Sampling", an: "the dice roll", state: "partly",
    analogy: "A dice roll. The model gives every next brick a chance. Sampling throws out the long shots, then rolls a weighted die.",
    see: "The dice tray: the real chances, what top-k and top-p throw out, how temperature reshapes the rest, and the roll.",
    links: [["The dice tray", "#/dice"], ["Next-word chances", "#/model/next"], ["Live: next-word box", "#/model"]],
    code: [[`Real next-word chances, ${nm("float64")} softmax (Live)`, "probe/icecore-probe.cpp#L1464-L1484"],
      ["A full sampler chain in the probe", "probe/icecore-probe.cpp#L2404-L2417"],
      ["Live sends no temperature, so it always takes the top word", "web/src/live_explore.js#L216"],
      ["The dice tray: each sampler, one at a time, on the real scores", "probe/icecore-probe.cpp#L2086-L2263"]],
    next: ["A temperature control for Live's own answers (the dice tray writes with your dials, Live still takes the top word)",
      "Other samplers llama.cpp has (min-p, repetition penalties), in the dice tray"] },
  { n: 8, name: "Runtime and serving", short: "Serving", an: "the shop counter", state: "partly",
    analogy: "The shop counter. The kitchen makes one word at a time; the counter decides who is served and how fast the words reach you.",
    see: "The write loop, one word at a time, streamed to the page, and its speed measured on your PC.",
    links: [["Live: measured speed", "#/model"]],
    code: [["The write loop, one word per decode", "probe/icecore-probe.cpp#L2421-L2446"],
      ["The helper's side", "helper/icecore/live.py#L159"], ["Measured writing speed", "helper/icecore/live.py#L611-L639"],
      ["Guessing ahead, measured (icecore-engine)", "experimental/MORE.md"],
      ["Reading and writing, timed apart", "probe/icecore-probe.cpp#L1736-L1866"]],
    next: ["Several users at once (batching), measured with real parallel requests", "Guessing ahead: which guesses were kept",
      "The time after each call: choosing the word and sending it to the page"] },
  { n: 9, name: "Helpers: notes, tools, agents", short: "Helpers", an: "helpers in the shop", state: "shown",
    analogy: "Helpers in the shop. One fetches pages from a filing cabinet, one uses a calculator, one plans steps. All they do is add words to the envelope.",
    see: "Retrieval, tool calls and agent steps, each drawn as the extra text it puts in the envelope, and what that costs on the notepad.",
    links: [["Helpers in the shop: one question, four ways", "#/floor/9"]],
    code: [["What Live reports after each step", "probe/icecore-probe.cpp#L2451-L2467"], ["The messages go to Live as they are", "helper/icecore/live.py#L264-L300"]],
    next: ["Real tool calls in the model's own template format (its tools section), not a plain-text rule", "A bigger filing cabinet searched by meaning (embeddings), not shared words"] },
  { n: 10, name: "Changing a model: LoRA", short: "LoRA", an: "the renovation crew", state: "shown",
    analogy: "A renovation. A fine-tune repaints whole rooms; a LoRA adds a thin layer of wallpaper on some walls and leaves the walls as they were.",
    see: "Your fine-tune or LoRA against its starting model: every changed table, byte for byte.",
    links: [["The renovation: the adapter at three strengths", "#/floor/10"], ["Your project", "#/project"]],
    code: [["The adapter loaded and turned up, in llama.cpp", "probe/icecore-probe.cpp#L2767-L2948"],
      ["Every changed table, byte for byte", "helper/icecore/diff.py#L84"], ["A LoRA's target tables", "helper/icecore/diff.py#L59-L82"],
      ["LoRA files recognised", "helper/icecore/classify.py#L78-L90"]],
    next: ["Two adapters at once, each at its own strength", "Train a tiny adapter on this PC and watch the loss fall"] },
  { n: 11, name: "Evals", short: "Evals", an: "the building inspector", state: "none",
    analogy: "The building inspector. Not “does it look nice”, but “measured against a list, does it pass”.",
    see: "How surprised the model is by real writing, and a question set run on two files side by side.",
    links: [["Quiz (it tests you, not the model)", "#/quiz"]],
    code: [["Watching never changes the answer: every logit compared", "probe/icecore-probe.cpp#L1178-L1188"],
      ["The Quiz tests you, not the model", "web/src/quiz.js#L1-L3"]],
    next: ["Your own question sets, saved with your project", "Longer texts, scored in windows the size of the context"] },
];
// the order the roadmap suggests building in (ROADMAP.md, "What to build next")
const BUILD_ORDER = [7, 6, 5, 2, 3, 4, 11];
// the files of icecore-engine, not icecore
const ENGINE_FILES = ["src/llama-moe-cache.cpp", "experimental/MORE.md"];

// a floor module calls this (see the top of this file)
const FLOOR_MODS = {};
function registerFloor(n, mod) {
  const f = FLOORS[n];
  if (!f) throw new Error("no floor " + n);
  FLOOR_MODS[n] = mod || {};
  if (mod && mod.state && FLOOR_STATE[mod.state]) f.state = mod.state;
  if (mod && Array.isArray(mod.links)) for (const l of mod.links) if (!f.links.some(x => x[1] === l[1])) f.links.unshift(l);
  if (mod && typeof mod.stop === "function") STOPPERS.push(view => { if (view !== "floor") mod.stop(); });
}
const floorHasRoom = n => !!(FLOOR_MODS[n] && typeof FLOOR_MODS[n].room === "function");

// ---- real numbers for each floor, from the open model (read / worked) or this machine (measured) ----
const lb = t => `<span data-nonum="label">${t}</span>`;
const fGB = b => (b / 1e9).toFixed(2) + " GB";

// bytes of weights one word reads: every table except the expert tables and the lookup tables, plus the used share of
// the experts, plus one row of each lookup table (same split as arch.js's active numbers)
function bytesPerWord(M) {
  let base = 0, exps = 0, rows = 0;
  const parts = [];
  for (const t of M.tensors) {
    if (/_exps/.test(t.name)) exps += t.bytes;
    else if (/^(token_embd|per_layer_token_embd)\./.test(t.name)) {
      const r = t.shape[t.shape.length - 1];
      rows += t.bytes / r;
      parts.push(`${t.name}: ${fmt(t.bytes)} bytes ÷ ${fmt(r)} rows`);
    } else base += t.bytes;
  }
  const used = M.moe && M.moe.nUsed ? exps * M.moe.nUsed / M.moe.nExpert : exps;
  const total = base + used + rows;
  const sum = `every table a word passes through: ${fmt(base)} bytes` +
    (exps ? ` + the experts' ${fmt(exps)} bytes × ${M.moe && M.moe.nUsed ? `${M.moe.nUsed} used ÷ ${M.moe.nExpert}` : "all"} = ${fmt(Math.round(used))}` : "") +
    (rows ? ` + one row of each lookup table (${parts.join("; ")}) = ${fmt(Math.round(rows))}` : "") +
    ` → ${fmt(Math.round(total))} bytes. All sizes read from the file's tensor table.`;
  return { total, sum };
}
// layers that keep notes (attention layers), and those with a running memory instead
function notepadLayers(M) {
  const attn = M.layers.filter(L => L.mixer === "attention").length;
  const lin = M.layers.filter(L => L.mixer === "linear").length;
  return { attn, lin };
}
function templateLen(M) {
  const t = M.meta["tokenizer.chat_template"];
  if (typeof t === "string") return t.length;
  if (t && typeof t === "object" && typeof t.string_len === "number") return t.string_len;
  return null;
}
function mergesLen(M) {
  const m = M.meta["tokenizer.ggml.merges"];
  return m && (m.array_len || (Array.isArray(m) ? m.length : null)) || null;
}
function liveSpeed() {
  const sp = typeof LX !== "undefined" && LX.state && LX.state.speeds;
  const x = sp && sp.live_off;
  return x && x.value != null ? x : null;
}

// trace(M): the short line on the ice core strip; cap(M, p): one floor's step of the walk ("Follow the prompt up");
// (p: the building's prompt, as HTML). facts(M): what the floor's page shows from the open model. Each returns HTML in which every number says its kind.
const FLOOR_REAL = {
  0: {
    trace: M => `${wk(fGB(bytesPerWord(M).total), bytesPerWord(M).sum)} read per word`,
    cap: M => `Before anything else, your prompt needs ground to stand on. Every word the model writes reads about
      ${wk(fGB(bytesPerWord(M).total), bytesPerWord(M).sum)} of weights through the memory road, so how fast this machine
      moves bytes sets the speed limit.`,
    facts: M => {
      const mc = STATE.machine;
      const pick = (o, k) => o && o[k] && typeof mval === "function" ? mval(k, o[k]) : null;
      const ram = mc && mc.ram ? pick(mc.ram, "total_bytes") || pick(mc.ram, "total_mib") : null;
      const cpu = mc && mc.cpu ? pick(mc.cpu, "name") : null;
      const g = mc && Array.isArray(mc.gpus) && mc.gpus[0];
      const card = g ? [pick(g, "name"), pick(g, "total_mib")].filter(Boolean).join(", ") : mc ? pick(mc, "gpus_note") : null;
      const why = API.online ? "measuring this machine…" : "start icecore to measure this machine";
      return [["Weights read per word", wk(fGB(bytesPerWord(M).total), bytesPerWord(M).sum)],
        ["Memory (RAM)", ram || na(why)], ["Graphics card", card || na(why)], ...(cpu ? [["Processor", cpu]] : [])];
    },
  },
  1: {
    trace: M => `${rd(fGB(M.fileBytes), `the file's size on disk: ${fmt(M.fileBytes)} bytes`)}, ${rd(fmt(M.tensors.length), "entries in the file's tensor table")} tables`,
    cap: M => `The answer to your prompt is already in here somewhere: ${rd(fmt(M.tensors.length), "entries in the file's tensor table")} packed tables,
      ${rd(fGB(M.fileBytes), `the file's size on disk: ${fmt(M.fileBytes)} bytes`)}, every one listed in the file's own header.`,
    facts: M => [["File size", rd(fGB(M.fileBytes), `the file's size on disk: ${fmt(M.fileBytes)} bytes`)],
      ["Tables", rd(fmt(M.tensors.length), "entries in the file's tensor table")],
      ["Storage types", rd(fmt(Object.keys(M.typeStats).length), "the different type names in the tensor table: " + Object.keys(M.typeStats).join(", "))]],
  },
  2: {
    trace: M => M.moe && M.moe.nUsed ? `${rd(fmt(M.moe.nUsed), M.KN("expert_used_count"))} of ${rd(fmt(M.moe.nExpert), M.KN("expert_count"))} experts: on the desk?`
      : `${rd(fGB(M.fileBytes), "the file's size on disk")} to place`,
    cap: M => M.moe && M.moe.nUsed ? `Each word wakes ${rd(fmt(M.moe.nUsed), M.KN("expert_used_count"))} of ${rd(fmt(M.moe.nExpert), M.KN("expert_count"))}
      experts in every layer. If they sit on the desk (the card's memory) that's quick; if they wait in the cellar (RAM), they have to be fetched.`
      : `All ${rd(fGB(M.fileBytes), "the file's size on disk")} of the file has to be placed: on the desk (the card's memory) if it fits, in the cellar (RAM) if it doesn't.`,
    facts: M => [["Experts each word wakes", M.moe && M.moe.nUsed ? `${rd(fmt(M.moe.nUsed), M.KN("expert_used_count"))} of ${rd(fmt(M.moe.nExpert), M.KN("expert_count"))} per layer` : lb("no experts: every word uses every table")],
      ["What fits on this machine", API.online ? lb("llama.cpp's fit calculator, on the Start page") : na("start icecore: the fit calculator runs on this machine")]],
  },
  3: {
    trace: M => templateLen(M) ? `sealed in a ${rd(fmt(templateLen(M)), "length of tokenizer.chat_template in the file")}-character envelope` : "sealed in an envelope",
    cap: (M, p) => `“${p}” never reaches the model bare. It is sealed in the model's own chat template${templateLen(M) ?
      ` (${rd(fmt(templateLen(M)), "length of tokenizer.chat_template in the file")} characters of it in this file)` : ""}, with markers for who is talking.`,
    facts: M => [["Chat template in the file", templateLen(M) ? `${rd(fmt(templateLen(M)), "length of tokenizer.chat_template")} characters` : na("this file has no tokenizer.chat_template")]],
  },
  4: {
    trace: M => M.vocab ? `cut into bricks: ${rd(fmt(M.vocab), M.vocabHow)} kinds` : "cut into numbered bricks",
    cap: M => `The envelope is cut into bricks. Each brick is one of ${M.vocab ? rd(fmt(M.vocab), M.vocabHow) : na("the file doesn't say")} in the vocabulary,
      and its number is all the model ever gets.`,
    facts: M => [["Vocabulary", M.vocab ? `${rd(fmt(M.vocab), M.vocabHow)} tokens` : na("the file doesn't say")],
      ["Merge rules", mergesLen(M) ? rd(fmt(mergesLen(M)), "length of tokenizer.ggml.merges") : na("this file has no merges table")]],
  },
  5: {
    trace: M => `${M.embd ? rd(fmt(M.embd), M.KN("embedding_length")) + " numbers, " : ""}${rd(fmt(M.layers.length), M.KN("block_count"))} layers`,
    cap: M => `Each brick becomes ${M.embd ? rd(fmt(M.embd), M.KN("embedding_length")) : na("the file doesn't say")} numbers and climbs
      ${rd(fmt(M.layers.length), M.KN("block_count"))} work stations${M.moe && M.moe.nUsed ? `. At each one, ${rd(fmt(M.moe.nUsed), M.KN("expert_used_count"))}
      of ${rd(fmt(M.moe.nExpert), M.KN("expert_count"))} experts do the work` : ""}.`,
    facts: M => [["Layers", rd(fmt(M.layers.length), M.KN("block_count"))],
      ["Numbers per word", M.embd ? rd(fmt(M.embd), M.KN("embedding_length")) : na("the file doesn't say")],
      ...(M.activeParams ? [["Used per word", wk(fmtBig(M.activeParams), activeSumText(M))]] : [])],
  },
  6: {
    trace: M => { const n = notepadLayers(M); return `notes kept in ${wk(fmt(n.attn), "layers whose tables include attn_q / attn_k / attn_v")} layers`; },
    cap: M => { const n = notepadLayers(M); return `In ${wk(fmt(n.attn), "layers whose tables include attn_q / attn_k / attn_v")} of the
      ${rd(fmt(M.layers.length), M.KN("block_count"))} layers, each word leaves a note (a key and a value), so the next word reads the notepad instead of
      the whole chat${n.lin ? `. The other ${wk(fmt(n.lin), "layers with a running memory (ssm_* tables) and no attention")} keep one running memory instead` : ""}.`; },
    facts: M => { const n = notepadLayers(M); return [["Layers that keep notes", wk(fmt(n.attn), "layers whose tables include attn_q / attn_k / attn_v")],
      ["Notepad pages (longest context)", M.ctx ? rd(fmt(M.ctx), M.KN("context_length")) : na("the file doesn't say")],
      ["Note heads per layer", M.nHeadKV ? rd(Array.isArray(M.nHeadKV) ? "varies" : fmt(M.nHeadKV), M.KN("attention.head_count_kv")) : na("the file doesn't say")]]; },
  },
  7: {
    trace: M => M.vocab ? `${rd(fmt(M.vocab), M.vocabHow)} chances, one roll` : "one roll of the dice",
    cap: M => `At the top, the model gives every one of the ${M.vocab ? rd(fmt(M.vocab), M.vocabHow) : na("the file doesn't say")} bricks a chance.
      Sampling throws out the long shots and rolls a weighted die. Today Live always takes the top word: it sends no temperature.`,
    facts: M => [["Next words scored each time", M.vocab ? rd(fmt(M.vocab), M.vocabHow) : na("the file doesn't say")],
      ["Live today", lb("greedy: always the top word")]],
  },
  8: {
    trace: M => { const s = liveSpeed(); return s ? `${ms(s.value.toFixed(0), s.how)} words a second` : "one word at a time"; },
    cap: M => { const s = liveSpeed(); return `The answer leaves through the counter: the prompt is read in one gulp, then words are written one at a time and
      streamed to your screen${s ? `, here ${ms(s.value.toFixed(0) + " tokens a second", s.how)}` : ""}.`; },
    facts: M => { const s = liveSpeed(); return [["Writing speed on this PC", s ? ms(s.value.toFixed(0) + " tokens/s", s.how) :
      na(API.online ? "switch Live on: icecore measures the speed when it loads" : "start icecore and switch Live on to measure it")]]; },
  },
  9: {
    trace: () => "more words in the envelope",
    cap: () => `Helpers can fetch pages or use tools, but all they really do is put more words in the envelope, and every word costs notepad.`,
    facts: () => [],
  },
  10: {
    trace: () => "a thin layer of wallpaper",
    cap: () => `If you have renovated the model, a thin LoRA layer sits on top of some tables, and the same prompt takes a slightly different path.`,
    facts: () => [],
  },
  11: {
    trace: () => "is the answer any good?",
    cap: () => `On the roof, the inspector asks the question that matters: measured against a list, is the answer any good?`,
    facts: () => [],
  },
};
