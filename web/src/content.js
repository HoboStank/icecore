"use strict";
// Plain-English text: one explanation per building block. Every number comes from the model file (rd), this
// machine (ms) or a sum shown in its tooltip (wk). Writing rule: explain, never invent.

const TERMS = {
  token: "A chunk of text the model reads as one unit: a whole word, part of a word, a space plus a word, or a symbol.",
  vector: "A list of numbers. Inside the model, the 'current thought' about a word is one such list.",
  weight: "One number learned during training and stored in the model file. The model's 'settings'.",
  tensor: "A block of weights stored together: a big table of numbers with a name, a shape and a storage type.",
  layer: "One floor of the model. A word passes through every layer, bottom to top, and each one refines its list of numbers.",
  expert: "A small specialist network. A mixture-of-experts layer has many of them, and only a few wake up for any one word.",
  router: "A tiny scorer that looks at the word and decides which experts should work on it.",
  neuron: "The smallest working unit: it reads the word's numbers, boils them down to one number, and writes a list of numbers back, scaled by that one number.",
  attention: "Looking back at earlier words to decide what matters for this one.",
  quantization: "Storing each number with fewer bits so the file fits in memory, at the cost of a little rounding error.",
  rmsnorm: "RMSNorm: rescales a list of numbers so its typical size is one, then multiplies by learned per-number scales. Keeps numbers from blowing up.",
  sigmoid: "Sigmoid: squashes any number into the range 0 to 1, like a dimmer switch.",
  silu: "SiLU, the 'soft switch': negative inputs come out near 0, positive inputs pass through almost unchanged.",
  softmax: "Softmax: turns a list of raw scores into percentages that add up to 100%.",
  logit: "A raw score for one possible next token. The highest scores become the likeliest next words.",
  gguf: "GGUF: the model file format llama.cpp, Ollama and LM Studio read. A header (names, shapes, settings) followed by the raw numbers.",
  rope: "RoPE: marks each word's position by rotating pairs of its numbers by an angle that grows with the position.",
};
function T_(html) {
  return html.replace(/\[\[([a-z0-9]+)(?:\|([^\]]+))?\]\]/g, (m, k, shown) =>
    `<span class="term" data-tip="${esc(TERMS[k] || k)}">${shown || k}</span>`);
}

// short helpers that read a header value with its key shown in the tooltip
function rk(M, key, f = fmt) {
  const v = M.K(key);
  return v === undefined || v === null ? null : rd(f(v), "header key " + M.KN(key));
}
function rkey(M, fullKey, f = fmt) {
  const v = M.meta[fullKey];
  return v === undefined || v === null ? null : rd(f(v), "header key " + fullKey);
}
function rshape(t) { return rd(t.shape.map(fmt).join(" × "), `${t.name}: its shape in the tensor table`); }
function rbytes(t) { return rd(fmtBytes(t.bytes), `${t.name}: its size in the tensor table (${fmt(t.bytes)} bytes)`); }
function layerName(L) {
  if (L.mixer === "linear") return "fast-memory layer";
  if (L.mixer === "attention") return L.window ? "look-back layer (window)" : "look-back layer";
  return "layer";
}

const BLOCKS = {
  model: {
    title: M => mname(), chip: "whole model", color: "var(--s0)",
    plain: M => `A machine that reads text and guesses the next [[token]]. Your words go in at the bottom, become lists of
      ${rk(M, "embedding_length") || "many"} numbers, climb up through ${rd(fmt(M.nLayer), "header key " + M.KN("block_count"))}
      [[layer|layers]], and come out at the top as a score for each of the ${M.vocab ? rd(fmt(M.vocab), M.vocabHow) : "possible"}
      possible next tokens. Then it does it again for the word after that.`,
    why: M => M.moe ? `Each layer has ${rd(fmt(M.moe.nExpert), "header key " + M.KN("expert_count"))} [[expert|experts]] and only
      ${rd(fmt(M.moe.nUsed), "header key " + M.KN("expert_used_count"))} work on any one word, so only a share of the file is read per
      word: about ${wk(fmtBig(M.activeParams), activeSumText(M))} of the ${wk(fmtBig(M.totalParams), "all tensors' number counts added up")} stored numbers.`
      : `Every word uses every number in the file: all ${wk(fmtBig(M.totalParams), "all tensors' number counts added up")} of them.
      That's called a "dense" model.`,
  },
  tokenizer: {
    title: () => "Tokenizer: text into token numbers", chip: "input", color: "var(--dim)",
    plain: M => `Cuts text into [[token|tokens]] using a fixed dictionary stored in the file: ${M.vocab ? rd(fmt(M.vocab), M.vocabHow) : "its"} entries.
      The kind of tokenizer is stored too: ${rkey(M, "tokenizer.ggml.model", x => esc(x)) || "not stated"}${M.meta["tokenizer.ggml.model"] === "gpt2" ?
      " (byte-pair encoding: frequent letter pairs are merged step by step)" : M.meta["tokenizer.ggml.model"] === "llama" ? " (SentencePiece: pieces chosen by their scores)" : ""}.`,
    why: () => `The model never sees letters. It only sees token numbers, so this first step decides what it can "see".
      Common words are one token; rare words get split into several.`,
  },
  embed: {
    title: () => "Token embedding: the input lookup table", chip: "input", color: "var(--emb)",
    plain: M => { const t = M.byName["token_embd.weight"]; return `A table with one row per token: ${rshape(t)}. Each token simply fetches its own
      row. That row is the word's starting [[vector]]: its first rough "meaning".`; },
    why: () => `It is the model's first impression of every word: everything later builds on this row.`,
  },
  norm: {
    title: () => "Norms: keeping the numbers in range", chip: "rescaler", color: "var(--dim)",
    plain: () => `Before (and in some models after) each part, an [[rmsnorm|RMSNorm]] rescales the word's list of numbers so their typical
      size is one, then multiplies each number by its own learned scale. The scales are the small tables listed here.`,
    why: () => `Without it, numbers would grow or shrink a little at every layer and blow up by the top. Small, but every layer needs it.`,
  },
  attention: {
    title: () => "Attention: looking back at earlier words", chip: "token mixer", color: "var(--full)",
    plain: M => `The word makes a question (query), and every earlier word offers a label (key) and a message (value). The question is
      compared with every label; the best matches' messages are blended and added to this word.
      ${M.nHead ? `There are ${rk(M, "attention.head_count")} query heads` : "Several heads ask different questions at once"}${M.nHeadKV && M.nHeadKV !== M.nHead ?
      `, sharing ${rk(M, "attention.head_count_kv")} key/value heads (${wk(fmt(M.nHead / M.nHeadKV), `${M.nHead} query heads ÷ ${M.nHeadKV} key/value heads`)} query heads each, which saves memory)` : ""}.
      Positions are marked with [[rope|RoPE]]${M.K("rope.freq_base") ? ` (base ${rk(M, "rope.freq_base")})` : ""}.`,
    why: M => `This is how the model connects "it" to the thing "it" refers to.${M.swaWindow ? ` Some layers only look back
      ${rk(M, "attention.sliding_window")} tokens (a sliding window), which keeps long texts cheap.` : ""} Its memory of earlier words (the
      "KV cache") grows with the length of the chat${M.ctx ? `, up to ${rk(M, "context_length")} tokens` : ""}.`,
  },
  linear: {
    title: () => "Fast memory (linear attention)", chip: "token mixer", color: "var(--lin)",
    plain: M => `Instead of re-reading every earlier word, this layer keeps a compact running <b>memory</b>: each new word writes a little
      into it and a little old memory fades.${M.K("ssm.state_size") ? ` The memory is made of grids of ${rk(M, "ssm.state_size")} ×
      ${rk(M, "ssm.state_size")} numbers.` : ""} Its size never grows, however long the text.`,
    why: () => `Cheap and fast for long texts; the look-back layers in between give precise recall.`,
  },
  router: {
    title: M => `The router (picks ${M.moe && M.moe.nUsed ? rk(M, "expert_used_count") : "a few"} of ${M.moe ? rd(fmt(M.moe.nExpert), "header key " + M.KN("expert_count")) : "the"} experts)`,
    chip: "thinking", color: "#7fe0b0",
    plain: M => `One table gives every expert a score for this word. The top ${M.moe && M.moe.nUsed ? rk(M, "expert_used_count") : "few"} are
      woken up and their answers are blended by the router's confidence.`,
    why: () => `The router is a switchboard: different words light up different experts. "Follow one word" shows the real picks.`,
  },
  experts: {
    title: M => `${M.moe ? rd(fmt(M.moe.nExpert), "header key " + M.KN("expert_count")) : ""} routed experts`, chip: "thinking", color: "var(--exp)",
    plain: M => `Small networks${M.moe && M.moe.nFF ? `, each ${rk(M, "expert_feed_forward_length")} [[neuron|neurons]] wide` : ""}. They are
      stored together in three big tables per layer (gate, up, down), one slice per expert. Click any expert to open it.`,
    why: () => `Specialists. No single expert "is" a topic, but between them they hold most of what the model knows.`,
  },
  expert: {
    title: () => "One expert", chip: "thinking", color: "var(--exp)",
    plain: M => `Each neuron of the expert has a <b>gate</b> row and an <b>up</b> row that read the word, and a <b>down</b> column that
      writes its answer${M.embd ? ` (${rk(M, "embedding_length")} numbers each)` : ""}.`,
    why: () => `Only the woken experts' numbers have to be read from memory, which is what makes these models fast for their size.`,
  },
  shared: {
    title: () => "The shared expert (always on)", chip: "thinking", color: "var(--shared)",
    plain: M => `One extra expert${M.moe && M.moe.nFFShared ? ` (${rk(M, "expert_shared_feed_forward_length")} neurons)` : ""} that works on
      <b>every</b> word, next to the routed ones.`,
    why: () => `General skills every word needs, so the routed experts can specialise.`,
  },
  ffn: {
    title: () => "Feed-forward network (the thinking half)", chip: "thinking", color: "var(--exp)",
    plain: M => `${M.ffnLen ? `${rk(M, "feed_forward_length")} [[neuron|neurons]]` : "A wide row of [[neuron|neurons]]"}. Each one reads the word
      through a <b>gate</b> row and an <b>up</b> row, multiplies the two (the gate through [[silu|SiLU]]), and writes the result back
      through a <b>down</b> column. Every word goes through every neuron.`,
    why: () => `Most of the model's knowledge lives in these tables: they are usually the biggest part of each layer.`,
  },
  neuron: {
    title: () => "One neuron", chip: "smallest part", color: "var(--s2)",
    plain: () => `Read the word's numbers twice: once through the <b>gate</b> row, once through the <b>up</b> row (each a weighted sum,
      one number out). Put the gate number through [[silu|SiLU]] (the soft switch) and multiply by the up number. That single number scales
      the <b>down</b> column, which is added to the output. This is called "SwiGLU".`,
    why: () => `This is the whole trick, repeated billions of times: detect a pattern (gate), measure it (up), write a response (down).
      The numbers shown are the real ones from your file, decoded from its storage format.`,
  },
  streams: {
    title: () => "Parallel streams (hyper-connections)", chip: "highway", color: "var(--s1)",
    plain: M => `Most models keep <b>one</b> running list of numbers per word and every layer adds its findings to it. This one keeps
      ${rk(M, "hyper_connection.count")}. Before each part, a small mixer decides how much of each stream to read; after the part, each
      stream gets the result added back with its own strength.`,
    why: () => `More room to keep separate kinds of information without them crowding each other.`,
  },
  ngram: {
    title: () => "N-gram module", chip: "memory bank", color: "var(--ple)",
    plain: M => `A giant lookup table that remembers short word sequences. For each token it looks at the token and the ones just before
      it (${rk(M, "ple.ngram_size")} at a time), turns each combination into table rows with a fixed hash, and adds what it finds to the streams.`,
    why: M => { const t = M.byName["per_layer_token_embd.weight"]; return t ? `The table is ${rbytes(t)} of the file, but each word only
      reads a few rows from it, so it can sit in ordinary RAM.` : ""; },
  },
  output_norm: {
    title: () => "Final norm", chip: "output", color: "var(--s1)",
    plain: () => `One last rescale of the word's numbers before they are scored.`,
    why: () => `Whatever survives this step is all the scorer gets to see.`,
  },
  output: {
    title: () => "Output scorer", chip: "output", color: "var(--out)",
    plain: M => { const t = M.byName["output.weight"]; return t ? `A table with one row per possible token (${rshape(t)}). Each row is
      compared with the word's final numbers, giving one score ([[logit]]) per token.` : `This model has no separate output table: it
      reuses the input table (token embedding) to score the next token ("tied" weights).`; },
    why: () => `The scores become probabilities (with [[softmax]]), and one token is picked.`,
  },
  next: {
    title: () => "The next token", chip: "output", color: "var(--out)",
    plain: () => `One token is drawn from the probabilities, added to the text, and the whole climb starts again for the token after.`,
    why: M => `Every word you read from the model is one full trip up these ${rd(fmt(M.nLayer), "header key " + M.KN("block_count"))} layers.`,
  },
  rope: {
    title: () => "Position settings (RoPE table)", chip: "settings", color: "var(--dim)",
    plain: () => `A small table that adjusts how fast the position rotation turns for each pair of numbers (used for long texts).`,
    why: () => `It helps the model keep track of word order across long contexts.`,
  },
  other: {
    title: () => "Not explained yet", chip: "unknown part", color: "#8899aa",
    plain: () => `icecore doesn't have a plain explanation for these tables yet. They are shown exactly as the file stores them.`,
    why: () => `Every table is still real: its name, shape, type and size are read from your file.`,
  },
  global_other: {
    title: () => "Other tables", chip: "unknown part", color: "#8899aa",
    plain: () => `Tables outside the layers that icecore doesn't explain yet. Shown exactly as the file stores them.`,
    why: () => `Every table is still real: its name, shape, type and size are read from your file.`,
  },
  layer: {
    title: (M, L) => `Layer ${rd(L.il, "tensor names blk." + L.il + ".*")}: a ${layerName(L)}`, chip: "layer", color: "var(--s0)",
    plain: (M, L) => `Every layer has two halves: <b>first</b> a token mixer (${L.mixer === "linear" ? "fast memory" : L.mixer === "attention" ?
      (L.window ? `attention that looks back ${rd(fmt(L.window), "header key " + M.KN("attention.sliding_window") + "; " + L.windowHow)} tokens` :
      L.windowHow ? `<span data-nonum="label" data-tip="${esc(L.windowHow)}">attention over the whole text</span>` : "attention over the whole text") : "none"})
      that blends in information from earlier words, <b>then</b> the thinking half (${L.ffn === "experts" ? "experts" : L.ffn === "dense" ? "a feed-forward network" : "none"})
      that works on this word alone.`,
    why: (M, L) => `This layer holds ${wk(fmtBytes(L.bytes), `the sizes of this layer's ${L.tensors.length} tables added up`)} of the file.`,
  },
};
function activeSumText(M) {
  const s = M.activeSum;
  return `${fmt(s.base)} numbers outside the experts and lookup tables + ${fmt(s.experts)} expert numbers × ${M.moe.nUsed} used ÷ ${M.moe.nExpert}
    experts + one row of the input table (${fmt(M.embd)})`;
}

// Family notes: one paragraph per explained family (shown on the whole-model page)
const FAMILY_NOTES = {
  llama: "Meta's Llama design, the blueprint many open models copy: attention plus a feed-forward network in every layer.",
  qwen2: "Alibaba's Qwen 2 / 2.5: the Llama blueprint with extra 'bias' numbers on the attention question, label and message tables.",
  qwen3: "Alibaba's Qwen 3: like Qwen 2, plus a small norm on each attention head's question and label.",
  qwen3moe: "Qwen 3's mixture-of-experts version: the feed-forward network is replaced by many experts and a router.",
  gemma3: "Google's Gemma 3: most layers only look back over a sliding window; every sixth looks at the whole text. Extra norms after each half.",
  phi2: "Microsoft's Phi-2: a small model with attention and a feed-forward network side by side in each layer.",
  phi3: "Microsoft's Phi-3: the Llama blueprint with the question, label and message tables merged into one.",
  qwen4exp: "Qwen4: fast-memory layers with a look-back layer every few layers, parallel streams, experts in every layer, and an n-gram memory table.",
};
