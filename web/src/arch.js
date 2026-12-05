"use strict";
// Turns a model file's header (metadata + tensor table) into the block map the pages draw.
// Everything here is read from the header or worked out from it; nothing is assumed about a particular model.
// Works on any GGUF: families icecore explains get their plain-English notes, any other file opens in the generic
// view with every table shown and unknown parts marked "not explained yet".

// Families icecore V1 explains fully (general.architecture values).
const FAMILIES = {
  llama: "Llama", qwen2: "Qwen 2 / 2.5", qwen3: "Qwen 3", qwen3moe: "Qwen 3 MoE (mixture of experts)",
  gemma3: "Gemma 3", phi2: "Phi-2", phi3: "Phi-3", qwen4exp: "Qwen4",
};

// What each tensor inside a layer belongs to, from its name (llama.cpp's naming, the same in every GGUF).
// First match wins. "other" = a part icecore doesn't know yet: shown with its real tables, marked "not explained yet".
const PART_RULES = [
  { key: "streams", re: /^hc_/ },
  { key: "ngram", re: /^ple_/ },
  { key: "linear", re: /^(ssm_|attn_qkv_gate|time_mix_|shortconv)/ },
  { key: "router", re: /^(ffn_gate_inp\.|exp_probs_b)/ },
  { key: "experts", re: /^ffn_(gate|up|down|gate_up)_exps/ },
  { key: "shared", re: /^(ffn_(gate|up|down)_shexp|ffn_gate_inp_shexp)/ },
  { key: "norm", re: /(^|_)(attn_norm|ffn_norm|post_attention_norm|post_ffw_norm|attn_post_norm|ffn_post_norm|layer_output_norm|attn_norm_2)\./ },
  { key: "attention", re: /^(attn_|indexer\.)/ },
  { key: "ffn", re: /^ffn_(gate|up|down)(\.|_)/ },
];
const PART_ORDER = ["norm", "streams", "attention", "linear", "ngram", "router", "experts", "shared", "ffn", "other"];
const PART_LABEL = {
  norm: "Norms (rescalers)", streams: "Stream mixers", attention: "Attention (look back)", linear: "Fast memory",
  ngram: "N-gram module", router: "Router", experts: "Experts", shared: "Shared expert", ffn: "Feed-forward network",
  other: "Not explained yet",
};
const PART_COLOR = {
  norm: "var(--dim)", streams: "var(--s1)", attention: "var(--full)", linear: "var(--lin)", ngram: "var(--ple)",
  router: "#7fe0b0", experts: "var(--exp)", shared: "var(--shared)", ffn: "var(--exp)", other: "#8899aa",
};
// Tensors outside the layers
const GLOBAL_RULES = [
  { key: "embed", re: /^token_embd\./, label: "Token embedding (input table)", color: "var(--emb)" },
  { key: "ngram_table", re: /^per_layer_token_embd\./, label: "N-gram table", color: "var(--ple)" },
  { key: "output_norm", re: /^(output_norm|output_hc_)/, label: "Final norm", color: "var(--s1)" },
  { key: "output", re: /^output\./, label: "Output scorer", color: "var(--out)" },
  { key: "rope", re: /^rope_/, label: "Position settings (RoPE)", color: "var(--dim)" },
];

function partOf(suffix) {
  const r = PART_RULES.find(p => p.re.test(suffix));
  return r ? r.key : "other";
}

function buildModel(h, info = {}) {
  const meta = h.metadata;
  const arch = meta["general.architecture"] || "unknown";
  const K = k => meta[arch + "." + k];
  const KN = k => arch + "." + k;   // the key's full name, for the "read from" notes
  const fields = h.tensor_fields || ["name", "shape", "type", "n_elements", "n_bytes", "offset"];
  const tensors = h.tensors.map(row => {
    const o = {};
    fields.forEach((f, i) => o[f] = row[i]);
    return { name: o.name, shape: o.shape, type: o.type, n: o.n_elements, bytes: o.n_bytes, offset: o.offset };
  });
  const byName = Object.fromEntries(tensors.map(t => [t.name, t]));
  const nLayerKey = K("block_count");
  // number of layers: the header's block_count; if missing, the highest blk.N in the tensor names
  const blkIdx = tensors.map(t => /^blk\.(\d+)\./.exec(t.name)).filter(Boolean).map(m => +m[1]);
  const nLayerTensors = blkIdx.length ? Math.max(...blkIdx) + 1 : 0;
  const nLayer = Number.isInteger(nLayerKey) ? nLayerKey : nLayerTensors;

  const layers = [];
  for (let il = 0; il < Math.max(nLayer, nLayerTensors); il++) layers.push({ il, tensors: [], parts: {} });
  const globals = {};
  for (const t of tensors) {
    const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
    if (m) {
      const L = layers[+m[1]], key = partOf(m[2]);
      L.tensors.push(t);
      (L.parts[key] = L.parts[key] || []).push(t);
    } else {
      const g = GLOBAL_RULES.find(r => r.re.test(t.name));
      const key = g ? g.key : "global_other";
      (globals[key] = globals[key] || []).push(t);
    }
  }
  // What kind of token mixer each layer has, from the tensors it holds and the header
  const recurrent = K("attention.recurrent_layers");            // Qwen4: true = fast-memory layer
  const swaWindow = K("attention.sliding_window");               // Gemma 3, Phi-3: a look-back window
  const swaPattern = K("attention.sliding_window_pattern");      // if the file states the pattern
  for (const L of layers) {
    const p = L.parts;
    const hasAttn = (p.attention || []).some(t => /attn_(q|k|v|qkv)\.weight$/.test(t.name));
    if (p.linear && !hasAttn) L.mixer = "linear";
    else if (hasAttn) L.mixer = "attention";
    else L.mixer = "none";
    L.mixerHow = p.linear && !hasAttn ? "this layer's tensors: ssm_* (a running memory) and no attn_q/attn_k"
      : hasAttn ? "this layer's tensors: attn_q / attn_k / attn_v" : "no attention or memory tensors in this layer";
    if (Array.isArray(recurrent) && recurrent.length === layers.length) {
      L.mixerHow += `; ${KN("attention.recurrent_layers")}[${L.il}] = ${recurrent[L.il]}`;
    }
    // Which layers look back only a window: llama.cpp b13019's own rules (src/llama-hparams.cpp set_swa_pattern,
    // src/models/gemma3.cpp, src/models/phi3.cpp). A per-layer array in the file wins; a period n gives
    // "windowed unless il % n == n - 1"; Gemma 3's default period is 6; Phi-3's window is switched off by llama.cpp.
    L.window = null;
    L.windowHow = null;
    if (L.mixer === "attention" && swaWindow) {
      const period = typeof swaPattern === "number" ? swaPattern : arch === "gemma3" ? 6 : null;
      if (Array.isArray(swaPattern)) {
        L.window = swaPattern[L.il] ? swaWindow : null;
        L.windowHow = `${KN("attention.sliding_window_pattern")}[${L.il}] = ${swaPattern[L.il]}`;
      } else if (arch === "phi3") {
        L.windowHow = `the file gives a window of ${swaWindow}, but llama.cpp switches Phi-3's window off: every layer sees everything`;
      } else if (period) {
        L.window = period === 0 || L.il % period < period - 1 ? swaWindow : null;
        L.windowHow = `llama.cpp's rule with period ${period}${typeof swaPattern === "number" ? " (from the file)" : " (Gemma 3's default)"}: layer ${L.il} % ${period} = ${L.il % period}`;
      } else {
        L.windowHow = `the file gives a window of ${swaWindow} but not which layers use it`;
      }
    }
    L.ffn = p.experts ? "experts" : p.ffn ? "dense" : "none";
    L.bytes = L.tensors.reduce((a, t) => a + t.bytes, 0);
    L.params = L.tensors.reduce((a, t) => a + t.n, 0);
    L.partKeys = PART_ORDER.filter(k => p[k]);
  }
  const totalBytes = tensors.reduce((a, t) => a + t.bytes, 0);
  const totalParams = tensors.reduce((a, t) => a + t.n, 0);
  const typeStats = {};
  for (const t of tensors) {
    const s = typeStats[t.type] = typeStats[t.type] || { count: 0, bytes: 0, n: 0 };
    s.count++; s.bytes += t.bytes; s.n += t.n;
  }
  // Experts: counts from the header, checked against the tables' shapes
  const expTensor = tensors.find(t => /ffn_(gate|up|down)_exps/.test(t.name));
  const moe = expTensor ? {
    nExpert: K("expert_count") ?? expTensor.shape[2], nUsed: K("expert_used_count") ?? null,
    nFF: K("expert_feed_forward_length") ?? null, nShared: K("expert_shared_count") ?? null,
    nFFShared: K("expert_shared_feed_forward_length") ?? null,
  } : null;
  const vocab = (meta["tokenizer.ggml.tokens"] && meta["tokenizer.ggml.tokens"].array_len) ||
    (Array.isArray(meta["tokenizer.ggml.tokens"]) ? meta["tokenizer.ggml.tokens"].length : null) || K("vocab_size") ||
    (byName["token_embd.weight"] ? byName["token_embd.weight"].shape[1] : null);
  const vocabHow = meta["tokenizer.ggml.tokens"] ? "length of tokenizer.ggml.tokens" : K("vocab_size") ? KN("vocab_size") : "token_embd.weight shape";

  // Active numbers per token (worked out from the shapes): everything except the expert tables, the input table and
  // the n-gram table, plus the used share of the experts, plus one row of the input table.
  let base = 0, experts = 0, lookupTables = 0;
  for (const t of tensors) {
    if (/_exps/.test(t.name)) experts += t.n;
    else if (/^(token_embd|per_layer_token_embd)\./.test(t.name)) lookupTables += t.n;
    else base += t.n;
  }
  const embd = K("embedding_length");
  const active = moe && moe.nUsed ? base + experts * moe.nUsed / moe.nExpert + (embd || 0) : null;

  return {
    h, meta, arch, K, KN, info, tensors, byName, layers, globals, nLayer,
    family: FAMILIES[arch] || null,
    name: meta["general.name"] || h.file_name, fileName: h.file_name, fileBytes: h.file_bytes,
    totalBytes, totalParams, typeStats, moe, vocab, vocabHow, embd,
    activeParams: active, activeSum: active ? { base, experts, lookupTables } : null,
    ctx: K("context_length"), nHead: K("attention.head_count"), nHeadKV: K("attention.head_count_kv"),
    ffnLen: K("feed_forward_length"), swaWindow,
  };
}

// numbers per stored number of each type: worked out from a table of that type in this file (bytes × 8 ÷ numbers)
function bitsPer(M, type) {
  const t = M.tensors.find(x => x.type === type);
  return t ? t.bytes * 8 / t.n : null;
}
function tensorShort(name) { return name.replace(/^blk\.\d+\./, "").replace(/\.weight$/, ""); }
