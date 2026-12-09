"use strict";
// Floor 6, the notepad: the KV cache. For every word, each attention layer writes a short note (a key and a value);
// the next word reads the notepad instead of reading the whole chat again. Layers with a running memory (ssm_* tables)
// keep one fixed-size memory instead, and window layers only keep their last few words.
// What is shown:
//   - the size of one note, worked out from the file's own attn_k / attn_v shapes (the columns llama.cpp stores);
//   - the notepad for any number of words, up to Live's context and the file's longest;
//   - after a Live answer, the notepad llama.cpp really holds: icecore-probe's `done` event carries
//     memory {pos_min, pos_max, n_ctx, state_bytes} (probe/icecore-probe.cpp, cmd_live), and the page compares it
//     with the worked-out size.
// Self-contained: registerFloor(6, ...) lets the cutaway building open it as a room at #/floor/6.

const KV = {
  el: null,
  words: null,       // the what-if slider: words in the chat (null: start from the last answer, else 1,000)
  hover: -1,         // the layer under the mouse
  timer: null,
};
// where each fact was found, so every claim on this page can be checked in the code
const KV_SRC = {
  noteType: "probe/icecore-probe.cpp:1895-1904 (cmd_live: llama_context_default_params(), type_k and type_v left as they are)",
  defType: "llama.cpp llama_context_default_params(): type_k = type_v = GGML_TYPE_F16",
  liveCtx: "helper/icecore/live.py:27 (CTX = 8192, passed as -c at live.py:177)",
  swaFull: "probe/icecore-probe.cpp:1900 (swa_full = false: window layers keep only their window, like llama-server)",
  memDone: "probe/icecore-probe.cpp:2451-2460 (llama_memory_seq_pos_min/max and llama_state_seq_get_size after each answer)",
  reuse: "probe/icecore-probe.cpp:1956-1965 and 1641 (the notes a question shares with the last one are kept: reused_tokens)",
  mixer: "web/src/arch.js:83-116 (attention, running memory or none, per layer, from its tables; window layers by llama.cpp's rule)",
};
const KV_NOTE_BYTES = 2;   // F16: two bytes per stored number (see KV_SRC.defType)

// ---- the notepad's shape, from the open model's file ----
function kvShape(M) {
  const per = [];
  let kvWord = 0, kvWordWin = 0;
  const hk = M.K("attention.key_length"), hv = M.K("attention.value_length"), hkv = M.nHeadKV;
  for (const L of M.layers) {
    const row = { il: L.il, mixer: L.mixer, window: L.window || null, windowHow: L.windowHow || "", k: null, v: null, how: "" };
    if (L.mixer === "attention") {
      const tk = M.byName[`blk.${L.il}.attn_k.weight`], tv = M.byName[`blk.${L.il}.attn_v.weight`];
      const nkv = Array.isArray(hkv) ? hkv[L.il] : hkv;
      if (tk) { row.k = tk.shape[1]; row.kHow = `blk.${L.il}.attn_k.weight is ${tk.shape.join(" × ")}: each word's key has ${tk.shape[1]} numbers`; }
      else if (hk && nkv) { row.k = hk * nkv; row.kHow = `${M.KN("attention.key_length")} ${hk} × ${M.KN("attention.head_count_kv")} ${nkv}`; }
      if (tv) { row.v = tv.shape[1]; row.vHow = `blk.${L.il}.attn_v.weight is ${tv.shape.join(" × ")}: each word's value has ${tv.shape[1]} numbers`; }
      else if ((hv || hk) && nkv) { row.v = (hv || hk) * nkv; row.vHow = `${M.KN(hv ? "attention.value_length" : "attention.key_length")} ${hv || hk} × ${M.KN("attention.head_count_kv")} ${nkv}`; }
      if (row.k != null && row.v != null) {
        row.bytes = (row.k + row.v) * KV_NOTE_BYTES;
        if (row.window) kvWordWin += row.bytes; else kvWord += row.bytes;
      }
    }
    per.push(row);
  }
  const attn = per.filter(r => r.mixer === "attention"), full = attn.filter(r => !r.window), win = attn.filter(r => r.window);
  const lin = per.filter(r => r.mixer === "linear");
  const known = attn.every(r => r.bytes != null);
  return { per, attn, full, win, lin, kvWord, kvWordWin, known };
}
const kvB = b => b >= 1024 ** 3 ? (b / 1024 ** 3).toFixed(2) + " GiB" : b >= 1024 ** 2 ? (b / 1024 ** 2).toFixed(1) + " MiB"
  : b >= 1024 ? (b / 1024).toFixed(1) + " KiB" : Math.round(b) + " bytes";
// bytes for n words: full layers keep every word; window layers keep at most their window
function kvBytes(sh, n) {
  let b = sh.kvWord * n;
  for (const r of sh.win) b += r.bytes * Math.min(n, r.window);
  return b;
}
function kvBytesSum(sh, n) {
  const parts = [`${fmt(n)} words × ${fmt(sh.kvWord)} bytes per word in the ${sh.full.length} layers that keep every word`];
  if (sh.win.length) parts.push(`the ${sh.win.length} window layers keep at most their window: ` +
    sh.win.slice(0, 3).map(r => `${fmt(Math.min(n, r.window))} × ${fmt(r.bytes)}`).join(" + ") + (sh.win.length > 3 ? " + …" : ""));
  return parts.join("; ") + ` = ${fmt(kvBytes(sh, n))} bytes. Note size from the file's attn_k / attn_v shapes, ${KV_NOTE_BYTES} bytes per number (${nmPlain("F16")}, ${KV_SRC.defType}).`;
}
const nmPlain = s => s;   // inside tooltips (plain text), names stay as they are

// the last Live answer's notepad, if there is one for this model
function kvLast() {
  const a = typeof LX !== "undefined" && LX.ans;
  const d = a && a.done;
  if (!d || !d.memory) return null;
  return { q: a.question, d, m: d.memory };
}

// ---- the room ----
function kvRoom(el) {
  KV.el = el;
  el.classList.add("kv-room");
  if (!M) { el.innerHTML = `<p class="dim">Open a model first.</p>`; return; }
  const sh = kvShape(M);
  const last = kvLast();
  const liveCtx = 8192;   // KV_SRC.liveCtx
  if (KV.words == null) KV.words = last ? last.m.pos_max + 1 : Math.min(1000, M.ctx || 1000);
  const maxW = Math.max(liveCtx, M.ctx || 0);
  el.innerHTML = `
    <h1>The notepad</h1>
    <p class="lead">For every word it reads, each attention layer writes a short note: a <b>key</b> (what this word is about)
      and a <b>value</b> (what it says). The next word doesn't read the whole chat again; it reads the notepad. That is why the
      second word comes much faster than the first, and why a long chat costs memory even when nothing is being written.</p>
    <div class="kv-trace">“${typeof bdP === "function" ? bdP() : ""}”${last ? ` · Live's last question was
      <b>“${nm(esc(last.q))}”</b>` : ""} <button id="kv-ask" class="${last ? "" : "primary"}">${API.online ? "Ask Live this prompt" : "Start icecore to ask Live"}</button>
      <span class="dim" id="kv-ask-st"></span></div>
    <div class="kv-grid">
      <div class="kv-left">
        <div class="card"><div class="dt-h">The notepad, layer by layer <span class="dim">each row a layer, each column a stretch of words</span></div>
          <div class="kv-dial"><label for="kv-w"><b>words in the chat</b></label>
            <input type="range" id="kv-w" min="1" max="${maxW}" step="1" value="${KV.words}" aria-label="words in the chat">
            <output id="kv-wo" data-nonum="label"></output></div>
          <div class="kv-marks" id="kv-marks"></div>
          <div id="kv-pad" class="kv-pad"></div>
          <div class="kv-key" data-nonum="label"><i class="kv-c-reused"></i>kept from the last question <i class="kv-c-new"></i>read this time
            <i class="kv-c-wrote"></i>written in the answer <i class="kv-c-note"></i>notes (what-if) <i class="kv-c-free"></i>free
            <i class="kv-c-run"></i>running memory, one size</div>
        </div>
        <div class="card" id="kv-sum"></div>
      </div>
      <div class="kv-right">
        <div class="card" id="kv-note"></div>
        <div class="card" id="kv-live"></div>
        <div class="card" id="kv-kinds"></div>
      </div>
    </div>`;
  const w = $("#kv-w", el);
  w.oninput = () => { KV.words = +w.value; kvDraw(sh); };
  $("#kv-ask", el).onclick = kvAsk;
  kvDraw(sh);
  kvNote(sh); kvLive(sh); kvKinds(sh);
  // while Live writes, refresh the measured card
  clearInterval(KV.timer);
  KV.timer = setInterval(() => {
    if (!KV.el || !document.body.contains(KV.el)) return clearInterval(KV.timer);
    const l = kvLast();
    if (l && l.d !== KV.seen) { KV.seen = l.d; KV.words = l.m.pos_max + 1; $("#kv-w", el).value = KV.words; kvDraw(sh); kvLive(sh); }
    const s = $("#kv-ask-st", el), a = typeof LX !== "undefined" && LX.ans;
    if (s) s.textContent = a && !a.done && !a.error ? "Live is writing… the notepad fills in when it's done." : "";
  }, 500);
}

function kvAsk() {
  if (!API.online) return;
  if (!lxOn()) { lxSwitch(true); return; }
  const inp = $("#dk-in");
  if (!inp) { go("#/model"); return; }
  inp.value = BD.prompt;
  lxSend();
}

// the notepad itself: an SVG sheet, layers bottom to top as in the building
function kvDraw(sh) {
  const el = KV.el; if (!el) return;
  const n = KV.words, last = kvLast();
  $("#kv-wo", el).innerHTML = fmt(n);
  // quick marks along the slider: the last answer, Live's context, the file's longest
  const marks = [];
  if (last) marks.push(["the last answer", last.m.pos_max + 1, ms(fmt(last.m.pos_max + 1), "cells llama.cpp held after Live's last answer: llama_memory_seq_pos_max + 1")]);
  marks.push(["Live's context", 8192, rd(fmt(8192), KV_SRC.liveCtx)]);
  if (M.ctx) marks.push(["the file's longest", M.ctx, rd(fmt(M.ctx), M.KN("context_length"))]);
  $("#kv-marks", el).innerHTML = marks.map(([t, v, h]) => `<button data-v="${v}" data-nonum="label">${t}: ${h}</button>`).join("");
  $$("#kv-marks button", el).forEach(b => b.onclick = () => { KV.words = +b.dataset.v; $("#kv-w", el).value = KV.words; kvDraw(sh); });

  const COLS = 32, W = 420, rowH = Math.max(7, Math.min(14, Math.floor(300 / M.layers.length))), padL = 50, padT = 8;
  let saidRun = false;
  const H = padT + M.layers.length * rowH + 22;
  const div = $("#kv-pad", el);
  div.innerHTML = "";
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, class: "kv-svg", role: "img", "aria-label": "The notepad: one row per layer" }, div);
  const reused = last ? last.d.reused_tokens || 0 : 0, read = last ? last.d.prompt_tokens || 0 : 0;
  const held = last ? last.m.pos_max + 1 : 0;
  // the sheet shows a quarter more than the words, so a short chat isn't one sliver on an empty page
  const cap = Math.max(COLS, Math.ceil(n * 1.25));
  const per = cap / COLS;   // words per column
  const colKind = c => {
    const w0 = c * per;
    if (last && n === held) return w0 < reused ? "reused" : w0 < read ? "new" : w0 < held ? "wrote" : "free";
    return w0 < n ? "note" : "free";
  };
  const cw = (W - padL - 8) / COLS;
  M.layers.forEach((L, i) => {
    const r = sh.per[L.il], y = padT + (M.layers.length - 1 - i) * rowH;
    const g = S("g", { class: "kv-row" + (KV.hover === L.il ? " hl" : ""), "data-il": L.il }, svg);
    TL(g, { x: padL - 6, y: y + rowH - 2, "text-anchor": "end", class: "kv-lab", text: "layer " + L.il });
    if (r.mixer === "linear") {
      S("rect", { x: padL, y: y + 1, width: cw * 3, height: rowH - 2, rx: 2, class: "kv-c-run" }, g);
      if (!saidRun) TL(g, { x: padL + cw * 3 + 6, y: y + rowH - 2, class: "kv-lab2", text: "running memory: one size at any length" });
      saidRun = true;
    } else if (r.mixer === "attention") {
      for (let c = 0; c < COLS; c++) {
        let k = colKind(c);
        if (r.window && k !== "free" && (c + 1) * per <= n - r.window) k = "free";   // a window layer has wiped its older notes
        S("rect", { x: padL + c * cw + 0.5, y: y + 1, width: cw - 1, height: rowH - 2, rx: 1.5, class: "kv-c-" + k }, g);
      }
      if (r.window) TL(g, { x: W - 4, y: y + rowH - 2, "text-anchor": "end", class: "kv-lab2", text: "window" });
    } else {
      TL(g, { x: padL, y: y + rowH - 2, class: "kv-lab2", text: "no notes here" });
    }
    const tip = r.mixer === "attention" ? `<b>Layer ${L.il}: keeps notes</b><br>${r.bytes != null ? `${fmt(r.bytes)} bytes a word: (${fmt(r.k)} + ${fmt(r.v)}) numbers × ${KV_NOTE_BYTES} bytes` : "note size not in the file"}${r.window ? `<br>looks back only ${fmt(r.window)} words (${esc(r.windowHow)})` : ""}`
      : r.mixer === "linear" ? `<b>Layer ${L.il}: running memory</b><br>no notes per word: one fixed-size memory it rewrites as it reads` : `<b>Layer ${L.il}</b><br>this layer has no attention and no running memory`;
    const hit = S("rect", { x: 0, y, width: W, height: rowH, fill: "transparent", "data-tip": tip, "data-nonum": "label" }, g);
    hit.onmouseenter = () => { KV.hover = L.il; $$(".kv-row", svg).forEach(x => x.classList.toggle("hl", +x.dataset.il === L.il)); };
  });
  // the word axis
  const ay = H - 8;
  TL(svg, { x: padL, y: ay, class: "kv-lab", text: "word 1" });
  TL(svg, { x: W - 8, y: ay, "text-anchor": "end", class: "kv-lab", text: "word " + fmt(Math.round(cap)) });
  kvSum(sh);
}

// the sum under the notepad: what n words cost, and at the two marks
function kvSum(sh) {
  const el = KV.el, n = KV.words;
  if (!sh.attn.length) {
    $("#kv-sum", el).innerHTML = `<div class="dt-h">What it costs</div><p>This model has no attention layers, so it keeps no notepad that grows with the chat.</p>`;
    return;
  }
  if (!sh.known) {
    $("#kv-sum", el).innerHTML = `<div class="dt-h">What it costs</div><p>${na("the file has neither attn_k / attn_v tables nor key_length and head_count_kv, so a note's size can't be worked out")}</p>`;
    return;
  }
  const row = (label, words, kindHtml) => { const b = kvBytes(sh, words); return `<tr><th>${label}</th><td>${kindHtml}</td>
    <td>${wk(kvB(b), kvBytesSum(sh, words))}</td><td><div class="kv-bar"><i style="width:${clamp(b / kvBytes(sh, Math.max(8192, M.ctx || 0)) * 100, 0.5, 100)}%"></i></div></td></tr>`; };
  $("#kv-sum", el).innerHTML = `<div class="dt-h">What it costs <span class="dim">notes only, worked out from the file</span></div>
    <table class="kv-table">
      ${row("this many words", n, `<span data-nonum="label">${fmt(n)}</span> words`)}
      ${row("Live's context", 8192, rd(fmt(8192), KV_SRC.liveCtx) + " words")}
      ${M.ctx ? row("the file's longest", M.ctx, rd(fmt(M.ctx), M.KN("context_length")) + " words") : ""}
    </table>
    <p class="dim kv-small">Live sets aside the whole context when it loads, so the Start page's context memory is the
      Live's context row, whatever you ask. The notepad's size grows with the words; the room for it does not.</p>`;
}

// one note: from two tables' shapes to bytes per word
function kvNote(sh) {
  const el = KV.el, r = sh.attn.find(x => x.bytes != null);
  if (!r) { $("#kv-note", el).innerHTML = `<div class="dt-h">One note</div><p class="dim">No attention layer in this file keeps notes.</p>`; return; }
  const same = sh.attn.every(x => x.bytes === r.bytes);
  $("#kv-note", el).innerHTML = `<div class="dt-h">One note <span class="dim">layer ${nm(String(r.il))}, one word</span></div>
    <div class="kv-eq">
      <div class="kv-tile kv-k"><span>key</span>${rd(fmt(r.k), r.kHow)}<small>numbers</small></div>
      <b>+</b>
      <div class="kv-tile kv-v"><span>value</span>${rd(fmt(r.v), r.vHow)}<small>numbers</small></div>
      <b>×</b>
      <div class="kv-tile"><span>${nm("F16")}</span>${rd(String(KV_NOTE_BYTES), KV_SRC.defType + "; " + KV_SRC.noteType)}<small>bytes each</small></div>
      <b>=</b>
      <div class="kv-tile kv-out"><span>a note</span>${wk(fmt(r.bytes), `(${fmt(r.k)} + ${fmt(r.v)}) × ${KV_NOTE_BYTES}`)}<small>bytes</small></div>
    </div>
    <p>${same ? `Every attention layer's note is the same size, so a word costs` : `Notes differ from layer to layer; added up, a word costs`}
      ${wk(fmt(sh.kvWord + sh.kvWordWin), `the note sizes of all ${sh.attn.length} attention layers added up` + (sh.win.length ? ` (${fmt(sh.kvWordWin)} of it in window layers)` : ""))} bytes
      in ${wk(fmt(sh.attn.length), "layers whose tables include attn_q / attn_k / attn_v (" + KV_SRC.mixer + ")")} layers.</p>
    <p class="dim kv-small">The key is much smaller than the word's own ${M.embd ? rd(fmt(M.embd), M.KN("embedding_length")) : na("the file doesn't say")} numbers:
      many question heads share a few note heads (${M.nHead && M.nHeadKV && !Array.isArray(M.nHeadKV) ? `${rd(fmt(M.nHead), M.KN("attention.head_count"))} ask, ${rd(fmt(M.nHeadKV), M.KN("attention.head_count_kv"))} keep notes` : "the file's head counts"}).
      That sharing is why a long chat still fits.</p>`;
}

// what llama.cpp really held after the last Live answer, against the worked-out notes
function kvLive(sh) {
  const el = KV.el, box = $("#kv-live", el), last = kvLast();
  if (!API.online) { box.innerHTML = `<div class="dt-h">Measured on this PC</div>${na("start icecore and ask Live a question: llama.cpp then reports the notepad it really holds")}`; return; }
  if (!last) {
    box.innerHTML = `<div class="dt-h">Measured on this PC</div><p>Ask Live a question (the button above, or the Live dock). When the answer
      ends, llama.cpp reports the notepad it really holds, and it shows up here next to the worked-out size.</p>`;
    return;
  }
  const m = last.m, d = last.d, cells = m.pos_max + 1;
  const pred = sh.known ? kvBytes(sh, cells) : null;
  const rest = pred != null ? m.state_bytes - pred : null;
  const how = "reported by llama.cpp on this PC after Live's last answer (" + KV_SRC.memDone + ")";
  box.innerHTML = `<div class="dt-h">Measured on this PC <span class="dim">after “${nm(esc(last.q))}”</span></div>
    <div class="kv-strip" data-nonum="label">
      <i class="kv-c-reused" style="flex-grow:${d.reused_tokens || 0}" data-tip="kept from the last question"></i>
      <i class="kv-c-new" style="flex-grow:${Math.max(0, (d.prompt_tokens || 0) - (d.reused_tokens || 0))}" data-tip="read this time"></i>
      <i class="kv-c-wrote" style="flex-grow:${Math.max(0, cells - (d.prompt_tokens || 0))}" data-tip="written in the answer"></i>
      <i class="kv-c-free" style="flex-grow:${Math.max(0, m.n_ctx - cells)}" data-tip="free"></i></div>
    <table class="kv-table">
      <tr><th>Words on the notepad</th><td>${ms(fmt(cells), "llama_memory_seq_pos_max + 1, " + how)} of ${ms(fmt(m.n_ctx), "llama_n_ctx, " + how)}</td></tr>
      <tr><th>Kept from the last question</th><td>${ms(fmt(d.reused_tokens || 0), "reused_tokens: " + KV_SRC.reuse)}</td></tr>
      <tr><th>What llama.cpp would save</th><td>${ms(kvB(m.state_bytes), `llama_state_seq_get_size: ${fmt(m.state_bytes)} bytes, ` + how)}</td></tr>
      <tr><th>The notes, worked out</th><td>${pred != null ? wk(kvB(pred), kvBytesSum(sh, cells)) : na("the note size can't be worked out from this file")}</td></tr>
      ${rest != null ? `<tr><th>The rest</th><td>${wk(kvB(Math.abs(rest)), `${fmt(m.state_bytes)} measured − ${fmt(pred)} worked out = ${fmt(rest)} bytes`)}${rest < 0 ? " less than the notes" : ""}</td></tr>` : ""}
    </table>
    <p class="dim kv-small">${rest == null ? "" : rest < 0 ? `llama.cpp saved less than the worked-out notes. The worked-out size assumes ${nm("F16")} notes in every attention layer; a smaller note type, or window layers that kept fewer words, would explain it.` : sh.lin.length ? `The rest is mostly the ${wk(fmt(sh.lin.length), "layers with ssm_* tables and no attention")} running memories, plus a little bookkeeping (positions, sizes).`
      : `The rest is llama.cpp's bookkeeping (positions and sizes it saves with the notes).`} What llama.cpp saves is the notepad as it would write it to disk, so it is the
      fairest measure of what the notes hold.</p>`;
}

// the three kinds of layer, counted
function kvKinds(sh) {
  const el = KV.el;
  const item = (cls, count, how, title, text) => `<div class="kv-kind"><i class="${cls}"></i><div><b>${wk(fmt(count), how)} ${title}</b><p>${text}</p></div></div>`;
  $("#kv-kinds", el).innerHTML = `<div class="dt-h">Three ways to remember</div>
    ${item("kv-c-note", sh.full.length, "attention layers that look back at every word (" + KV_SRC.mixer + ")", "notepads",
      "One note per word, kept until the chat ends. Exact, and it grows with every word.")}
    ${sh.win.length ? item("kv-c-new", sh.win.length, "attention layers with a look-back window (" + KV_SRC.mixer + ")", "short notepads",
      "Only the last words' notes are kept, like llama-server. Like a whiteboard: wiped as you go.") : ""}
    ${sh.lin.length ? item("kv-c-run", sh.lin.length, "layers with ssm_* tables and no attention (" + KV_SRC.mixer + ")", "running memories",
      "No notes at all: one memory of fixed size, rewritten as each word passes. A diary summary instead of a transcript. It never grows, but it can't look a word up exactly.") : ""}
    <p class="dim kv-small">Found in the code: <code>${esc(KV_SRC.reuse)}</code>; <code>${esc(KV_SRC.memDone)}</code>; <code>${esc(KV_SRC.swaFull)}</code>.</p>`;
}

function kvStop() {
  clearInterval(KV.timer);
  KV.el = null; KV.seen = null;
}
if (typeof registerFloor === "function") {
  registerFloor(6, { room: el => kvRoom(el), stop: kvStop, state: "shown" });
}
