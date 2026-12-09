"use strict";
// Floor 4, numbered bricks: the tokenizer. The model never sees letters; your text is cut into pieces from a fixed list
// (the vocabulary), and each piece's number is all it gets. Every cut here is llama.cpp's own, on this PC:
// icecore-probe's `tokenize` (POST /api/tokenize) with the model's own vocabulary, add_bos as the file asks and special
// tokens parsed, like llama-tokenize (probe/icecore-probe.cpp cmd_tokenize; checked id for id by probe/check_tokenize.py).
// Self-contained: registerFloor(4, ...) lets the cutaway building open it as a room at #/floor/4.

const TK = { el: null, text: null, special: true, res: null, busy: false, err: "", hover: -1 };
const TK_SRC = {
  cmd: "probe/icecore-probe.cpp:616 (cmd_tokenize: llama_tokenize with the model's vocabulary, llama-tokenize's defaults)",
  check: "probe/check_tokenize.py (the probe's cut checked id for id against llama-tokenize)",
  route: "helper/icecore/api.py:288-294 (POST /api/tokenize)",
};
const TK_COLORS = ["var(--s0)", "var(--s1)", "var(--s2)", "var(--s3)", "var(--exp)", "var(--full)"];
const tkVis = s => esc(s).replace(/ /g, `<span class="tp-sp">·</span>`).replace(/\n/g, "↵").replace(/\t/g, "⇥");

// the variants cut side by side: the same word, written a little differently, cuts differently
function tkVariants(t) {
  const w = (t.trim().split(/\s+/)[0] || "ice").replace(/[^\p{L}\p{N}'-]/gu, "") || "ice";
  return [...new Set([t, w, " " + w, w.toUpperCase(), w.toLowerCase() + w.toLowerCase(), "12345 + 678 = 13023"])].slice(0, 6);
}

function tokenizerRoom(el) {
  TK.el = el;
  el.classList.add("tk-room");
  const intro = `<h1>Numbered bricks</h1><p class="lead">The model can't read letters. Your text is cut into bricks from a fixed
    list, the <b>vocabulary</b>, and the model only ever gets each brick's number. Common words are one brick; rare ones are
    built from several. A space usually belongs to the word after it.</p>`;
  if (!API.online || !STATE.modelId) { el.innerHTML = intro + needsHelper("your text cut into bricks") + tkFacts(); return; }
  if (TK.text == null) TK.text = typeof BD !== "undefined" ? BD.prompt : "Why does ice float?";
  el.innerHTML = intro + `
    <div class="tp-ask"><label for="tk-q" class="tp-lab">Your text</label>
      <input type="text" id="tk-q" value="${esc(TK.text)}" aria-label="The text to cut">
      <label class="tp-lab" data-tip="Ticked, a marker written as text (like &lt;|im_start|&gt;) becomes its one control brick, as in a chat. Unticked, it is cut like any other letters."><input type="checkbox" id="tk-sp"${TK.special ? " checked" : ""}> markers as one brick</label>
      <button class="primary" id="tk-go">Cut it</button><span id="tk-st" class="tp-st"></span></div>
    <div class="tp-grid">
      <div class="card"><div class="tp-h">The bricks <span class="dim">hover one for its number</span></div><div id="tk-bricks" class="tk-bricks"></div>
        <div id="tk-ids" class="tk-ids"></div></div>
      <div><div class="card" id="tk-sum"></div><div class="card" id="tk-vars"></div></div>
    </div>`;
  const go = () => { TK.text = $("#tk-q", el).value; tkFetch(); };
  $("#tk-go", el).onclick = go;
  $("#tk-q", el).onkeydown = e => { if (e.key === "Enter") go(); };
  $("#tk-sp", el).onchange = e => { TK.special = e.target.checked; tkFetch(); };
  if (TK.res && TK.res.text === TK.text) tkDraw(); else tkFetch();
}

async function tkFetch() {
  if (TK.busy || !TK.el) return;
  TK.busy = true; TK.err = ""; tkSt();
  try {
    const r = await API.post("/api/tokenize", { id: STATE.modelId, texts: tkVariants(TK.text).map(s => s.replace(/[\r\n]+/g, " ")), parse_special: TK.special });
    r.text = TK.text; TK.res = r;
  } catch (e) { TK.err = e.message; }
  TK.busy = false; if (TK.el) { tkSt(); if (TK.res) tkDraw(); }
}
function tkSt() {
  const s = TK.el && $("#tk-st", TK.el); if (!s) return;
  s.innerHTML = TK.busy ? `<span class="pulse">llama.cpp is cutting…</span>` : TK.err ? `<span class="err">${esc(TK.err)}</span>` : "";
}

const tkHow = "llama.cpp's tokenizer on this PC, through icecore-probe's tokenize (" + TK_SRC.cmd + ")";
function tkDraw() {
  const el = TK.el, r = TK.res; if (!el || !r) return;
  const main = r.texts[0], toks = main.tokens;
  $("#tk-bricks", el).innerHTML = toks.map((t, i) => `<span class="tk-b" data-nonum="word" data-i="${i}" style="--c:${TK_COLORS[i % TK_COLORS.length]}"
      data-tip="${esc(`<b>brick ${i + 1}</b><br>number ${t.id} in the vocabulary${t.piece_hex ? "<br>part of a character: bytes " + t.piece_hex : ""}<br>${tkHow}`)}">${t.piece_hex ? "◦" : tkVis(t.piece) || "∅"}</span>`).join("");
  $("#tk-ids", el).innerHTML = `<span class="dim">what the model gets:</span> ` + toks.map((t, i) => `<span class="tk-id" data-i="${i}" style="--c:${TK_COLORS[i % TK_COLORS.length]}">${ms(String(t.id), "this brick's number, " + tkHow)}</span>`).join(" ");
  const hl = i => $$("[data-i]", el).forEach(x => x.classList.toggle("hl", +x.dataset.i === i));
  $$(".tk-b, .tk-id", el).forEach(x => { x.onmouseenter = () => hl(+x.dataset.i); x.onmouseleave = () => hl(-1); });
  const chars = [...main.text].length;
  $("#tk-sum", el).innerHTML = `<div class="tp-h">Counted</div><table class="tp-table">
    <tr><th>Characters</th><td>${wk(fmt(chars), "characters in your text, counted on this page")}</td></tr>
    <tr><th>Bricks</th><td>${ms(fmt(main.n_tokens), tkHow)}</td></tr>
    <tr><th>Characters per brick</th><td>${main.n_tokens ? wk((chars / main.n_tokens).toFixed(2), `${chars} characters ÷ ${main.n_tokens} bricks`) : na("no bricks")}</td></tr>
    <tr><th>The vocabulary</th><td>${ms(fmt(r.n_vocab), "llama_vocab_n_tokens, as llama.cpp loaded it from the file")} bricks to pick from</td></tr>
    <tr><th>Start brick added</th><td data-nonum="label">${r.settings && r.settings.add_bos ? "yes: the file asks for one" : "no: the file doesn't ask for one"}</td></tr></table>
    <p class="dim tp-small">Found in the code: <code>${esc(TK_SRC.cmd)}</code>; <code>${esc(TK_SRC.check)}</code>; <code>${esc(TK_SRC.route)}</code>.</p>`;
  $("#tk-vars", el).innerHTML = `<div class="tp-h">Same word, different bricks</div>` + r.texts.slice(1).map(x => `<div class="tk-var">
      <span class="tk-vt" data-nonum="word"><code>${tkVis(x.text)}</code></span><span class="tk-vb">${x.tokens.map((t, i) => `<i data-nonum="word" style="--c:${TK_COLORS[i % TK_COLORS.length]}">${t.piece_hex ? "◦" : tkVis(t.piece)}</i>`).join("")}</span>
      <span class="tk-vn">${ms(fmt(x.n_tokens), tkHow)}</span></div>`).join("") +
    `<p class="dim tp-small">A leading space, capitals or a doubled word change the cut. Numbers are often cut digit by digit or in short groups, which is one reason sums are hard for a model.</p>`;
}

function tkFacts() {
  if (!M) return "";
  const kind = M.meta["tokenizer.ggml.model"], pre = M.meta["tokenizer.ggml.pre"];
  return `<div class="card"><div class="tp-h">From the file</div><table class="tp-table">
    <tr><th>Vocabulary</th><td>${M.vocab ? rd(fmt(M.vocab), M.vocabHow) : na("the file doesn't say")} bricks</td></tr>
    <tr><th>Merge rules</th><td>${typeof mergesLen === "function" && mergesLen(M) ? rd(fmt(mergesLen(M)), "length of tokenizer.ggml.merges") : na("this file has no merges table")}</td></tr>
    <tr><th>Kind</th><td>${kind ? nm(esc(String(kind)), "tokenizer.ggml.model, read from the file") : na("the file doesn't say")}${pre ? ` · pre-cut ${nm(esc(String(pre)), "tokenizer.ggml.pre, read from the file")}` : ""}</td></tr>
    </table></div>`;
}

function tkStop() { TK.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(4, { room: el => tokenizerRoom(el), stop: tkStop, state: "shown" });
}
