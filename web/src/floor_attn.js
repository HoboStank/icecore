"use strict";
// Floor 5, the factory floor: one word looking back. At every attention layer, each head shines a spotlight on the
// words before it; the brightness is the share of attention the word gives each one (they add up to one per head).
// Every share here is llama.cpp's own, read on this PC: icecore-probe's `attn` request (POST /api/live/attn) runs the
// prompt once on a small second context with flash attention off and reads the kq_soft_max node of every attention
// layer through the eval callback (probe/icecore-probe.cpp attn_request). The page only averages heads and layers, and
// each average says so.
// Self-contained: registerFloor(5, ...) lets the cutaway building open it as a room at #/floor/5.

const AT = {
  el: null,
  q: null,           // the prompt (null: the building's)
  think: false,
  word: -1,          // the token whose look-back is shown (-1: the last)
  res: null,         // the last /api/live/attn answer
  busy: false, err: "",
  layer: null,       // the layer opened in the head view (null: the average)
  head: null,        // one head of that layer (null: the heads' average)
};
const AT_SRC = {
  request: "probe/icecore-probe.cpp:1606-1686 (attn_request: one run, a small second context, flash attention off)",
  callback: "probe/icecore-probe.cpp:1512-1562 (attn_cb: the word's row of kq_soft_max-<layer>, every head, and its mask row)",
  noFlash: "probe/icecore-probe.cpp:1628 (flash attention fuses this step, so it is switched off for this run only)",
  swaFull: "probe/icecore-probe.cpp:1627 (window layers keep every cell, so cell i is word i in every layer)",
  maxTok: "probe/icecore-probe.cpp:1492 (the word must be one of the first 512 tokens)",
  helper: "helper/icecore/live.py:310 and helper/icecore/api.py:248 (POST /api/live/attn)",
};
const atHow = "llama.cpp's own share on this PC: kq_soft_max, read by icecore-probe's attn request";

function atWord(t) {
  if (!t) return "";
  if (t.piece_hex) return `<span class="at-w at-part" data-nonum="word" data-tip="part of a character: bytes ${esc(t.piece_hex)}">◦</span>`;
  const s = esc(t.piece).replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/ /g, `<span class="at-sp">·</span>`);
  return `<span class="at-w" data-nonum="word">${s || "∅"}</span>`;
}
const atPlain = t => !t ? "" : t.piece_hex ? "(part of a character)" : t.piece.replace(/\n/g, "↵");
const atPct = p => p >= 0.995 ? "100%" : p >= 0.1 ? (p * 100).toFixed(0) + "%" : p >= 0.01 ? (p * 100).toFixed(1) + "%" : p > 0 ? "<1%" : "0%";
// a warm-to-cold ramp in the page's own colours: dark ice to bright glow
const atHeat = p => `rgba(var(--s0-rgb),${(0.06 + 0.94 * Math.sqrt(clamp(p, 0, 1))).toFixed(3)})`;

// ---- the room ----
function attnRoom(el) {
  AT.el = el;
  el.classList.add("at-room");
  const intro = `<h1>Looking back</h1><p class="lead">At every attention layer the word turns round and looks at the words behind it
    on the belt. Each <b>head</b> is a spotlight: it splits one whole of attention over the earlier words, and what it picks up
    is mixed into the word's numbers. Bright means looked at. These are ${API.online && lxOn() ? mname() + "'s" : "the model's"} real
    spotlights, read from llama.cpp as it ran on this PC.</p>`;
  const links = `<p class="at-links">${FLOORS[5].links.map(([t, h]) => `<a class="btn" href="${h}">${esc(t)}</a>`).join(" ")}</p>`;
  if (!API.online) { el.innerHTML = intro + needsHelper("one word looking back") + atFacts() + links; return; }
  if (!lxOn()) {
    const st = LX.state, loading = LX.busy || (st && ["loading", "measuring"].includes(st.phase));
    el.innerHTML = intro + `<div class="card at-need"><h2>${loading ? "Loading the model…" : "Load the model to watch it look back"}</h2>
      <p>${loading ? `<span class="pulse">llama.cpp is loading ${mname()}.</span> This room fills in by itself when it's ready.`
        : `The spotlights are read while the model runs, so ${mname()} has to be loaded. Switching Live on loads it.`}</p>
      ${loading ? "" : `<button class="primary" id="at-on">Switch Live on for ${mname()}</button>`}</div>` + atFacts() + links;
    const b = $("#at-on", el); if (b) b.onclick = () => lxSwitch(true);
    return;
  }
  if (AT.q == null) AT.q = typeof BD !== "undefined" ? BD.prompt : "Why does ice float?";
  el.innerHTML = intro + `
    <div class="at-ask">
      <label for="at-q" class="at-lab2">The prompt</label>
      <input type="text" id="at-q" value="${esc(AT.q)}" aria-label="The prompt the model reads">
      <label class="at-think"><input type="checkbox" id="at-think"${AT.think ? " checked" : ""}> let it think first</label>
      <button class="primary" id="at-go">Look back from the last word</button>
      <span id="at-status" class="at-status"></span>
    </div>
    <div class="card at-belt-card"><div class="at-h">The belt <span class="dim">every word the model read, in its own chat template. Click one to stand on it.</span></div>
      <div id="at-belt" class="at-belt"></div></div>
    <div class="at-grid">
      <div class="card"><div class="at-h">Every layer <span class="dim" id="at-gridnote">rows are layers, columns the earlier words</span></div>
        <div id="at-map" class="at-map"></div></div>
      <div>
        <div class="card"><div class="at-h">One layer, head by head <span class="dim" id="at-lname"></span></div><div id="at-heads"></div></div>
        <div class="card" id="at-facts-live"></div>
      </div>
    </div>` + links;
  $("#at-q", el).oninput = e => { AT.q = e.target.value; };
  $("#at-think", el).onchange = e => { AT.think = e.target.checked; };
  $("#at-go", el).onclick = () => { AT.word = -1; atFetch(); };
  $("#at-q", el).onkeydown = e => { if (e.key === "Enter") { AT.word = -1; atFetch(); } };
  if (AT.res) atDraw(); else atFetch();
}

async function atFetch() {
  if (AT.busy || !AT.el) return;
  AT.busy = true; AT.err = "";
  atStatus();
  try {
    AT.res = await API.post("/api/live/attn", { messages: [{ role: "user", content: AT.q }], think: AT.think, word: AT.word });
    AT.layer = null; AT.head = null;
  } catch (e) { AT.err = e.message; }
  AT.busy = false;
  if (AT.el) { atStatus(); if (AT.res) atDraw(); }
}
function atStatus() {
  const s = AT.el && $("#at-status", AT.el); if (!s) return;
  s.innerHTML = AT.busy ? `<span class="pulse">llama.cpp is reading the prompt once more, with flash attention off, and the probe is copying every spotlight…</span>`
    : AT.err ? `<span class="err">${esc(AT.err)}</span>` : AT.res ? `read in ${ms(fmt(Math.round(AT.res.attn.attn_ms)) + " ms", "the whole attn request on this PC, from the probe's clock")}` : "";
}

// the heads' average for one layer (worked), or one head (measured)
function atRow(L, head) {
  if (head != null) return L.heads[head];
  const n = L.heads[0].length, out = new Array(n).fill(0);
  for (const h of L.heads) for (let c = 0; c < n; c++) out[c] += h[c] / L.heads.length;
  return out;
}

function atDraw() {
  const el = AT.el, a = AT.res && AT.res.attn; if (!el || !a) return;
  const toks = a.tokens, w = a.word, seen = a.layers.filter(L => L.seen);
  // the belt: every token, the chosen one lit, the others glowing by the average over every seen layer (worked)
  const avg = new Array(toks.length).fill(0);
  for (const L of seen) { const r = atRow(L); for (let c = 0; c < r.length; c++) avg[c] += r[c] / seen.length; }
  const focus = AT.layer != null ? atRow(a.layers[AT.layer], AT.head) : avg;
  $("#at-belt", el).innerHTML = toks.map((t, i) => {
    const p = focus[i];
    const tip = i === w ? "the word standing here: everything left of it is what it can look at"
      : `${esc(atPlain(t))}: ${atPct(p)} of the attention${AT.layer != null ? ` in layer ${AT.layer}${AT.head != null ? `, head ${AT.head}` : ", heads averaged"}` : ", averaged over every head of every attention layer"}`;
    return `<button class="at-tok${i === w ? " here" : ""}" data-i="${i}" style="${i < w || i === w ? `background:${i === w ? "var(--s2)" : atHeat(p)}` : ""}"
      data-tip="${esc(tip)}">${atWord(t)}</button>`;
  }).join("") + (a.prompt_tokens > toks.length ? `<span class="dim at-more" data-nonum="label">… and the words after it, which it can't see</span>` : "");
  $$("#at-belt .at-tok", el).forEach(b => b.onclick = () => { const i = +b.dataset.i; if (i !== w) { AT.word = i; atFetch(); } });

  // the map: one row per attention layer, one column per earlier word, the heads averaged (worked)
  const n = toks.length, cell = Math.max(4, Math.min(22, Math.floor(560 / n))), rowH = Math.max(5, Math.min(14, Math.floor(330 / Math.max(1, seen.length))));
  const W = 46 + n * cell + 4, H = seen.length * rowH + 4;
  const box = $("#at-map", el); box.innerHTML = "";
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, class: "at-svg", role: "img", "aria-label": "attention: layers by earlier words" }, box);
  seen.forEach((L, k) => {
    const r = atRow(L), y = H - 2 - (k + 1) * rowH;
    const g = S("g", { class: "at-lrow" + (AT.layer === L.il ? " on" : ""), "data-il": L.il }, svg);
    TL(g, { x: 42, y: y + rowH - 1.5, "text-anchor": "end", class: "at-lab", text: "layer " + L.il });
    r.forEach((p, c) => S("rect", { x: 46 + c * cell, y, width: cell - 0.6, height: rowH - 0.6, style: "fill:" + atHeat(p),
      "data-tip": `<b>layer ${L.il} → ${esc(atPlain(toks[c]))}</b><br>${atPct(p)}: the ${L.n_head} heads' shares averaged (worked out from ${atHow})`, "data-nonum": "label" }, g));
    if (L.visible >= 0 && L.visible < n) S("rect", { x: 46 + L.first_visible * cell, y, width: L.visible * cell, height: rowH, class: "at-win" }, g);
    g.onclick = () => { AT.layer = AT.layer === L.il ? null : L.il; AT.head = null; atDraw(); };
  });
  $("#at-gridnote", el).innerHTML = `${ms(fmt(seen.length), "attention layers whose kq_soft_max the probe read (" + AT_SRC.callback + ")")} attention layers ×
    ${ms(fmt(n), "tokens up to and including the word, as llama.cpp cut the prompt")} words · click a layer`;
  atHeads(a);
  atLiveFacts(a);
}

// one layer: a row per head, so you can see heads that each look somewhere different
function atHeads(a) {
  const el = AT.el, box = $("#at-heads", el), toks = a.tokens;
  const L = AT.layer != null ? a.layers[AT.layer] : a.layers.filter(x => x.seen).slice(-1)[0];
  if (!L) { box.innerHTML = ""; return; }
  $("#at-lname", el).innerHTML = AT.layer != null ? `layer ${nm(String(L.il))}` : `the last attention layer, ${nm(String(L.il))} (click a row on the left for another)`;
  const top = h => { const r = L.heads[h]; let bi = 0; r.forEach((p, i) => { if (p > r[bi]) bi = i; }); return bi; };
  box.innerHTML = `<div class="at-heads">${L.heads.map((r, h) => `<div class="at-hrow${AT.head === h ? " on" : ""}" data-h="${h}">
      <span class="at-hn" data-nonum="label">head ${h}</span>
      <div class="at-hbar">${r.map((p, c) => `<i style="flex-grow:1;background:${atHeat(p)}" data-tip="${esc(`<b>head ${h} → ${esc(atPlain(toks[c]))}</b><br>`)}${esc(atPct(p))}<br>${esc(atHow)}" data-nonum="label"></i>`).join("")}</div>
      <span class="at-top" data-tip="the word this head looks at most">${atWord(toks[top(h)])} ${ms(atPct(r[top(h)]), atHow)}</span></div>`).join("")}</div>
    <p class="dim at-small">Click a head to light the belt with that one spotlight. ${L.sum_min < 0.999 ? `This layer's heads hand out only
      ${ms(atPct(L.sum_min), "the smallest head's row sum, " + atHow)} to ${ms(atPct(L.sum_max), "the largest head's row sum, " + atHow)} of their attention to words; the rest goes to a <b>sink</b> the model keeps for “look at nothing”.` : ""}
      ${L.visible >= 0 && L.visible < toks.length ? `This is a <b>window</b> layer: its mask lets the word see only the last ${ms(fmt(L.visible), "cells its mask row leaves open (" + AT_SRC.callback + ")")} words (the outlined part on the left).` : ""}
      Ran on <code>${esc(L.ran_on || "?")}</code>.</p>`;
  $$(".at-hrow", box).forEach(r => r.onclick = () => { const h = +r.dataset.h; AT.head = AT.head === h ? null : h; AT.layer = L.il; atDraw(); });
}

// what the probe says about the run, and where to check it
function atLiveFacts(a) {
  const box = $("#at-facts-live", AT.el);
  const seen = a.layers.filter(L => L.seen);
  const self = seen.reduce((s, L) => s + atRow(L)[a.word] / seen.length, 0), first = seen.reduce((s, L) => s + atRow(L)[0] / seen.length, 0);
  box.innerHTML = `<div class="at-h">What this run shows</div>
    <table class="at-table">
      <tr><th>Looks at itself</th><td>${wk(atPct(self), "the word's share to its own cell, averaged over every head of every attention layer (" + atHow + ")")}</td></tr>
      <tr><th>Looks at the very first word</th><td>${wk(atPct(first), "the share to cell 0, averaged the same way. Many models park spare attention on the first word.")}</td></tr>
      <tr><th>Layers with attention</th><td>${ms(fmt(seen.length), "layers whose kq_soft_max was read")} of ${rd(fmt(a.n_layer), "llama_model_n_layer")}</td></tr>
      <tr><th>Spill past the word</th><td>${ms(Math.max(...seen.map(L => L.outside)).toFixed(4), "the most any head gave to cells after the word: the mask should make this zero")}</td></tr>
    </table>
    <p class="dim at-small">Found in the code: <code>${esc(AT_SRC.request)}</code>; <code>${esc(AT_SRC.callback)}</code>; <code>${esc(AT_SRC.noFlash)}</code>;
      <code>${esc(AT_SRC.helper)}</code>. The table is read on a second, small context, so Live's own notepad is not touched.</p>`;
}

// without the helper: what the file says about the spotlights
function atFacts() {
  if (!M) return "";
  const attn = M.layers.filter(L => L.mixer === "attention").length;
  return `<div class="card at-facts"><div class="at-h">From the file</div><table class="at-table">
    <tr><th>Layers that look back</th><td>${wk(fmt(attn), "layers whose tables include attn_q / attn_k / attn_v (web/src/arch.js:83-116)")} of ${rd(fmt(M.layers.length), M.KN("block_count"))}</td></tr>
    <tr><th>Spotlights per layer</th><td>${M.nHead ? rd(Array.isArray(M.nHead) ? "varies" : fmt(M.nHead), M.KN("attention.head_count")) : na("the file doesn't say")}</td></tr>
    <tr><th>Note heads they share</th><td>${M.nHeadKV ? rd(Array.isArray(M.nHeadKV) ? "varies" : fmt(M.nHeadKV), M.KN("attention.head_count_kv")) : na("the file doesn't say")}</td></tr>
    </table></div>`;
}

function atStop() { AT.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(5, { room: el => attnRoom(el), stop: atStop, state: "shown" });
}
