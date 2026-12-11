"use strict";
// Floor 10, the renovation: what a LoRA adapter does to the words. A fine-tune repaints whole rooms; a LoRA leaves the
// walls as they were and adds a thin layer of wallpaper on some of them: two small tables (lora_a, lora_b) per wall.
// Everything here is run by icecore-probe's `lora` command on this PC (POST /api/lora, a helper job): the adapter is
// loaded once with llama.cpp's own llama_adapter_lora_init, and llama_set_adapters_lora sets its strength (scale)
// before each run. Each scale writes its own answer greedily (the top word every time, so the runs compare), and the
// adapter also reads the base model's answer word by word, so the same words are scored both ways.
// The wallpaper itself (which tables, how thin) is read from both files' headers (helper/icecore/diff.py).
// Self-contained: registerFloor(10, ...) lets the cutaway building open it as a room at #/floor/10.

const LO = { el: null, model: null, lora: "", prompt: null, top: 1, busy: false, err: "", res: null, w: -1 };
const LO_SRC = {
  cmd: "probe/icecore-probe.cpp:2767-2948 (cmd_lora: llama_adapter_lora_init, llama_set_adapters_lora per scale, greedy answers, the base answer scored at every scale)",
  run: "helper/icecore/probe.py:241-254 (lora_run: the job goes to the probe in a file)",
  route: "helper/icecore/api.py:349-365 (lora_job, POST /api/lora: placed like a trace, then the adapter's targets from both headers)",
  targets: "helper/icecore/diff.py:63-81 (lora_targets: every lora_a / lora_b pair and the table it papers over)",
};
// the strengths each run asks for: up to full (1), or past it to double (2, the most the route lets through: api.py:353)
const LO_SETS = { 1: [0, 0.5, 1], 2: [0, 1, 2] };
const loWord = s => `<span data-nonum="word">${esc(s)}</span>`;
const loVis = t => !t ? "" : t.piece_hex ? "◦" : esc(t.piece).replace(/\n/g, "↵");
const loHow = "icecore-probe's lora on this PC (" + LO_SRC.cmd + ")";
const loPct = p => (p * 100).toFixed(p >= 0.995 || p < 0.001 ? 2 : 1) + "%";

// the adapters icecore found for this model first, then any adapter it could not match to a model
function loAdapters() {
  const ms = (STATE.models && STATE.models.models) || [], out = [];
  const mine = ms.find(m => m.id === STATE.modelId);
  for (const h of (mine && mine.helpers) || []) if (h.kind === "lora") out.push({ h, mine: true });
  for (const m of ms) if (m !== mine) for (const h of m.helpers || []) if (h.kind === "lora") out.push({ h, other: m });
  for (const h of (STATE.models && STATE.models.unmatched_helpers) || []) if (h.kind === "lora") out.push({ h });
  return out;
}

function loraRoom(el) {
  LO.el = el;
  el.classList.add("lo-room");
  const intro = `<h1>The renovation</h1><p class="lead">A fine-tune repaints whole rooms. A <b>LoRA</b> leaves every wall as it
    was and adds a thin layer of <b>wallpaper</b> to some of them: two small tables per wall, multiplied together and added
    on top while the model runs. Turn the adapter up from nothing to full strength, or past it to double, and watch the words change.</p>`;
  if (!API.online || !STATE.modelId) { el.innerHTML = intro + needsHelper("the renovation") + loNone(); return; }
  const ads = loAdapters();
  if (!ads.length) { el.innerHTML = intro + `<div class="card">${loNone(true)}</div>`; return; }
  // a new model: start from its own adapter (listed first), not the one picked for the model before, and drop the old answers
  if (LO.model !== STATE.modelId) { LO.model = STATE.modelId; LO.lora = ""; LO.res = null; LO.w = -1; }
  if (!ads.some(a => a.h.id === LO.lora)) LO.lora = ads[0].h.id;
  if (LO.prompt == null) LO.prompt = (typeof BD === "object" && BD.prompt) || "Once upon a time";
  el.innerHTML = intro + `
    <div class="lo-ask card">
      <div class="lo-row"><label for="lo-a" class="lo-lab">adapter</label>
        <select id="lo-a" aria-label="The LoRA adapter">${ads.map(a => `<option value="${esc(a.h.id)}"${a.h.id === LO.lora ? " selected" : ""}>${nm(esc(a.h.file_name || a.h.name || a.h.id))}${a.mine ? "" : a.other ? " (found next to another model)" : " (no model matched)"}</option>`).join("")}</select>
        <span class="lo-on">on ${mname()}</span>
        <label for="lo-s" class="lo-lab">strengths</label>
        <select id="lo-s" aria-label="The strengths to run the adapter at">${[1, 2].map(t => `<option value="${t}"${t === LO.top ? " selected" : ""}>${LO_SETS[t].join(" · ")}${t === 1 ? " (up to full)" : " (past full, to double)"}</option>`).join("")}</select></div>
      <div class="lo-row"><label for="lo-p" class="lo-lab">the words so far</label>
        <input id="lo-p" type="text" value="${esc(LO.prompt)}" aria-label="The words the model carries on from">
        <button class="primary" id="lo-go">Renovate</button></div>
      ${loFor(ads.find(a => a.h.id === LO.lora))}
      <div id="lo-st" class="lo-st"></div>
    </div>
    <div id="lo-out"></div>`;
  $("#lo-a", el).onchange = e => { LO.lora = e.target.value; LO.res = null; loraRoom(el); };
  const sw = $("#lo-switch", el);
  if (sw) sw.onclick = async () => { await openModel(sw.dataset.id); render(); };
  $("#lo-p", el).onchange = e => { LO.prompt = e.target.value; };
  $("#lo-s", el).onchange = e => { LO.top = +e.target.value; };
  $("#lo-go", el).onclick = loRun;
  loStatus();
  if (LO.res) loDraw();
}

// an adapter only fits the model it was trained on: say which one icecore paired it with, and offer to open that one
function loFor(a) {
  if (!a || a.mine) return "";
  if (a.other) return `<p class="lo-for warn">This adapter was found next to <b>${nm(esc(a.other.name || a.other.file_name))}</b>, so it was most likely
    made for that model, not for ${mname()}. <button id="lo-switch" data-id="${esc(a.other.id)}">Open ${nm(esc(a.other.name || a.other.file_name))}</button></p>`;
  return `<p class="lo-for warn">icecore could not tell which model this adapter was made for. It only works on that one: llama.cpp refuses
    an adapter whose tables do not fit.</p>`;
}

function loNone(found) {
  return `<p class="lo-small">${found ? `icecore found no LoRA adapter on this PC. ` : ""}A LoRA adapter is a small GGUF file made for one
    base model (llama.cpp's <code data-nonum="code">convert_lora_to_gguf.py</code> makes one from a trained adapter). Put it next to its
    model, or in a folder icecore looks in, and open this room again. A tiny pair to try:
    <code data-nonum="code">ggml-org/stories15M_MOE</code> on Hugging Face (the base model and <code data-nonum="code">moe_shakespeare15M.gguf</code>,
    an adapter trained on Shakespeare).</p>`;
}

async function loRun() {
  if (LO.busy) return;
  LO.prompt = $("#lo-p", LO.el).value; LO.lora = $("#lo-a", LO.el).value; LO.top = +$("#lo-s", LO.el).value || 1;
  LO.busy = true; LO.err = ""; LO.w = -1; loStatus();
  const ask = { id: STATE.modelId, lora: LO.lora };
  let res = null, err = "";
  try {
    const job = await API.post("/api/lora", { id: ask.id, lora: ask.lora, prompt: LO.prompt, scales: LO_SETS[LO.top], max: 40 });
    res = await pollJob(job);
  } catch (e) { err = e.message; }
  LO.busy = false;
  // a run that ends after the model or the adapter changed belongs to the room before: drop it, never draw it here
  if (STATE.modelId !== ask.id || LO.lora !== ask.lora) { loStatus(); return; }
  if (res) LO.res = res;
  LO.err = err;
  if (LO.el) { loStatus(); if (LO.res) loDraw(); }
}
function loStatus() {
  const s = LO.el && $("#lo-st", LO.el); if (!s) return;
  s.innerHTML = LO.busy ? `<span class="pulse">llama.cpp is loading the model and the adapter, then writing at each strength…</span>`
    : LO.err ? `<span class="warn">${esc(LO.err)}</span>` : "";
}

function loDraw() {
  const r = LO.res, out = LO.el && $("#lo-out", LO.el); if (!out || !r) return;
  const runs = r.runs || [], base = runs.find(x => x.scale === 0);
  out.innerHTML = `<div class="lo-grid">
      <div class="card" id="lo-wall"></div>
      <div class="card" id="lo-runs"></div>
    </div>
    <div class="card" id="lo-same"></div>
    <p class="lo-small">Found in the code: ${Object.values(LO_SRC).map(s => `<code data-nonum="code">${esc(s)}</code>`).join("; ")}</p>`;
  loWall(r); loRuns(runs, base); loSame(r, base);
}

// the wallpaper: which walls, and how thin, from both files' headers
function loWall(r) {
  const T = r.targets || {}, rows = T.targets || [];
  let base = 0, paper = 0;
  const kinds = {};
  for (const t of rows) {
    if (!t.base_shape || !t.lora_a || !t.lora_b) continue;
    const n = t.base_shape.reduce((a, b) => a * b, 1);
    const p = t.lora_a.reduce((a, b) => a * b, 1) + t.lora_b.reduce((a, b) => a * b, 1);
    base += n; paper += p;
    const k = t.table.replace(/^blk\.\d+\./, "").replace(/\.weight$/, "");
    const K = kinds[k] = kinds[k] || { n: 0, layers: new Set(), rank: t.rank };
    K.n++; const m = /^blk\.(\d+)\./.exec(t.table); if (m) K.layers.add(+m[1]);
  }
  const ranks = [...new Set(rows.map(t => t.rank).filter(x => x != null))];
  $("#lo-wall", LO.el).innerHTML = `<div class="lo-h">The wallpaper <span class="dim">${nm(esc(T.adapter || ""))}, read from both headers</span></div>
    <div class="lo-big">
      <div><b>${rd(fmt(T.n_targets || 0), "lora_a / lora_b pairs in the adapter's tensor table")}</b><span>walls papered</span></div>
      <div><b>${ranks.length === 1 ? rd(fmt(ranks[0]), "the rank: lora_a's second dimension") : ranks.length ? rd(ranks.join(", "), "the ranks: lora_a's second dimension") : na("the adapter's tables have no rank")}</b><span>rank (how thin)</span></div>
      <div><b>${base ? wk(loPct(paper / base), `the adapter's ${fmt(paper)} numbers (lora_a + lora_b, every pair) ÷ the ${fmt(base)} numbers of the tables they cover`) : na("no base shapes to compare")}</b><span>as many numbers as the walls</span></div>
    </div>
    <table class="lo-tab"><thead><tr><th>wall</th><th>layers</th><th>each wall</th><th>its paper</th></tr></thead><tbody>
      ${Object.entries(kinds).map(([k, K]) => {
        const t = rows.find(x => x.table.replace(/^blk\.\d+\./, "").replace(/\.weight$/, "") === k);
        return `<tr><td>${nm(esc(k))}</td><td>${K.layers.size ? rd(fmt(K.layers.size), "layers with this wall papered, counted from the table names") : `<span data-nonum="label">after the last layer</span>`}</td>
          <td>${t.base_shape ? rd(t.base_shape.map(fmt).join(" × "), "the base table's shape") : na()}</td>
          <td>${rd(t.lora_a.map(fmt).join(" × "), "lora_a's shape")} + ${rd(t.lora_b.map(fmt).join(" × "), "lora_b's shape")}</td></tr>`;
      }).join("")}</tbody></table>
    <p class="lo-small">Each wall's change is <code data-nonum="code">lora_b × lora_a</code>, scaled by
      ${T.alpha != null ? `alpha ${rd(String(T.alpha), "adapter.lora.alpha in the adapter's header")} ÷ rank` : "alpha ÷ rank"} and by the strength below.
      The walls themselves are never touched: with the adapter turned all the way down, the model is exactly the base model.</p>`;
}

// each strength writes its own answer
function loRuns(runs, base) {
  const bw = base ? base.steps.map(s => s.id) : [];
  const leave = run => { for (let i = 0; i < run.steps.length; i++) if (run.steps[i].id !== bw[i]) return i; return -1; };
  $("#lo-runs", LO.el).innerHTML = `<div class="lo-h">Three strengths, three answers <span class="dim">greedy: the top word every time</span></div>
    ${runs.map(run => {
      const at = run === base ? -1 : leave(run);
      const words = run.steps.filter(s => !s.eog).map((s, i) => `<span class="lo-w${at >= 0 && i >= at ? " off" : ""}" data-tip="${esc(`word ${i + 1}: ${loPct(s.p)} sure`)}">${loVis(s)}</span>`).join("");
      return `<div class="lo-run"><div class="lo-scale"><b>${run.scale === 0 ? "no adapter" : `strength ${rd(String(run.scale), "the scale passed to llama_set_adapters_lora")}`}</b>
        <span>${run === base ? "the base model, as it ships" : at < 0 ? "the same words as the base model" : `leaves the base model's path at word ${ms(fmt(at + 1), "the first word that differs from the base model's answer")}`}</span></div>
        <div class="lo-text"><span class="lo-prompt">${esc(LO.prompt)}</span>${words}</div></div>`;
    }).join("")}`;
}

// the base model's own words, scored by every strength
function loSame(r, base) {
  const box = $("#lo-same", LO.el), S = r.same_words || [];
  if (!base || !S.length) { box.innerHTML = `<div class="lo-h">The same words, both ways</div><p class="lo-small">The base model wrote nothing to score.</p>`; return; }
  const at0 = S.find(x => x.scale === 0), full = S[S.length - 1];
  const words = at0.words;
  // the one-pass reading against writing word by word: the same weights, so any gap is rounding. With quantized tables
  // the batch path rounds differently: Qwen3 0.6B Q8_0 on the CPU gave 3.60 points, its F16 copy 0.02, one word per batch 0;
  // Qwen3 30B A3B Q4_K_M (an expert model) 17.18 points, one word per batch 0
  const gap = Math.max(...words.map((w, i) => Math.abs(w.p - (base.steps[i] ? base.steps[i].p : w.p))));
  let up = 0, down = 0, big = null;
  words.forEach((w, i) => { const d = full.words[i].p - w.p; if (d > 0.005) up++; else if (d < -0.005) down++; if (!big || Math.abs(d) > Math.abs(big.d)) big = { i, d }; });
  const i = LO.w >= 0 && LO.w < words.length ? LO.w : big.i;
  box.innerHTML = `<div class="lo-h">The same words, both ways <span class="dim">the base model's answer, word by word: how sure each strength is of it · click a word</span></div>
    <div class="lo-chips">${words.map((w, k) => {
      const d = full.words[k].p - w.p;
      return `<button class="lo-chip${k === i ? " on" : ""}${d > 0.005 ? " up" : d < -0.005 ? " down" : ""}" data-k="${k}">
        <span class="lo-cw">${loVis(w)}</span>
        <span class="lo-bars">${S.map(s => `<i style="height:${(s.words[k].p * 100).toFixed(1)}%" class="s${String(s.scale).replace(".", "")}"></i>`).join("")}</span></button>`;
    }).join("")}</div>
    <div class="lo-key" data-nonum="label">${S.map(s => `<span><i class="s${String(s.scale).replace(".", "")}"></i>${s.scale === 0 ? "no adapter" : "strength " + s.scale}</span>`).join("")}</div>
    <div class="lo-pick" id="lo-pick"></div>
    <p class="lo-small">At ${full.scale === 1 ? "full strength" : "strength " + full.scale} the adapter is surer of ${ms(fmt(up), "words whose chance rose by more than half a point at the top strength")} of the base model's words and
      less sure of ${ms(fmt(down), "words whose chance fell by more than half a point at the top strength")}. Reading the answer in one pass gives the same chances
      as writing it word by word to within ${ms((gap * 100).toFixed(2) + " points", "the largest difference, at no adapter, between the chance of each word when it was written and when the whole answer was read in one pass")}:
      ${gap >= 0.005 ? `the gap is rounding, not another model. llama.cpp works out a batch of words with other rounding than one word
      at a time, and with quantized tables (most GGUF files) that can move a chance by a few points, and by more than ten on some expert
      models. With F16 tables, or one word at a time, the two agree almost exactly.` : "the same sums, added up in a different order."}</p>`;
  for (const b of box.querySelectorAll(".lo-chip")) b.onclick = () => { LO.w = +b.dataset.k; loSame(r, base); };
  const pick = $("#lo-pick", LO.el);
  pick.innerHTML = `<div class="lo-ph">word ${ms(fmt(i + 1), "its place in the base model's answer")}: ${loWord(words[i].piece || "")}</div>
    <div class="lo-cols">${S.map(s => {
      const w = s.words[i];
      return `<div class="lo-col"><div class="lo-ct">${s.scale === 0 ? "no adapter" : "strength " + rd(String(s.scale), "the scale passed to llama_set_adapters_lora")}</div>
        <div class="lo-cp">${ms(loPct(w.p), "the chance this strength gives the base model's word here: softmax over the whole vocabulary, " + loHow)}</div>
        <ol>${w.top.map(t => `<li${t.id === w.id ? ' class="me"' : ""}>${loWord(loVis(t))} ${ms(loPct(t.p), "this word's chance, " + loHow)}</li>`).join("")}${
          w.top.some(t => t.id === w.id) ? "" : `<li class="me" value="${w.rank + 1}">${loWord(loVis(w))} ${ms(loPct(w.p), "the base model's word, " + loHow)}</li>`}</ol>
        ${w.top.some(t => t.id === w.id) ? "" : `<div class="lo-ct">the base model's word is now number ${ms(fmt(w.rank + 1), "its rank: how many words this strength finds likelier, plus one")}</div>`}</div>`;
    }).join("")}</div>`;
}

function loStop() { LO.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(10, { room: el => loraRoom(el), stop: loStop, state: "shown" });
}
