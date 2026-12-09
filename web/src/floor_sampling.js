"use strict";
// Floor 7, the dice tray: how the next word is picked. The model scores every word it knows; llama.cpp's sampler chain
// then throws out the long shots (top-k, top-p), reshapes what is left (temperature) and rolls a weighted die (dist).
// Every number here comes from icecore-probe's `dice` request (POST /api/live/dice): the same four llama.cpp samplers
// Live's chain uses, run one at a time on the model's real scores, on this PC. The page only adds up what the probe
// sent (renormalising, running sums, counting rolls), and each of those says so.
// Self-contained: VIEWS.dice draws it at #/dice, and registerFloor(7, ...) lets the cutaway building open it as a room.

const DT = {
  q: "Why does ice float?",
  think: false,
  k: 40, p: 0.95, t: 0.8, seed: 42,
  rolls: 0,             // how many times the die has been thrown (the probe throws them all again, from the seed)
  res: null,            // the last /api/live/dice answer: {dice, done, model, probe}
  busy: false, again: false, err: "",
  preset: "probe",
  el: null,             // the element the room draws into
  timer: null,
  last: -1,             // the roll the needle shows
  wr: null,             // "write it both ways": {greedy: {...}, dials: {...}}
};
const DT_ROWS = 14;     // words shown in the tray (the rest of what top-k kept is summed in one row)
const DT_MAX_ROLLS = 2000;
const DT_COLORS = ["var(--s0)", "var(--s1)", "var(--s2)", "var(--s3)", "var(--exp)", "var(--full)", "var(--emb)", "var(--out)",
  "var(--lin)", "var(--shared)", "var(--ple)", "var(--win)"];
const dtColor = i => DT_COLORS[i % DT_COLORS.length];
// where each fact was found, so every claim on this page can be checked in the code
const DT_SRC = {
  liveAsk: "web/src/live_explore.js:216",           // lxSend: /api/live/ask with no temp
  helperTemp: "helper/icecore/live.py:268-273",      // ask() passes temp (and top_k, top_p) on only when sent
  probeTemp: "probe/icecore-probe.cpp:2291-2292",   // the probe's default temp is 0
  probeGreedy: "probe/icecore-probe.cpp:2405",      // temp 0: the greedy sampler, no die
  probeChain: "probe/icecore-probe.cpp:2404-2411",  // top-k, top-p, temp, dist
  probeDice: "probe/icecore-probe.cpp:2086-2263",   // the dice request: the same samplers one at a time
  llamaDefaults: "llama.cpp b13019 common/common.h:237-243",
  llamaDist: "llama.cpp b13019 src/llama-sampler.cpp:1157-1229",
  llamaTopP: "llama.cpp b13019 src/llama-sampler.cpp:1556-1609",
  llamaTemp: "llama.cpp b13019 src/llama-sampler.cpp:266-292",
  llamaTopK: "llama.cpp b13019 src/llama-sampler.cpp:322-339",
};
// the dial settings people start from (the file's own, when it has them, is added in dtPresets)
const DT_PRESETS = {
  live: { label: "Live today", k: 40, p: 0.95, t: 0, tip: "What every Live answer does today: no temperature is sent, so the probe uses temperature 0, and 0 means llama.cpp's greedy sampler: always the top word, no die." },
  probe: { label: "llama.cpp's defaults", k: 40, p: 0.95, t: 0.8, tip: "top-k 40, top-p 0.95 and temperature 0.8: llama.cpp's own defaults (" + DT_SRC.llamaDefaults + "). The probe's chain uses the same top-k and top-p when a temperature is sent." },
  wild: { label: "Wild", k: 100, p: 1, t: 1.6, tip: "A hot die: top-p switched off (1), top-k 100, temperature 1.6. Long shots get real chances. Watch the answer wander." },
};

// ---- small helpers ----
const dtPct = p => p >= 0.995 ? "100%" : p >= 0.1 ? (p * 100).toFixed(0) + "%" : p >= 0.01 ? (p * 100).toFixed(1) + "%"
  : p >= 0.0001 ? (p * 100).toFixed(2) + "%" : p > 0 ? "<0.01%" : "0%";
const dtHow = "llama.cpp's own number on this PC, from icecore-probe's dice request";
function dtWord(c) {   // a token as text you can see: a leading space as a dot, a new line as ↵
  if (!c) return "";
  if (c.piece_hex) return `<span class="dt-w dt-part" data-nonum="word" data-tip="part of a character: its bytes are ${esc(c.piece_hex)}">(part of a character)</span>`;
  const t = esc(c.piece).replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/ /g, `<span class="dt-sp">·</span>`);
  return `<span class="dt-w" data-nonum="word">${t || "∅"}</span>`;
}
const dtPlain = c => !c ? "" : c.piece_hex ? "(part of a character)" : c.piece.replace(/\n/g, "↵");
function dtEntropy(ps) { let h = 0; for (const p of ps) if (p > 0) h -= p * Math.log2(p); return h; }

function dtPresets() {
  const out = Object.assign({}, DT_PRESETS);
  const m = M && M.meta, K = m && m["general.sampling.top_k"], P = m && m["general.sampling.top_p"], T = m && m["general.sampling.temp"];
  if (K != null || P != null || T != null) {
    out.file = { label: "The file's own", k: K != null ? K : 40, p: P != null ? +(+P).toFixed(2) : 0.95, t: T != null ? +(+T).toFixed(2) : 0.8,
      tip: "The settings the model's makers wrote into its file: " +
        [K != null ? "general.sampling.top_k " + K : "", P != null ? "general.sampling.top_p " + (+P).toFixed(2) : "", T != null ? "general.sampling.temp " + (+T).toFixed(2) : ""]
          .filter(Boolean).join(", ") + " (read from the file). Anything the file leaves out stays at llama.cpp's default." };
  }
  return out;
}

// ---- the room ----
function diceRoom(el) {
  DT.el = el;
  el.classList.add("dt-room");
  if (!API.online) {
    el.innerHTML = dtIntro() + needsHelper("the dice tray") + dtChainCard(null);
    return;
  }
  if (!lxOn()) {
    const st = LX.state, other = st && st.on && st.model && st.model.path !== lxOpenPath();
    const loading = LX.busy || (st && ["loading", "measuring"].includes(st.phase));
    el.innerHTML = dtIntro() + `<div class="card dt-need"><h2>${loading ? "Loading the model…" : "Load the model to roll its dice"}</h2>
      <p>${loading ? `<span class="pulse">llama.cpp is loading ${mname()} and measuring its speed on this PC.</span> This page fills in by itself when it's ready.`
        : other ? `Live is running another model. Switch it on for ${mname()} to see this model's own dice.`
        : `The dice tray asks the model for its real scores, so ${mname()} has to be loaded. Switching Live on loads it (the same switch as in the top bar).`}</p>
      ${loading ? "" : `<button class="primary" id="dt-on">Switch Live on for ${mname()}</button>`}
      ${LX.err ? `<p class="err">${esc(LX.err)}</p>` : ""}</div>` + dtChainCard(null);
    const b = $("#dt-on", el);
    if (b) b.onclick = () => lxSwitch(true);
    return;
  }
  el.innerHTML = dtIntro() + `
    <div class="dt-ask">
      <label for="dt-q" class="dt-lab">The words so far</label>
      <input type="text" id="dt-q" value="${esc(DT.q)}" aria-label="The question the model answers">
      <label class="dt-think" data-tip="Ticked, a thinking model (Qwen3, for example) starts with its thinking words, so the first word is a thinking word."><input type="checkbox" id="dt-think"${DT.think ? " checked" : ""}> let it think first</label>
      <button class="primary" id="dt-go">Score the next word</button>
      <span id="dt-status" class="dt-status"></span>
    </div>
    <div class="dt-grid">
      <div class="dt-left">
        <div class="card dt-dials">
          <div class="dt-presets" id="dt-presets"></div>
          <div class="dt-dial"><label for="dt-k"><b>top-k</b> keep the</label><input type="range" id="dt-k" min="1" max="200" step="1" value="${DT.k}" aria-label="top-k">
            <output id="dt-ko" data-nonum="label"></output><small>likeliest words. A bouncer with a list: only the first k get in.</small></div>
          <div class="dt-dial"><label for="dt-p"><b>top-p</b> keep words until</label><input type="range" id="dt-p" min="0.05" max="1" step="0.01" value="${DT.p}" aria-label="top-p">
            <output id="dt-po" data-nonum="label"></output><small>of the chance is covered. Filling a bucket: likeliest first, stop when it's full.</small></div>
          <div class="dt-dial"><label for="dt-t"><b>temperature</b></label><input type="range" id="dt-t" min="0" max="2" step="0.05" value="${DT.t}" aria-label="temperature">
            <output id="dt-to" data-nonum="label"></output><small>Below one the die gets more lopsided, above one fairer. Zero means no die: always the top word.</small></div>
        </div>
        <div class="card dt-tray-card"><div class="dt-h">The tray <span class="dim" id="dt-flow"></span></div>
          <div id="dt-tray" class="dt-tray"></div></div>
      </div>
      <div class="dt-right">
        <div class="card dt-die-card">
          <div class="dt-h">The die <span class="dim">each word gets a slice as wide as its final chance</span></div>
          <div id="dt-die" class="dt-die"></div>
          <div class="dt-rollrow">
            <button class="primary" id="dt-roll1">Roll once</button><button id="dt-roll100" data-nonum="label">Roll 100 times</button>
            <button id="dt-clear" data-tip="Put the die back at its first throw: the same seed throws the same numbers again">Start over</button>
            <label class="dt-seed" data-tip="The die's seed. llama.cpp's die is a seeded random-number generator (std::mt19937): the same seed throws exactly the same numbers in the same order. That is how an answer can be written again word for word.">seed <input type="number" id="dt-seed" min="0" max="4294967294" value="${DT.seed}" aria-label="seed"></label>
          </div>
          <div id="dt-landed" class="dt-landed"></div>
          <div id="dt-seq" class="dt-seq"></div>
        </div>
        <div class="card dt-tally-card"><div class="dt-h">The tally <span class="dim" id="dt-tally-h"></span></div><div id="dt-tally" class="dt-tally"></div></div>
        <div class="card dt-live-card" id="dt-live"></div>
      </div>
    </div>`;
  $("#dt-q", el).onkeydown = e => { if (e.key === "Enter") dtGo(); };
  $("#dt-go", el).onclick = dtGo;
  $("#dt-think", el).onchange = e => { DT.think = e.target.checked; dtGo(); };
  const dial = (id, key) => { $(id, el).oninput = e => { DT[key] = +e.target.value; DT.preset = null; dtDials(); dtSoon(); }; };
  dial("#dt-k", "k"); dial("#dt-p", "p"); dial("#dt-t", "t");
  $("#dt-seed", el).onchange = e => { DT.seed = clamp(Math.floor(+e.target.value || 0), 0, 4294967294); e.target.value = DT.seed; DT.last = -1; dtFetch(); };
  $("#dt-roll1", el).onclick = () => dtRoll(1);
  $("#dt-roll100", el).onclick = () => dtRoll(100);
  $("#dt-clear", el).onclick = () => { DT.rolls = 0; DT.last = -1; dtFetch(); };
  dtDials();
  if (DT.res && DT.res.model && DT.res.model.path === lxOpenPath()) dtDraw();
  dtFetch();
}
function dtIntro() {
  return `<h1>The dice tray</h1><p class="lead">The model never “knows” the next word. It gives every word it knows a score, and a
    sampler picks one: it throws out the long shots, reshapes what is left, then rolls a weighted die. These are
    ${API.online && lxOn() ? mname() + "'s" : "the model's"} real scores and llama.cpp's real sampler, one step at a time.</p>`;
}

function dtDials() {
  const el = DT.el;
  if (!el || !$("#dt-k", el)) return;
  $("#dt-k", el).value = DT.k; $("#dt-ko", el).textContent = DT.k;
  $("#dt-p", el).value = DT.p; $("#dt-po", el).textContent = DT.p >= 1 ? "1 (off)" : DT.p.toFixed(2);
  $("#dt-t", el).value = DT.t; $("#dt-to", el).textContent = DT.t === 0 ? "0 (no die)" : DT.t.toFixed(2);
  const pr = dtPresets();
  $("#dt-presets", el).innerHTML = Object.entries(pr).map(([key, x]) =>
    `<button data-p="${key}" class="${DT.preset === key ? "on" : ""}" data-nonum="label" data-tip="${esc(x.tip)}">${esc(x.label)}</button>`).join("");
  $$("#dt-presets button", el).forEach(b => b.onclick = () => {
    const x = pr[b.dataset.p];
    Object.assign(DT, { k: x.k, p: x.p, t: x.t, preset: b.dataset.p });
    dtDials(); dtFetch();
  });
}
function dtSoon() { clearTimeout(DT.timer); DT.timer = setTimeout(dtFetch, 90); }
function dtGo() {
  const q = $("#dt-q", DT.el).value.trim();
  if (!q) return;
  if (q !== DT.q) { DT.q = q; DT.rolls = 0; DT.last = -1; DT.wr = null; }
  dtFetch();
}
function dtRoll(n) {
  DT.rolls = Math.min(DT_MAX_ROLLS, DT.rolls + n);
  DT.last = DT.rolls - 1;
  dtFetch(true);
}

// one request at a time; a dial moved meanwhile asks again once this one is back
async function dtFetch(anim = false) {
  if (!lxOn()) return;
  if (DT.busy) { DT.again = true; return; }
  DT.busy = true; DT.err = "";
  dtStatus();
  try {
    const r = await API.post("/api/live/dice", { messages: [{ role: "user", content: DT.q }], think: DT.think,
      top_k: DT.k, top_p: DT.p, temp: DT.t, seed: DT.seed, rolls: DT.rolls, show: 200, beyond: 6 });
    DT.res = r;
  } catch (e) { DT.err = e.message; }
  DT.busy = false;
  if (DT.again) { DT.again = false; dtFetch(anim); return; }
  if (!DT.el || !DT.el.isConnected) return;
  dtStatus();
  if (DT.res) dtDraw(anim);
}
function dtStatus() {
  const s = DT.el && $("#dt-status", DT.el);
  if (!s) return;
  if (DT.err) { s.innerHTML = `<span class="err">${esc(DT.err)}</span>`; return; }
  if (DT.busy) { s.innerHTML = `<span class="pulse">asking the model…</span>`; return; }
  const r = DT.res;
  if (!r) { s.innerHTML = ""; return; }
  const d = r.done, read = d.read || {};
  s.innerHTML = `read ${wk(fmt(d.prompt_tokens), "the words the model read, counted: your question inside the model's chat template")} words` +
    (d.reused_tokens ? ` (${wk(fmt(d.reused_tokens), "words already in the engine's memory from the last request: not read again")} kept from last time)` : "") +
    ` · the chain took ${ms(r.dice.dice_ms.toFixed(1) + " ms", "icecore-probe's own timing: running the four samplers and every roll, on this PC")}`;
}

// ---- drawing ----
function dtView() {   // the probe's answer, with the sums this page adds (each one marked worked)
  const d = DT.res.dice, C = d.cands, s = d.settings;
  const kept = C.filter(c => c.kept_p);
  const sumP = kept.reduce((a, c) => a + c.p_vocab, 0);
  // top-p's running sum, from top-p's own chances (llama.cpp wrote them into the array); at p 1 top-p did nothing
  let run = 0;
  C.forEach(c => { c.pk = c.p_vocab / d.mass_top_k; run += d.top_p_ran ? c.p_topk : c.pk; c.cum = run; c.pre = c.kept_p ? c.p_vocab / sumP : 0; });
  return { d, C, s, kept, sumP };
}
function dtDraw(anim = false) {
  const el = DT.el;
  if (!el || !$("#dt-tray", el) || !DT.res) return;
  const v = dtView();
  dtTray(v);
  dtDie(v, anim);
  dtTally(v);
  dtLive(v);
  dtInfo(v);
}

function dtTray({ d, C, s }) {
  const el = DT.el, n = d.sizes;
  const col = (title, count, how, tip) => `<th data-tip="${esc(tip)}"><div class="dt-th" data-nonum="label">${title}</div><div class="dt-cnt">${wk(fmt(count), how)} left</div></th>`;
  $("#dt-flow", el).innerHTML = `${rd(fmt(n.vocab), "the model's vocabulary: every word (token) it knows, as llama.cpp loaded it from the file")} → ` +
    `${ms(fmt(n.top_k), "words top-k kept, " + dtHow)} → ${ms(fmt(n.top_p), "words top-p kept, " + dtHow)} → ${ms(fmt(Math.min(n.temp, C.filter(c => c.p_final > 0).length || n.temp)), "words with a slice of the die, " + dtHow)}`;
  const shown = C.slice(0, DT_ROWS);
  const greedyAt = d.greedy.at, landed = DT.last >= 0 && d.rolls[DT.last] != null ? d.rolls[DT.last] : -1;
  const mx0 = Math.max(...C.map(c => c.p_vocab), 1e-9), mx1 = Math.max(...C.map(c => c.pk), 1e-9);
  const mx3 = Math.max(...C.map(c => Math.max(c.p_final || 0, c.pre)), 1e-9);
  const bar = (w, color, ghost) => `<div class="dt-bar">${ghost != null ? `<i class="dt-ghost" style="width:${(ghost * 100).toFixed(1)}%"></i>` : ""}<i style="width:${(w * 100).toFixed(1)}%;background:${color}"></i></div>`;
  const cut = why => `<td class="dt-cut" data-tip="${esc(why)}"><div class="dt-bar"></div><span>cut</span></td>`;
  const rows = shown.map((c, i) => {
    const pLine = d.top_p_ran && i > 0 && C[i - 1].kept_p && !c.kept_p;
    const tdP = c.kept_p ? `<td>${bar(c.pk / mx1, "var(--s1)")}<span class="dt-v">${d.top_p_ran ? ms(dtPct(c.p_topk), "this word's chance among what top-k kept, as top-p worked it out (softmax over the top-k words); " + dtHow) : wk(dtPct(c.pk), `top-p is off (1): nothing changes. ${c.p_vocab.toPrecision(4)} ÷ ${d.mass_top_k.toPrecision(4)} (the chance top-k kept)`)}
        <small>${wk("Σ " + dtPct(c.cum), "top-p's running sum down the list, likeliest first: it stops at the first word that takes the sum to " + s.top_p + " or past it")}</small></span></td>`
      : cut(`top-p cut it: the words above it already cover ${dtPct(C[i - 1] ? C[i - 1].cum : 0)} of the chance, at least the ${s.top_p} asked for`);
    const tdT = c.p_final > 0 ? `<td>${bar(c.p_final / mx3, dtColor(i), s.temp > 0 ? c.pre / mx3 : null)}<span class="dt-v">${ms(dtPct(c.p_final), `this word's slice of the die: llama.cpp's dist sampler's own chance after temperature ${s.temp} (softmax of score ÷ temperature over the words left); ` + dtHow)}</span></td>`
      : c.kept_p ? cut(s.temp === 0 ? "temperature 0 keeps only the top word: llama.cpp sets every other score to minus infinity (" + DT_SRC.llamaTemp + ")" : "its chance rounds to nothing after temperature")
      : `<td class="dt-off"></td>`;
    return `<tr class="${i === landed ? "dt-landed-row" : ""}${pLine ? " dt-pline" : ""}" data-i="${i}">
      <td class="dt-rank" data-nonum="label">${i + 1}</td>
      <td class="dt-word">${dtWord(c)}${i === greedyAt ? `<span class="dt-badge" data-tip="llama.cpp's greedy sampler takes this word: what Live writes today">top</span>` : ""}</td>
      <td>${bar(c.p_vocab / mx0, "var(--s0)")}<span class="dt-v">${ms(dtPct(c.p_vocab), `the model's chance for this word: score ${c.logit.toFixed(3)}, softmax over all ${n.vocab} words (temperature 1); ` + dtHow)}</span></td>
      <td>${bar(c.pk / mx1, "var(--s0)")}<span class="dt-v">${wk(dtPct(c.pk), `${c.p_vocab.toPrecision(4)} ÷ ${d.mass_top_k.toPrecision(4)}: its chance, shared out again among the ${n.top_k} words top-k kept`)}</span></td>
      ${tdP}${tdT}</tr>`;
  }).join("");
  let more = "";
  if (C.length > shown.length) {
    const rest = C.slice(shown.length), kp = rest.filter(c => c.kept_p), fin = rest.reduce((a, c) => a + (c.p_final || 0), 0);
    more = `<tr class="dt-more"><td></td><td data-nonum="label">+ ${rest.length} more top-k kept</td>
      <td><span class="dt-v">${wk(dtPct(rest.reduce((a, c) => a + c.p_vocab, 0)), "their chances added up")}</span></td>
      <td><span class="dt-v">${wk(dtPct(rest.reduce((a, c) => a + c.pk, 0)), "their shares added up")}</span></td>
      <td><span class="dt-v">${kp.length ? wk(kp.length + " kept", "counted") : "all cut"}</span></td><td><span class="dt-v">${fin > 0 ? wk(dtPct(fin), "their slices added up") : ""}</span></td></tr>`;
  }
  const beyond = d.beyond.slice(0, Math.max(2, DT_ROWS - shown.length)).map((c, j) => `<tr class="dt-beyond"><td class="dt-rank" data-nonum="label">${C.length + j + 1}</td>
      <td class="dt-word">${dtWord(c)}</td><td>${bar(c.p_vocab / mx0, "var(--faint)")}<span class="dt-v">${ms(dtPct(c.p_vocab), "the model's chance for this word; " + dtHow)}</span></td>
      ${cut(`top-k cut it: it is word ${C.length + j + 1} by score, and top-k keeps only the first ${s.top_k}`)}<td class="dt-off"></td><td class="dt-off"></td></tr>`).join("");
  const tail = Math.max(0, 1 - d.mass_top_k - d.beyond.slice(0, Math.max(2, DT_ROWS - shown.length)).reduce((a, c) => a + c.p_vocab, 0));
  const nTail = n.vocab - C.length - Math.min(d.beyond.length, Math.max(2, DT_ROWS - shown.length));
  const tailRow = nTail > 0 ? `<tr class="dt-beyond"><td></td><td data-nonum="label">all ${fmt(nTail)} other words</td>
      <td>${bar(tail / mx0, "var(--faint)")}<span class="dt-v">${wk(dtPct(tail), `1 − the chance of every word listed above = ${tail.toPrecision(4)}`)}</span></td>
      ${cut("top-k cut them all")}<td class="dt-off"></td><td class="dt-off"></td></tr>` : "";
  $("#dt-tray", el).innerHTML = `<table class="dt-table"><thead><tr><th></th><th>word</th>
      ${col("1 · The model's chances", n.vocab, "the model's vocabulary, as llama.cpp loaded it", "Every word the model knows, with its chance: softmax of the model's scores at temperature 1. The long tail is huge: most words get almost nothing, but together they add up.")}
      ${col(`2 · After top-k <span data-nonum="label">${s.top_k}</span>`, n.top_k, "the words llama.cpp's top-k sampler kept", "top-k keeps the k words with the highest scores and drops every other word. Their chances are shared out again so they add up to 100%.")}
      ${col(`3 · After top-p <span data-nonum="label">${s.top_p >= 1 ? "off" : s.top_p}</span>`, n.top_p, "the words llama.cpp's top-p sampler kept", "top-p walks down the list adding chances, and stops at the first word that brings the running sum (Σ) to p or past it. Confident model: few words. Unsure model: many.")}
      ${col(`4 · After temperature <span data-nonum="label">${s.temp}</span>`, Math.max(1, C.filter(c => c.p_final > 0).length), "the words with a slice of the die", "Temperature divides every score before the die is made. Below 1 the gaps between scores grow: the top word gets more. Above 1 they shrink: the die gets fairer. The outline shows each word's share before temperature.")}
      </tr></thead><tbody>${rows}${more}${beyond}${tailRow}</tbody></table>`;
  $$("#dt-tray tbody tr[data-i]", el).forEach(tr => tr.onmouseenter = () => dtHilite(+tr.dataset.i));
  $("#dt-tray", el).onmouseleave = () => dtHilite(-1);
}
function dtHilite(i) {
  const el = DT.el;
  $$("#dt-die .dt-seg", el).forEach(s => s.classList.toggle("hl", +s.dataset.i === i));
  $$("#dt-tray tr[data-i]", el).forEach(r => r.classList.toggle("hl", +r.dataset.i === i));
}

function dtDie({ d, C, s }, anim) {
  const el = DT.el, segs = [];
  let x = 0;
  C.forEach((c, i) => { if (c.p_final > 0) { segs.push({ i, c, x0: x, x1: x + c.p_final }); x += c.p_final; } });
  const total = x || 1;
  const live0 = s.temp === 0;
  $("#dt-die", el).innerHTML = `<div class="dt-strip">${segs.map(g => `<div class="dt-seg" data-i="${g.i}" style="flex-grow:${g.c.p_final};background:${dtColor(g.i)}"
      data-tip="${esc(`<b>${esc(dtPlain(g.c))}</b><br>its slice: ${dtPct(g.c.p_final)} of the die (from ${(g.x0 / total).toFixed(4)} to ${(g.x1 / total).toFixed(4)})<br>${dtHow}`)}">${g.c.p_final > 0.07 ? `<span data-nonum="word">${esc(dtPlain(g.c).trim() || "·")}</span>` : ""}</div>`).join("")}
      <div class="dt-needle" id="dt-needle" hidden></div></div>
    <div class="dt-scale" data-nonum="label"><span>0</span><span>0.5</span><span>1</span></div>`;
  $$("#dt-die .dt-seg", el).forEach(sg => { sg.onmouseenter = () => dtHilite(+sg.dataset.i); sg.onmouseleave = () => dtHilite(-1); });
  const nd = $("#dt-needle", el), L = $("#dt-landed", el), last = DT.last;
  if (last < 0 || last >= d.rolls.length) {
    L.innerHTML = live0 ? `<span class="dim">Temperature zero: the die has one slice, so every roll lands on the top word.</span>`
      : `<span class="dim">Roll the die. The needle lands on a number between <span data-nonum="label">0 and 1</span>; the slice under it is the next word.</span>`;
  } else {
    const i = d.rolls[last], c = C[i], g = segs.find(q => q.i === i);
    const u = d.u ? d.u[last] : null;
    // where the needle goes: the die's own number when the probe could reproduce it, else the middle of the slice it hit
    const pos = u != null ? u : g ? (g.x0 + g.x1) / 2 / total : 0.5;
    nd.hidden = false;
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (anim && !reduce) nd.animate([{ left: "0%" }, { left: "100%", offset: 0.5 }, { left: (pos * 100) + "%" }],
      { duration: 900, easing: "cubic-bezier(.2,.7,.2,1)", fill: "forwards" });
    else nd.style.left = (pos * 100) + "%";
    L.innerHTML = `Roll <span data-nonum="label">${last + 1}</span> landed on <b style="color:${dtColor(i)}">${dtWord(c)}</b>` +
      (u != null ? ` <span class="dim">· the die's number ${wk(u.toFixed(4), `the number llama.cpp's die drew for this roll: the same std::mt19937, seed ${s.seed}, and the same uniform_real_distribution, reproduced in icecore-probe and checked: on every roll it lands on the word llama.cpp's die picked (${d.u_check})`)} falls in its slice</span>`
        : ` <span class="dim">· the needle marks the slice it hit (${esc(d.u_check)})</span>`) +
      (i !== d.greedy.at ? ` <span class="dt-not-top" data-tip="Live today would never write this word here: it always takes the top word.">not the top word</span>` : "");
  }
  // the sequence of throws: same seed, same throws, every time
  const seq = d.rolls.slice(-60);
  $("#dt-seq", el).innerHTML = seq.length ? seq.map((i, k) => {
    const n = d.rolls.length - seq.length + k + 1;
    return `<i style="background:${dtColor(i)}" class="${n - 1 === last ? "cur" : ""}" data-tip="roll ${n}: ${esc(dtPlain(C[i]))}${d.u ? " · the die's number " + d.u[n - 1].toFixed(4) : ""}"></i>`;
  }).join("") + (d.rolls.length > 60 ? `<span class="dim" data-nonum="label">the last 60 of ${fmt(d.rolls.length)}</span>` : "") : "";
}

function dtTally({ d, C }) {
  const el = DT.el, N = d.rolls.length;
  $("#dt-tally-h", el).innerHTML = N ? `${wk(fmt(N), "rolls so far, counted")} rolls, seed <span data-nonum="label">${d.settings.seed}</span>` : "roll to fill it";
  if (!N) { $("#dt-tally", el).innerHTML = `<p class="dim">Each roll lands somewhere. Roll a hundred times and the counts start to look like the slices: that's what “a chance” means.</p>`; return; }
  const cnt = new Map();
  d.rolls.forEach(i => cnt.set(i, (cnt.get(i) || 0) + 1));
  const ids = C.map((c, i) => i).filter(i => C[i].p_final > 0 || cnt.has(i)).slice(0, 12);
  const mx = Math.max(1, ...ids.map(i => Math.max(cnt.get(i) || 0, (C[i].p_final || 0) * N)));
  $("#dt-tally", el).innerHTML = `<div class="dt-cols">${ids.map(i => {
    const n = cnt.get(i) || 0, e = (C[i].p_final || 0) * N;
    return `<div class="dt-col" data-tip="${esc(`<b>${esc(dtPlain(C[i]))}</b><br>landed ${n} times in ${N} rolls<br>its slice says about ${e.toFixed(1)} (${dtPct(C[i].p_final || 0)} × ${N})`)}">
      <div class="dt-colbar"><i style="height:${(n / mx * 100).toFixed(1)}%;background:${dtColor(i)}"></i><b style="bottom:${(e / mx * 100).toFixed(1)}%"></b></div>
      <span class="dt-cn">${ms(fmt(n), "counted from this run's rolls of llama.cpp's die")}</span><span class="dt-cw">${dtWord(C[i])}</span></div>`;
  }).join("")}</div><p class="dt-key"><span class="dt-k1"></span> landed · <span class="dt-k2"></span> what its slice says (worked: chance × rolls). Same seed, same dials: the same throws every time.</p>`;
}

function dtLive({ d, C, s }) {
  const el = DT.el, g = C[d.greedy.at] || d.greedy;
  const N = d.rolls.length, hits = d.rolls.filter(i => i === d.greedy.at).length;
  const nSlices = C.filter(c => c.p_final > 0).length;
  const h = dtEntropy(C.map(c => c.p_final || 0));
  const w = DT.wr;
  $("#dt-live", el).innerHTML = `<div class="dt-h">Live today vs your dials</div>
    <div class="dt-vs">
      <div><small>Live today</small><b>${dtWord(g)}</b><span>every time: llama.cpp's greedy sampler, no die</span></div>
      <div><small>your dials</small><b>${nSlices === 1 ? dtWord(C.find(c => c.p_final > 0)) : wk(fmt(nSlices), "words with a slice of the die, counted") + " words"}</b>
        <span>${nSlices === 1 ? "every time: one slice" : `could come next · ${wk(h.toFixed(2) + " bits", "entropy of the die: −Σ p·log₂p over its slices. 0 bits: no surprise. Each extra bit doubles the choices")} of surprise` +
          (N ? ` · the top word in ${wk(fmt(hits), "rolls that landed on the top word, counted")} of ${wk(fmt(N), "rolls, counted")} rolls` : "")}</span></div>
    </div>
    ${s.temp === 0 || DT.preset === "live" ? `<div class="dt-warn"><b>This is every Live answer today.</b> The Live dock sends no temperature
      (<code>${DT_SRC.liveAsk}</code>), the helper only passes one on when it is sent (<code>${DT_SRC.helperTemp}</code>), the probe's
      default is zero (<code>${DT_SRC.probeTemp}</code>), and zero swaps the whole chain for the greedy sampler (<code>${DT_SRC.probeGreedy}</code>).</div>` : ""}
    <div class="dt-wr"><button id="dt-write" ${w && w.running ? "disabled" : ""} data-tip="Write the whole answer twice: once as Live does today (greedy), once with your dials and seed. The second one really uses these dials: the probe's chain with your top-k, top-p, temperature and seed.">${w && w.running ? "writing…" : "Write the answer both ways"}</button>
      <span class="dim">Words where the die skipped the top word are lit.</span></div>
    ${w ? `<div class="dt-two"><div><small>Live today (greedy)</small><p id="dt-w-g" data-nonum="word">${dtWritten(w.greedy)}</p></div>
      <div><small>your dials · seed <span data-nonum="label">${w.seed}</span></small><p id="dt-w-d" data-nonum="word">${dtWritten(w.dials)}</p></div></div>` : ""}`;
  $("#dt-write", el).onclick = dtWriteBoth;
}

// ---- write the whole answer both ways (two real answers through Live's own ask) ----
function dtWritten(a) {
  if (!a) return `<span class="dim">waiting…</span>`;
  if (a.error) return `<span class="err">${esc(a.error)}</span>`;
  return a.words.map(x => x.rank > 0 ? `<span class="dt-skip" data-tip="${esc(`the die picked the ${x.rank >= 5 ? "6th or later" : ["", "2nd", "3rd", "4th", "5th"][x.rank]} likeliest word here, not the top one`)}">${esc(x.t)}</span>` : esc(x.t)).join("") +
    (a.done ? "" : `<span class="pulse">▍</span>`);
}
function dtAsk(body, slot) {
  return new Promise(resolve => {
    API.post("/api/live/ask", body).then(r => {
      const a = DT.wr[slot] = { words: [], done: false, error: null, prev: null };
      const es = new EventSource("/api/live/stream?answer=" + encodeURIComponent(r.answer));
      DT.wr.es = es;
      const paint = () => { const p = DT.el && $(slot === "greedy" ? "#dt-w-g" : "#dt-w-d", DT.el); if (p) p.innerHTML = dtWritten(a); };
      es.onmessage = m => {
        const ev = JSON.parse(m.data);
        if (ev.event === "step" && (ev.phase === "read-end" || ev.phase === "write")) {
          if (ev.phase === "write" && a.prev) {
            const rank = a.prev.next.findIndex(t => t.id === ev.token.id);
            a.words.push({ t: ev.token.piece, rank: rank < 0 ? 5 : rank });
          }
          a.prev = ev;
        } else if (ev.event === "done") { a.done = true; }
        else if (ev.event === "error") { a.error = ev.error; a.done = true; }
        paint();
      };
      es.addEventListener("end", () => { es.close(); a.done = true; paint(); resolve(); });
      es.addEventListener("failed", m => { es.close(); a.error = JSON.parse(m.data).error; a.done = true; paint(); resolve(); });
    }).catch(e => { DT.wr[slot] = { words: [], done: true, error: e.message }; resolve(); });
  });
}
async function dtWriteBoth() {
  if (!lxOn() || (DT.wr && DT.wr.running)) return;
  const msgs = [{ role: "user", content: DT.q }];
  DT.wr = { running: true, seed: DT.seed, greedy: null, dials: null };
  dtLive(dtView());
  await dtAsk({ messages: msgs, think: DT.think, max: 96 }, "greedy");
  if (DT.wr) await dtAsk({ messages: msgs, think: DT.think, max: 96, temp: DT.t || 0, top_k: DT.k, top_p: DT.p, seed: DT.seed }, "dials");
  if (DT.wr) DT.wr.running = false;
  if (DT.el && DT.el.isConnected && DT.res) dtLive(dtView());
}

// ---- the right-hand panel: the chain as a white box ----
function dtChainCard(v) {
  const sz = v && v.d.sizes, ch = v ? v.d.chain : ["top-k", "top-p", "temp", "dist"];
  const step = (n, name, what, analogy, count, src) => `<div class="dt-step"><div class="dt-sn" data-nonum="label">${n}</div><div>
    <div class="dt-sname"><code>${esc(name.replace(/^\?/, ""))}</code>${name.startsWith("?") ? ` <span class="dim" data-tip="When a setting would change nothing, llama.cpp puts an empty sampler in its place and names it with a question mark: top-p at 1 keeps every word, temperature 1 leaves every score as it is (llama.cpp b13019 src/llama-sampler.cpp:1726-1731, 2110-2115)">(changes nothing)</span>` : ""}${count != null ? ` <span class="dim">→</span> ${count}` : ""}</div>
    <div class="dt-swhat">${what}</div><div class="dt-sana">${analogy}</div><div class="dt-src"><code>${src}</code></div></div></div>`;
  return `<div class="card dt-chain"><div class="dt-h">How llama.cpp makes the die</div>
    ${step(0, "logits", "the model's last layer gives every word a score", "Every runner gets a time.", sz ? rd(fmt(sz.vocab), "the vocabulary, as llama.cpp loaded it from the file") + " words" : null, "probe/icecore-probe.cpp: llama_get_logits_ith")}
    ${step(1, ch[0], "keep the k best scores, drop the rest", "The bouncer with a list: only the first k get in.", sz ? ms(fmt(sz.top_k), "words left, " + dtHow) : null, DT_SRC.llamaTopK)}
    ${step(2, ch[1], "softmax, then keep words until their chances add up to p", "Filling a bucket, likeliest first. Confident model: a few big scoops.", sz ? ms(fmt(sz.top_p), "words left, " + dtHow) : null, DT_SRC.llamaTopP)}
    ${step(3, ch[2], "divide every score by the temperature (at zero: keep only the top)", "Cold makes the die lopsided, hot makes it fair.", sz ? ms(fmt(sz.temp), "words left, " + dtHow) : null, DT_SRC.llamaTemp)}
    ${step(4, ch[3], "softmax again, then one seeded number picks a slice", "The roll: a needle drops on a strip of slices.", null, DT_SRC.llamaDist)}
    </div>`;
}
function dtInfo(v) {
  if (CURRENT_ROUTE && CURRENT_ROUTE.view !== "dice") return;    // in the building, the room has no side panel
  const chain = $("#dt-chain-slot");
  if (chain && v) { chain.innerHTML = dtChainCard(v); return; }
  $("#info").innerHTML = `<div><span class="chip" style="color:var(--s2);border-color:var(--s2)" data-nonum="label">floor 7</span></div>
    <h2>Next word: the dice roll</h2>
    <h3>The chain</h3><div id="dt-chain-slot">${dtChainCard(v || null)}</div>
    <h3>In plain English</h3>
    <p>The model's last layer gives every word in its vocabulary a score. Turned into chances, they add up to one whole, but
      they are spread over tens of thousands of words. A sampler turns that into one word.</p>
    <p><b>top-k</b> and <b>top-p</b> throw out the long shots, so one unlucky roll can't pick nonsense.
      <b>Temperature</b> sets how bold the pick is. The <b>die</b> then picks one word, with each word's chance as its slice.</p>
    <p>The die is a seeded random-number generator. The same seed throws the same numbers, so the same dials and seed
      write the same answer, word for word.</p>
    <div class="why"><b>Why this matters.</b> The same model can sound sharp or rambling with nothing changed but these dials.
      And at temperature zero there is no die at all: the model always writes its single most likely word.</div>
    <h3>Found in the code</h3>
    <p>Live today is greedy. The Live dock asks with no temperature (<code>${DT_SRC.liveAsk}</code>); the helper passes one on only
      when it is sent (<code>${DT_SRC.helperTemp}</code>); the probe's default is zero (<code>${DT_SRC.probeTemp}</code>); zero means the greedy
      sampler (<code>${DT_SRC.probeGreedy}</code>).</p>
    <p>With a temperature, the probe's chain is top-k, top-p, temperature, dist (<code>${DT_SRC.probeChain}</code>). The dice tray runs
      those same four llama.cpp samplers one at a time with <code>llama_sampler_apply</code> and sends what each one left
      (<code>${DT_SRC.probeDice}</code>). Its first roll is the word an answer with these dials and seed writes first.</p>
    <p class="dim">Each number says what it is: hover it. Green ones are llama.cpp's own, on this PC. Gold ones this page added up
      from them, with the sum in the tooltip.</p>`;
}

VIEWS.dice = () => {
  const pane = newPane();
  pane.dataset.cols = "none";
  dtInfo();
  diceRoom(pane);
};
function dtStop(view) {
  if (view === "dice") return;
  clearTimeout(DT.timer);
  if (DT.wr && DT.wr.es) DT.wr.es.close();
  if (DT.wr && DT.wr.running) DT.wr = null;
  DT.el = null;
}
STOPPERS.push(dtStop);
// the cutaway building (floors.js), when it is there: floor 7 opens this room
if (typeof registerFloor === "function") {
  registerFloor(7, { room: el => diceRoom(el), stop: () => dtStop(null), links: [["The dice tray", "#/dice"]], state: "shown" });
}
