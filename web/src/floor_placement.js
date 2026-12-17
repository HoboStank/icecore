"use strict";
// Floor 2, the desk and the cellar: where each table of the model sits once llama.cpp has loaded it. The card's memory
// is the desk (fast, small); normal memory (RAM) is the cellar (big, slower to fetch from). A word that needs a table
// in the cellar waits for it, or the CPU does that part of the work.
// Every place here is llama.cpp's own: Live's ready event carries icecore-probe's weights_on, read from the tables the
// graph really used (probe/icecore-probe.cpp, weights_json), and with this probe `tables` names every table under its
// place. Sizes are the file's tensor table (read); sums say so (worked).
// The shelf (the room's second view, #/floor/2/shelf): icecore-engine's expert cache, watched while it writes. Every slot, age and counter is the
// engine's own, from its llama-server's GET /moe-cache (helper/icecore/shelf.py); nothing on the shelf is guessed.
// Self-contained: registerFloor(2, ...) lets the cutaway building open it as a room at #/floor/2.

const PL = { el: null, view: "map", layer: null, timer: null, seen: null };
const PL_SRC = {
  weightsOn: "probe/icecore-probe.cpp:935-991 (weights_json: the tables the graph used in the discovery pass, by place)",
  readme: "probe/README.md:107-119 (weights_on: places, tables, plan)",
  fit: "helper/icecore/live.py:97-109 (Live starts with llama.cpp's fit calculator's settings)",
  engine: "helper/icecore/live.py:518 (the Live state carries the ready event's devices and weights_on)",
};

// what Live loaded, if it is this model
function plEngine() {
  const st = typeof LX !== "undefined" && LX.state;
  if (!st || !st.engine || !lxOn()) return null;
  const on = st.engine.weights_on;
  return on && on.tables ? { on, devices: st.engine.devices || [], settings: st.engine.settings || {} } : null;
}
// table name -> place (a table can be under two places; the card wins, since that is where the work runs)
function plWhere(on) {
  const sys = new Set((on.places || []).filter(p => p.system_memory).map(p => p.name)), at = {};
  for (const [place, names] of Object.entries(on.tables || {}))
    for (const n of names) if (!at[n] || sys.has(at[n])) at[n] = place;
  return { at, sys };
}
const plDesk = (p, sys) => p && !sys.has(p);

function placementRoom(el, r) {
  PL.el = el; PL.view = r && r.parts && r.parts[2] === "shelf" ? "shelf" : "map";
  el.classList.add("pl-room");
  el.classList.toggle("sh-view", PL.view === "shelf");
  if (!M) { el.innerHTML = `<p class="dim">Open a model first.</p>`; return; }
  const title = `<div class="pl-title"><h1>The desk and the cellar</h1><div class="kv-seg">
      <button data-v="" class="${PL.view === "map" ? "on" : ""}">Where the tables sit</button><button data-v="/shelf" class="${PL.view === "shelf" ? "on" : ""}">The shelf, live</button></div></div>`;
  clearInterval(PL.timer); clearInterval(SH.timer);
  if (PL.view === "shelf") {
    el.innerHTML = title + `<div id="pl-shelf"></div>`;
    plTabs(el); SH.ck = null; shStart();
    return;
  }
  const eng = plEngine();
  el.innerHTML = title + `
    <p class="lead">The card's memory is a small, fast <b>desk</b>; normal memory is a big, slow <b>cellar</b>. When a model is
      loaded, llama.cpp puts each table on the desk if it fits and leaves the rest in the cellar. Every word reads the
      tables it needs: from the desk in a blink, from the cellar much more slowly.</p>
    <div id="pl-top"></div>
    <div class="pl-grid">
      <div class="card"><div class="pl-h">Every table, layer by layer <span class="dim" id="pl-note"></span></div><div id="pl-map" class="pl-map"></div>
        <div class="pl-key" data-nonum="label"><i class="pl-desk"></i>on the desk (the card) <i class="pl-cellar"></i>in the cellar (normal memory)
          <i class="pl-exp"></i>expert tables (outlined) <i class="pl-unk"></i>place not known yet</div></div>
      <div><div class="card" id="pl-side"></div><div class="card" id="pl-word"></div></div>
    </div>`;
  plTabs(el); plTop(eng); plMap(eng); plSide(eng); plWord(eng);
  PL.timer = setInterval(() => {   // Live switching on fills the room in
    if (!PL.el || !document.body.contains(PL.el)) return clearInterval(PL.timer);
    const e = plEngine(), k = e ? JSON.stringify(e.on.places) : null;
    if (k !== PL.seen) { PL.seen = k; plTop(e); plMap(e); plSide(e); plWord(e); }
  }, 800);
}
const plTabs = el => $$(".pl-title button", el).forEach(b => b.onclick = () => go("#/floor/2" + b.dataset.v));

// the desks and the cellar: how full each one is, measured on this PC
function plTop(eng) {
  const box = $("#pl-top", PL.el);
  if (!API.online) { box.innerHTML = needsHelper("where each table sits"); return; }
  if (!eng) {
    const st = LX.state, loading = LX.busy || (st && ["loading", "measuring"].includes(st.phase));
    box.innerHTML = `<div class="card pl-need"><b>${loading ? "Loading the model…" : "Load the model to see where its tables went."}</b>
      ${loading ? `<span class="pulse">llama.cpp is placing ${mname()}'s tables.</span>` : `Switching Live on loads ${mname()} with llama.cpp's fit calculator's settings, and llama.cpp reports where every table went.`}
      ${loading ? "" : `<button class="primary" id="pl-on">Switch Live on for ${mname()}</button>`}
      <span class="dim">Until then, the tables below are drawn grey.</span></div>`;
    const b = $("#pl-on", box); if (b) b.onclick = () => lxSwitch(true);
    return;
  }
  const how = "llama.cpp's own report on this PC: weights_on.places in Live's ready event (" + PL_SRC.weightsOn + ")";
  box.innerHTML = `<div class="pl-rooms">${(eng.on.places || []).map(p => {
    const dev = eng.devices.find(d => d.name === p.name || p.name.startsWith(d.name)), cap = dev && dev.memory_total_bytes;
    const pct = cap ? clamp(p.bytes / cap * 100, 0.5, 100) : null;
    return `<div class="pl-place ${p.system_memory ? "cellar" : "desk"}">
      <div class="pl-pname">${p.system_memory ? "the cellar" : "a desk"} <code>${esc(p.name)}</code>${dev && dev.description ? ` <span class="dim">${nm(esc(dev.description))}</span>` : ""}</div>
      <div class="pl-big">${ms(fGB(p.bytes), `bytes of tables here: ${fmt(p.bytes)}, ${how}`)}</div>
      <div class="dim">${ms(fmt(p.tensors), "tables placed here, " + how)} tables, ${ms(fmt(p.layer_tensors), "of them belonging to a layer, " + how)} from layers</div>
      ${pct != null ? `<div class="pl-cap"><i style="width:${pct}%"></i></div><div class="dim pl-small">of ${ms(fGB(cap), "the device's memory, as llama.cpp reports it (memory_total_bytes)")}</div>` : ""}</div>`;
  }).join("")}</div>
    ${eng.on.plan && eng.on.plan.not_as_planned && eng.on.plan.not_as_planned.length ? `<p class="err">${ms(fmt(eng.on.plan.not_as_planned.length), "tables the plan named that llama.cpp put elsewhere")} tables did not go where the plan said.</p>` : ""}`;
}

// the map: one row per layer (top layer at the top, as in the building), each table a tile as wide as its bytes
function plMap(eng) {
  const box = $("#pl-map", PL.el), where = eng ? plWhere(eng.on) : null;
  const rows = [{ key: "out", label: "after the layers", tables: M.tensors.filter(t => !/^blk\./.test(t.name) && !/^(token_embd|per_layer_token_embd)\./.test(t.name)) }];
  for (let il = M.layers.length - 1; il >= 0; il--) rows.push({ key: il, label: "layer " + il, tables: M.tensors.filter(t => t.name.startsWith(`blk.${il}.`)) });
  rows.push({ key: "in", label: "word tables", tables: M.tensors.filter(t => /^(token_embd|per_layer_token_embd)\./.test(t.name)) });
  // bars are scaled to the biggest layer; the word tables (often far bigger) are capped at the full width and say so
  const maxRow = Math.max(...rows.filter(r => typeof r.key === "number").map(r => r.tables.reduce((a, t) => a + t.bytes, 0)), 1);
  box.innerHTML = rows.filter(r => r.tables.length).map(r => {
    const tot = r.tables.reduce((a, t) => a + t.bytes, 0);
    const tiles = r.tables.slice().sort((a, b) => b.bytes - a.bytes).map(t => {
      const p = where ? where.at[t.name] : null;
      const cls = !where ? "pl-unk" : !p ? "pl-unk" : plDesk(p, where.sys) ? "pl-desk" : "pl-cellar";
      return `<i class="${cls}${/_exps/.test(t.name) ? " exp" : ""}" style="flex-grow:${t.bytes}" data-tip="${esc(`<b>${esc(t.name)}</b><br>`)}${esc(fmtBytes(t.bytes) + " (" + t.type + ", read from the file's tensor table)")}${esc("<br>" + (p ? "on " + p + " (llama.cpp's report)" : where ? "not in llama.cpp's list (not used by the graph)" : "place not known until Live loads the model"))}"></i>`;
    }).join("");
    return `<div class="pl-row${PL.layer === r.key ? " on" : ""}" data-k="${r.key}"><span class="pl-lab" data-nonum="label">${r.label}</span>
      <div class="pl-bar${tot > maxRow ? " over" : ""}" style="width:${Math.min(100, tot / maxRow * 100).toFixed(2)}%">${tiles}</div></div>`;
  }).join("");
  $$(".pl-row", box).forEach(r => r.onclick = () => { PL.layer = r.dataset.k === PL.layer ? null : r.dataset.k; plMap(eng); plSide(eng); });
  $("#pl-note", PL.el).innerHTML = `each tile as wide as its bytes, ${rd(fmt(M.tensors.length), "entries in the file's tensor table")} tables · click a row`;
}

// one row's tables, or the totals
function plSide(eng) {
  const box = $("#pl-side", PL.el), where = eng ? plWhere(eng.on) : null;
  const pick = PL.layer == null ? null : PL.layer === "in" ? t => /^(token_embd|per_layer_token_embd)\./.test(t.name)
    : PL.layer === "out" ? t => !/^blk\./.test(t.name) && !/^(token_embd|per_layer_token_embd)\./.test(t.name) : t => t.name.startsWith(`blk.${PL.layer}.`);
  if (pick) {
    const ts = M.tensors.filter(pick).sort((a, b) => b.bytes - a.bytes);
    box.innerHTML = `<div class="pl-h">${PL.layer === "in" ? "The word tables" : PL.layer === "out" ? "After the layers" : `Layer ${nm(String(PL.layer))}`}</div>
      <table class="pl-table">${ts.map(t => { const p = where && where.at[t.name]; return `<tr><td><code>${esc(tensorShort(t.name))}</code></td>
        <td>${rd(fmtBytes(t.bytes), "the table's size in the file's tensor table")}</td>
        <td>${p ? `<span class="${plDesk(p, where.sys) ? "pl-tdesk" : "pl-tcellar"}">${esc(p)}</span>` : `<span class="dim">${where ? "not used" : "?"}</span>`}</td></tr>`; }).join("")}</table>`;
    return;
  }
  if (!where) {
    box.innerHTML = `<div class="pl-h">What has to be placed</div><p>${rd(fGB(M.fileBytes), `the file's size on disk: ${fmt(M.fileBytes)} bytes`)} of tables,
      ${rd(fmt(M.tensors.length), "entries in the file's tensor table")} of them. Load the model and each one is coloured by where llama.cpp put it.</p>
      <p class="dim pl-small">Live starts with llama.cpp's fit calculator's settings (<code>${esc(PL_SRC.fit)}</code>): as many layers on the card as fit, with room left for the notepad.</p>`;
    return;
  }
  let desk = 0, cellar = 0, expC = 0, expAll = 0;
  for (const t of M.tensors) {
    const p = where.at[t.name]; if (!p) continue;
    if (plDesk(p, where.sys)) desk += t.bytes; else cellar += t.bytes;
    if (/_exps/.test(t.name)) { expAll += t.bytes; if (!plDesk(p, where.sys)) expC += t.bytes; }
  }
  box.innerHTML = `<div class="pl-h">Desk and cellar, added up</div>
    <div class="pl-split"><i class="pl-desk" style="flex-grow:${desk}"></i><i class="pl-cellar" style="flex-grow:${cellar}"></i></div>
    <table class="pl-table"><tr><td>On the desk</td><td>${wk(fGB(desk), "the file's sizes of every table llama.cpp reported on a card, added up")}</td></tr>
      <tr><td>In the cellar</td><td>${wk(fGB(cellar), "the file's sizes of every table llama.cpp reported in normal memory, added up")}</td></tr>
      ${expAll ? `<tr><td>Expert tables in the cellar</td><td>${wk(fGB(expC), "the expert tables (_exps) llama.cpp reported in normal memory, added up")} of ${wk(fGB(expAll), "every expert table, added up")}</td></tr>` : ""}</table>
    <p class="dim pl-small">A table llama.cpp lists in both places (the word table that is also the output table) is counted on the desk, where its work runs.
      Sources: <code>${esc(PL_SRC.readme)}</code>; <code>${esc(PL_SRC.engine)}</code>.</p>`;
}

// one word: what it reads from the desk, and what it has to fetch from the cellar
function plWord(eng) {
  const box = $("#pl-word", PL.el), where = eng ? plWhere(eng.on) : null;
  const used = M.moe && M.moe.nUsed ? M.moe.nUsed / M.moe.nExpert : 1;
  let d = 0, c = 0;
  for (const t of M.tensors) {
    let b = t.bytes;
    if (/_exps/.test(t.name)) b *= used;
    else if (/^(token_embd|per_layer_token_embd)\./.test(t.name)) b /= t.shape[t.shape.length - 1];
    const p = where && where.at[t.name];
    if (!where || plDesk(p, where.sys)) d += b; else c += b;
  }
  const share = M.moe && M.moe.nUsed ? ` (the experts' tables × ${M.moe.nUsed} used ÷ ${M.moe.nExpert}, from the header)` : "";
  box.innerHTML = `<div class="pl-h">One word's trip <span class="dim">“${typeof bdP === "function" ? bdP() : ""}”, one word at a time</span></div>
    ${where ? `<div class="pl-trip"><div class="pl-tdesk"><b>${wk(fGB(d), "bytes a word reads from tables on a card" + share + ", worked from the file's sizes and llama.cpp's places")}</b><span>read at the desk</span></div>
      <div class="pl-tcellar"><b>${wk(fGB(c), "bytes a word reads from tables in normal memory" + share + ", worked the same way")}</b><span>fetched from the cellar</span></div></div>
      <p class="pl-small">${c > 0 ? `Every word waits on the cellar for this part. The memory road's speed (<span data-nonum="label">floor 0</span>) sets how long the trip takes.` : `Everything a word needs is on the desk: no trips to the cellar.`}</p>`
    : `<p>Each word reads ${wk(fGB(d), "bytes a word reads" + share + ", worked from the file's sizes")} of tables. Load the model to see how much of that is on the desk.</p>`}`;
}

// ---- the shelf: icecore-engine's expert cache, watched while it writes ----
// The desk (the card) keeps a shelf with a few slots per layer; the cellar (RAM) holds every expert. Each word, the
// router asks each layer for a few experts: one on the shelf is a hit, one that isn't is a miss, fetched up the stairs
// (the card's link), and some other expert has to leave the shelf to make room.
const SH = { timer: null, st: null, prev: {}, born: {}, pick: null, busy: false, asking: false, err: null, form: null };
const SH_SRC = {
  json: "icecore-engine src/llama-moe-cache.cpp:1060-1225 (state_json: the counters and every slot, as the engine keeps them)",
  route: "icecore-engine tools/server/server-context.cpp:3208-3229 (GET /moe-cache, read in the pause between two words)",
  lru: "icecore-engine ggml/src/ggml-cuda/internal-ops.cu:40-41 (the card's own lookup: a miss takes the slot of its layer used longest ago, the lowest slot on ties)",
  pool: "icecore-engine ggml/src/ggml-cuda/internal-ops.cu:129-130 (pooled: an empty slot first, else the highest age ÷ 2^class, with the clock already moved on by one)",
  classlru: "icecore-engine src/llama-moe-cache.cpp:24-33 (ClassLRU: uses that fade with a half-life of 128 tokens, in 8 classes; the highest age ÷ 2^class leaves)",
  cmd: "helper/icecore/shelf.py:42-47 (engine_args: the command of icecore-engine's start.cmd)",
};
const SH_RULE = {
  lru: { name: "least recently used", src: "lru",
    how: "Each layer has its own row of slots. A miss takes the slot in its row that was used longest ago." },
  pooled_classlru: { name: "ClassLRU, pooled", src: "pool",
    how: "All layers share the slots. Each expert's uses are counted and fade by half every 128 ticks; the count's class is floor(log2(count)). A miss takes an empty slot, else the one with the highest age ÷ 2^class: old and rarely used goes first." },
  classlru: { name: "ClassLRU", src: "classlru",
    how: "All layers share the slots. Each expert's uses are counted and fade by half every 128 tokens; the count's class is floor(log2(count)), 0 to 7. A miss takes an empty slot, else the one with the highest age ÷ 2^class: old and rarely used goes first." },
};

function shStart() {
  clearInterval(SH.timer);
  SH.prev = {}; SH.born = {};
  shPoll();
  SH.timer = setInterval(() => {
    if (!PL.el || !document.body.contains(PL.el)) return clearInterval(SH.timer);
    if (SH.busy || !API.online) return;
    const live = SH.st && SH.st.on;
    if (live || ++SH.idle % 4 === 0) shPoll();   // twice a second while it is open, else every two seconds
  }, 500);
  SH.idle = 0;
}
async function shPoll() {
  if (!API.online) { shDraw(); return; }
  if (SH.asking) return;      // the engine answers between two words: never queue a second question behind a slow one
  SH.asking = true;
  try { SH.st = await API.get("/api/shelf/state"); } catch (e) { SH.st = null; SH.err = e.message; }
  SH.asking = false;
  shDraw();
}

// the slots of one group, in rows: each layer's own row (lru), or rows of the shared shelf (ClassLRU)
function shRows(g) {
  const per = Math.max(1, g.slots_per_layer || g.slots.length);
  const rows = [];
  if (g.rule === "lru") {
    g.layers.forEach((il, k) => rows.push({ label: "layer " + il, il, from: k * per, slots: g.slots.slice(k * per, (k + 1) * per) }));
  } else {
    for (let i = 0; i < g.slots.length; i += per) {
      const slots = g.slots.slice(i, i + per);
      rows.push({ label: `slots ${i}–${i + slots.length - 1}`, from: i, slots });
    }
  }
  return rows;
}
// the slot each rule empties next: per layer row (lru), or one for the whole shared shelf (ClassLRU)
// the card's pooled lookup moves its clock on before it picks, so every age counts one more by then; that can change the order
const shAge = (g, s) => s[2] + (g.rule === "pooled_classlru" ? 1 : 0);
const shScore = (g, s) => g.rule === "lru" ? s[2] : shAge(g, s) / Math.pow(2, Math.max(0, s[3]));
function shNext(g) {
  const out = new Set();
  const pickIn = (from, slots) => {
    let best = -1, bestV = -1;
    for (let i = 0; i < slots.length; i++) {
      const s = slots[i];
      if (!s) return;                              // an empty slot is taken first: nothing has to leave
      const v = shScore(g, s);
      // on ties the card's lookup takes the lowest slot; the processor's takes the lowest class, then the earlier layer
      const tie = v === bestV && g.rule === "classlru" && (s[3] - slots[best][3] || s[0] - slots[best][0]) < 0;
      if (v > bestV || tie) { best = i; bestV = v; }
    }
    if (best >= 0) out.add(from + best);
  };
  if (g.rule === "lru") shRows(g).forEach(r => pickIn(r.from, r.slots));
  else pickIn(0, g.slots);
  return out;
}

// the engine's counters, added up over the layers. Long prompts are counted apart (prompt_hits, prompt_misses), and what
// they miss is carried up from RAM too.
function shCounts(c) {
  const groups = c.groups || [], layers = c.layers || [], sum = (k, ls = layers) => ls.reduce((a, l) => a + l[k], 0);
  const gpuB = groups.filter(g => g.lookup === "GPU").reduce((a, g) => {
    const own = layers.filter(l => l.group === g.id);
    return a + g.expert_bytes * (sum("misses", own) + sum("prompt_misses", own));
  }, 0);
  return { hits: sum("hits"), misses: sum("misses"), pHits: sum("prompt_hits"), pMiss: sum("prompt_misses"), onCpu: sum("cpu"),
    gpuB, cpuB: (c.totals.small.bytes || 0) + (c.totals.large.bytes || 0) };
}
// the slots whose expert was used since the last look. An expert nobody used got exactly as much older as its layer's
// clock moved, so one that aged less was used in between. One that every word uses stays at age 0: this still sees it.
function shUsed(prev, groups) {
  const same = [], moved = {}, out = new Set();
  groups.forEach(g => g.slots.forEach((s, i) => {
    const k = g.id + ":" + i, was = prev[k];
    if (!s || !was || was.id !== s[0] + ":" + s[1]) return;
    const clock = g.id + ":" + s[0], d = s[2] - was.age;
    same.push([k, clock, d]); moved[clock] = Math.max(moved[clock] || 0, d);
  }));
  same.forEach(([k, clock, d]) => { if (d < moved[clock]) out.add(k); });
  return out;
}

function shDraw() {
  const box = PL.el && $("#pl-shelf", PL.el);
  if (!box) return;
  if (!API.online) { box.innerHTML = needsHelper("the shelf on the card"); return; }
  const st = SH.st, on = st && st.on, c = on ? st.cache : null;
  const head = `<p class="sh-lead">The desk is a small shop whose <b>shelf</b> has room for only a few experts per layer; the cellar, its warehouse, holds
      them all. Every word asks each layer for a few: one already on the shelf is a <b class="sh-hit-t">hit</b>, one that isn't is a
      <b class="sh-miss-t">miss</b>, fetched from the cellar while another leaves.</p>`;
  // the controls are drawn again only when they change, so typing in them is never lost
  const w = on && st.writing;
  const ck = JSON.stringify([!!on, SH.busy, SH.err, w ? w.done : null, st && st.opening, st && st.note, st && st.config && st.config.model]);
  if (!$("#sh-ctl", box) || SH.ck !== ck) {
    box.innerHTML = head + `<div id="sh-ctl">${on ? shControls(st) : shForm(st)}</div><div id="sh-live"></div>`;
    SH.ck = ck; SH.sig = null; shWire(box);
  }
  const live = $("#sh-live", box);
  if (!on) { live.innerHTML = ""; return; }
  const text = w ? `<div class="sh-text">${esc(w.text) || `<span class="dim">…</span>`}${w.error ? `<p class="err">${esc(w.error)}</p>` : ""}</div>` : "";
  if (!c || c.error) {
    live.innerHTML = text + `<p class="err">The engine did not hand out its shelf: ${esc((c && c.error) || "no answer")}</p>`;
    return;
  }
  // nothing written since the last look: the shelf is the same, so don't draw it again
  const sig = JSON.stringify([c.totals, c.layers, w && w.text.length, SH.pick]);
  if (sig === SH.sig) return;
  SH.sig = sig;
  const groups = c.groups || [];
  const layers = c.layers || [], { hits, misses, pHits, pMiss, onCpu, gpuB, cpuB } = shCounts(c);
  const how = "icecore-engine's own count on this PC: GET /moe-cache (" + SH_SRC.json + ")";
  const rate = hits + misses ? hits / (hits + misses) : null;
  const counters = `<div class="sh-count">
      <div><b>${rate == null ? lb("–") : wk((rate * 100).toFixed(1) + "%", `hits ÷ (hits + misses) = ${fmt(hits)} ÷ ${fmt(hits + misses)}, the engine's counts of every layer`)}</b><span>hit rate</span></div>
      <div><b class="sh-hit-t">${ms(fmt(hits), "hits of every layer, " + how)}</b><span>hits: on the shelf</span></div>
      <div><b class="sh-miss-t">${ms(fmt(misses), "misses of every layer, " + how)}</b><span>misses: fetched</span></div>
      <div><b>${gpuB ? wk(fmtBytes(gpuB), `misses of the card's lookup${pMiss ? ", while writing and while reading long prompts," : ""} × the bytes of one expert (expert_bytes), both from the engine`) : ""}${gpuB && cpuB ? " + " : ""}${cpuB || !gpuB ? ms(fmtBytes(cpuB), "bytes the CPU lookup uploaded, " + how) : ""}</b><span>carried up the stairs</span></div>
    </div>${pHits + pMiss ? `<p class="dim pl-small">Reading long prompts, counted apart: ${ms(fmt(pHits), "prompt_hits of every layer, each expert once per block of words, " + how)} on the shelf, ${ms(fmt(pMiss), "prompt_misses of every layer, each expert once per block of words, " + how)} fetched.</p>` : ""}${onCpu ? `<p class="dim pl-small">${ms(fmt(onCpu), "cpu of every layer, " + how)} of the misses were worked out by the processor in the cellar instead of being fetched.</p>` : ""}`;
  const now = Date.now(), seen = {}, used = shUsed(SH.prev, groups);
  const grids = groups.map(g => {
    const rule = SH_RULE[g.rule] || SH_RULE.lru, next = shNext(g), maxAge = Math.max(1, ...g.slots.filter(Boolean).map(s => s[2]));
    const lstat = {}; layers.forEach(l => { lstat[l.il] = l; });
    const rows = shRows(g).map(r => {
      const tiles = r.slots.map((s, i) => {
        const k = g.id + ":" + (r.from + i), id = s ? s[0] + ":" + s[1] : "", was = SH.prev[k];
        seen[k] = { id, age: s ? s[2] : 0 };
        if (was && was.id !== id && s) SH.born[k] = { t: now, kind: "new" };
        else if (used.has(k)) SH.born[k] = { t: now, kind: "hit" };
        const b = SH.born[k], fresh = b && now - b.t < 1400 ? " " + b.kind : "", since = fresh ? `;animation-delay:${b.t - now}ms` : "";   // a redraw carries the flash on
        if (!s) return `<i class="sh-slot empty" data-k="${k}" data-tip="${esc(`<b>slot ${r.from + i}</b><br>empty: misses take the empty slots first, the lowest one before the others`)}"></i>`;
        const op = 0.28 + 0.72 * (1 - Math.min(1, s[2] / maxAge));
        const tip = `<b>layer ${s[0]}, expert ${s[1]}</b><br>slot ${r.from + i}, last used ${s[2]} ${g.age_unit} ago` +
          (s[3] >= 0 ? `<br>class ${s[3]}, use count ${s[4]}` : "") + (next.has(r.from + i) ? "<br><b>leaves next</b> by the engine's rule, unless the next word uses it" : "") +
          "<br>(the engine's own report, GET /moe-cache)";
        const label = r.slots.length > 24 || g.slots.length > 400 ? "" : g.rule === "lru" ? s[1] : `${s[0]}·${s[1]}`;   // a shared shelf names the layer too
        return `<i class="sh-slot${fresh}${next.has(r.from + i) ? " next" : ""}${SH.pick === k ? " on" : ""}" data-k="${k}" style="--a:${op.toFixed(2)}${since}" data-tip="${esc(tip)}">${label}</i>`;
      }).join("");
      const l = r.il != null ? lstat[r.il] : null, lr = l && l.hits + l.misses ? l.hits / (l.hits + l.misses) : null;
      return `<div class="sh-row"><span class="sh-lab" data-nonum="label">${r.label}</span>${r.il == null ? "" : `
        <span class="sh-lrate" data-nonum="label" data-tip="${esc(l ? `<b>layer ${r.il}</b><br>${l.hits} hits, ${l.misses} misses (the engine's count)` : "")}">${lr == null ? "" : `<i style="width:${(lr * 100).toFixed(1)}%"></i>`}</span>`}
        <span class="sh-slots${r.slots.length > 100 ? " many" : ""}" style="grid-template-columns:repeat(${r.slots.length},minmax(0,1fr))">${tiles}</span></div>`;
    }).join("");
    // a shared shelf has no row per layer, so each layer's hits and misses get their own strip
    const strip = g.rule === "lru" ? "" : `<div class="sh-layers">${g.layers.map(il => { const l = lstat[il], lr = l && l.hits + l.misses ? l.hits / (l.hits + l.misses) : null;
      return `<span data-nonum="label" data-tip="${esc(l ? `<b>layer ${il}</b><br>${l.hits} hits, ${l.misses} misses (the engine's count)` : "")}">layer ${il}<span class="sh-lrate">${lr == null ? "" : `<i style="width:${(lr * 100).toFixed(1)}%"></i>`}</span></span>`; }).join("")}</div>`;
    return `<div class="sh-group" style="flex-grow:${shRows(g).length}"><div class="dim pl-small sh-cap">${nm(esc(g.device))}: ${ms(fmt(g.n_slots), "slots of this group, " + how)} slots,
        ${g.rule === "lru" ? `${ms(fmt(g.slots_per_layer), "slots of each layer, " + how)} for each of ${ms(fmt(g.layers.length), "layers in this group, " + how)} layers` : `shared by ${ms(fmt(g.layers.length), "layers in this group, " + how)} layers`}.
        ${ms(fmt(g.n_expert), "experts of each layer in the cellar, " + how)} experts of ${ms(fmtBytes(g.expert_bytes), "the bytes of one expert in this group, " + how)} per layer. Lookup on the ${g.lookup === "GPU" ? "card" : "processor"}: <b>${rule.name}</b>.</div>
      ${strip}<div class="sh-grid${g.rule === "lru" ? "" : " shared"}">${rows}</div></div>`;
  }).join("");
  SH.prev = seen;
  const from = [SH_SRC.json, SH_SRC.route, SH_SRC[(SH_RULE[(groups[0] || {}).rule] || SH_RULE.lru).src], SH_SRC.cmd].map(x => `<code>${esc(x)}</code>`).join("<br>");
  live.innerHTML = `<div class="sh-left${groups.length > 2 ? " dense" : ""}">${groups.length ? grids : `<p class="dim">The engine caches no layer: no layer kept all its experts in RAM.</p>`}
    <div class="pl-key sh-key" data-nonum="label"><i class="sh-k-fresh"></i>used just now <i class="sh-k-old"></i>long ago
      <i class="sh-k-new"></i>just fetched <i class="sh-k-hit"></i>used again <i class="sh-k-next"></i>leaves next unless used <i class="sh-k-empty"></i>empty</div></div>
    <div class="sh-side">${counters}${text}<div id="sh-why">${shWhy(c)}</div>
    <p class="dim pl-small sh-src"><span class="sh-from" data-tip="${esc(from)}">Where these numbers come from</span></p></div>`;
  shWireSlots(live);
}

// the white box: one slot, and the rule worked through with its numbers
function shWhy(c) {
  const groups = c.groups || [];
  for (const g of groups) {
    const rule = SH_RULE[g.rule] || SH_RULE.lru;
    if (!SH.pick || !SH.pick.startsWith(g.id + ":")) continue;
    const i = +SH.pick.split(":")[1], s = g.slots[i];
    if (!s) return `<div class="sh-why"><b>Slot ${nm(String(i))}</b> is empty. Misses take the empty slots first, the lowest one before the others, and nothing has to leave.</div>`;
    const next = [...shNext(g)];
    const row = g.rule === "lru" ? shRows(g).find(r => i >= r.from && i < r.from + r.slots.length) : { from: 0, slots: g.slots };
    const rival = next.map(n => [n, g.slots[n]]).find(([n]) => n >= row.from && n < row.from + row.slots.length);
    const pooled = g.rule === "pooled_classlru";
    const score = v => `${pooled ? `(${v[2]} + 1)` : v[2]} ÷ 2^${v[3]} = ${shScore(g, v).toFixed(2)}`;
    const its = v => g.rule === "lru" ? `last used ${ms(fmt(v[2]), "the engine's age of that slot")} ${esc(g.age_unit)} ago, the longest in this row` : `its score is ${wk(score(v), "the highest age ÷ 2^class, worked the engine's way")}`;
    return `<div class="sh-why"><b>${nm(`Layer ${s[0]}, expert ${s[1]}`)}</b>, in slot ${nm(String(i))}.
      <p>${rule.how}</p>
      <p>This one: last used ${ms(fmt(s[2]), "the engine's age of this slot")} ${esc(g.age_unit)} ago${s[3] >= 0 ? `, class ${ms(String(s[3]), "the engine's class of this slot")} (use count ${ms(String(s[4]), "the engine's faded use count (CRF)")}), so its score is ${wk(score(s), "age ÷ 2^class, the engine's own order")}${pooled ? " (the clock moves on by one before it picks)" : ""}` : ""}.
      ${rival ? (rival[0] === i ? `<b>It leaves next</b>, unless the next word uses it: ${g.rule === "lru" ? "no other expert in this row was used longer ago" : "no other slot scores higher"}.` :
        `The next to leave is ${nm(`layer ${rival[1][0]}, expert ${rival[1][1]}`)} in slot ${nm(String(rival[0]))}, unless the next word uses it: ${its(rival[1])}.`) : ""}</p></div>`;
  }
  return `<p class="dim pl-small">Click a slot to see the rule worked through with its numbers.</p>`;
}

function shForm(st) {
  const f = SH.form || (SH.form = { dir: "", slots: 64 });
  const moe = M.moe && M.moe.nUsed, busy = SH.busy || (st && st.opening), note = st && st.note;
  const exps = M.tensors.filter(t => /_exps/.test(t.name)).reduce((a, t) => a + t.bytes, 0);
  return `<div class="sh-form">
      ${moe ? "" : `<p class="err">${mname()} has no experts, so it has no shelf. Open an expert model, such as ${nm("Qwen4-35B-A3B")}.</p>`}
      <label>icecore-engine's folder <input id="sh-dir" type="text" spellcheck="false" value="${esc(f.dir)}" placeholder="${esc((st && st.engine_dir_default) || "")}"></label>
      <label>slots per layer <input id="sh-n" type="number" min="1" max="512" value="${esc(String(f.slots))}"></label>
      <button class="primary" id="sh-on" ${moe && !busy ? "" : "disabled"}>${busy ? "Loading…" : "Open the shelf"}</button>
      <p class="dim pl-small">This loads ${mname()} with icecore-engine (not the official llama.cpp) and switches Live off: one model on the card at a time.
        ${moe ? `Every expert stays in RAM: ${wk(fGB(exps), "the expert tables (_exps) in the file's tensor table, added up")} of it, locked, so have that much free. With too little the PC can stop responding. ` : ""}The card keeps the slots you choose of each layer.
        It needs an NVIDIA card and an icecore-engine build that hands out its shelf. <b>${nm("Versions 0.1.0 to 0.1.2")} don't yet.</b> The program in that folder is started, so only type one you trust.
        The command: <code>${esc(SH_SRC.cmd)}</code>.</p>
      ${SH.err || note ? `<p class="err">${esc(SH.err || note)}</p>` : ""}</div>`;
}
function shControls(st) {
  const w = st.writing;
  return `<div class="sh-form">
      <input id="sh-q" type="text" value="${esc(SH.q || "Why does ice float?")}">
      <button class="primary" id="sh-go" ${w && !w.done ? "disabled" : ""}>${w && !w.done ? "Writing…" : "Write and watch"}</button>
      <button id="sh-off">Close the shelf</button>
      <span class="dim pl-small" data-tip="${esc(esc((st.config || {}).engine_dir || ""))}">${nm(esc(((st.config || {}).model || "").split(/[\\/]/).pop()))} is loaded. It closes by itself ${nm(String(Math.round(st.idle_close / 60)))} minutes after you leave this room.</span></div>
    ${SH.err ? `<p class="err">${esc(SH.err)}</p>` : ""}`;
}
function shWire(box) {
  const on = $("#sh-on", box);
  if (on) on.onclick = async () => {
    SH.form = { dir: $("#sh-dir", box).value.trim(), slots: +$("#sh-n", box).value || 64 };
    SH.busy = true; SH.err = null; shDraw();
    try {
      const job = await API.post("/api/shelf/on", { id: STATE.modelId, engine_dir: SH.form.dir || null, slots: SH.form.slots });
      await pollJob(job);
    } catch (e) { SH.err = "The shelf could not open: " + e.message; }
    SH.busy = false; shPoll();
  };
  const off = $("#sh-off", box);
  if (off) off.onclick = async () => { SH.busy = true; await API.post("/api/shelf/off").catch(() => {}); SH.busy = false; SH.prev = {}; shPoll(); };
  const go = $("#sh-go", box);
  if (go) go.onclick = async () => {
    SH.q = $("#sh-q", box).value; SH.err = null; SH.prev = {};
    try { await API.post("/api/shelf/write", { prompt: SH.q, n_predict: 64 }); } catch (e) { SH.err = e.message; }
    shPoll();
  };
}
function shWireSlots(box) {
  // pressed, not clicked: a redraw can fall between press and release
  $$(".sh-slot", box).forEach(t => t.onpointerdown = () => { SH.pick = SH.pick === t.dataset.k ? null : t.dataset.k; if (SH.st && SH.st.cache) $("#sh-why", box).innerHTML = shWhy(SH.st.cache); $$(".sh-slot.on", box).forEach(x => x.classList.remove("on")); if (SH.pick) t.classList.add("on"); });
}

function plStop() { clearInterval(PL.timer); clearInterval(SH.timer); PL.el = null; PL.seen = null; }
if (typeof registerFloor === "function") {
  registerFloor(2, { room: (el, r) => placementRoom(el, r), stop: plStop, state: "shown" });
}
