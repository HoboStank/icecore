"use strict";
// Floor 2, the desk and the cellar: where each table of the model sits once llama.cpp has loaded it. The card's memory
// is the desk (fast, small); normal memory (RAM) is the cellar (big, slower to fetch from). A word that needs a table
// in the cellar waits for it, or the CPU does that part of the work.
// Every place here is llama.cpp's own: Live's ready event carries icecore-probe's weights_on, read from the tables the
// graph really used (probe/icecore-probe.cpp, weights_json), and with this probe `tables` names every table under its
// place. Sizes are the file's tensor table (read); sums say so (worked).
// Self-contained: registerFloor(2, ...) lets the cutaway building open it as a room at #/floor/2.

const PL = { el: null, layer: null, timer: null, seen: null };
const PL_SRC = {
  weightsOn: "probe/icecore-probe.cpp:929-971 (weights_json: the tables the graph used in the discovery pass, by place)",
  readme: "probe/README.md:107-119 (weights_on: places, tables, plan)",
  fit: "helper/icecore/live.py:89-101 (Live starts with llama.cpp's fit calculator's settings)",
  engine: "helper/icecore/live.py:415 (the Live state carries the ready event's devices and weights_on)",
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

function placementRoom(el) {
  PL.el = el;
  el.classList.add("pl-room");
  if (!M) { el.innerHTML = `<p class="dim">Open a model first.</p>`; return; }
  const eng = plEngine();
  el.innerHTML = `<h1>The desk and the cellar</h1>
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
  plTop(eng); plMap(eng); plSide(eng); plWord(eng);
  clearInterval(PL.timer);
  PL.timer = setInterval(() => {   // Live switching on fills the room in
    if (!PL.el || !document.body.contains(PL.el)) return clearInterval(PL.timer);
    const e = plEngine(), k = e ? JSON.stringify(e.on.places) : null;
    if (k !== PL.seen) { PL.seen = k; plTop(e); plMap(e); plSide(e); plWord(e); }
  }, 800);
}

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

function plStop() { clearInterval(PL.timer); PL.el = null; PL.seen = null; }
if (typeof registerFloor === "function") {
  registerFloor(2, { room: el => placementRoom(el), stop: plStop, state: "shown" });
}
