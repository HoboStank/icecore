"use strict";
// Floor 0, the ground: the machine. Writing one word means reading every weight that word uses, once, so how fast each
// device moves bytes out of its own memory sets a speed limit no software trick can beat (guessing ahead aside).
// The roads are measured by icecore-probe's `roads` command (POST /api/roads, a helper job, no model loaded): a table of
// the model's own storage type times one column, the very step a decode is made of, timed on each device; for each card
// the link (PCIe) is timed too. The page then divides the bytes one word reads by those speeds, and puts Live's measured
// writing speed under the limit.
// Self-contained: registerFloor(0, ...) lets the cutaway building open it as a room at #/floor/0.

const MC = { el: null, busy: false, err: "", res: null, timer: null };
const MC_SRC = {
  roads: "probe/icecore-probe.cpp:2985-3113 (road_read and cmd_roads: one table times one column, timed with ggml_backend_graph_compute; the link with ggml_backend_tensor_set/get)",
  threads: "probe/icecore-probe.cpp:1903 (Live sets n_threads only when given --threads) and helper/icecore/live.py (Live never passes --threads), so llama.cpp's default applies: llama_context_default_params().n_threads, read at probe/icecore-probe.cpp:3076",
  tablesOn: "probe/icecore-probe.cpp:981 (tables_on in Live's ready event: every table the graph used, by place)",
  route: "helper/icecore/api.py:337-347 (POST /api/roads)",
};
const mcGB = (v, how) => ms(v.toFixed(v >= 100 ? 0 : 1) + " GB/s", how);

// the storage type that holds the most bytes in the open model: the roads are timed on that type
function mcType() {
  if (!M || !M.typeStats) return "q4_K";
  const t = Object.entries(M.typeStats).sort((a, b) => b[1].bytes - a[1].bytes)[0];
  return t ? t[0] : "q4_K";
}
// bytes one word reads on each place, when Live has loaded the model (else null)
function mcPerPlace() {
  const st = typeof LX !== "undefined" && LX.state, e = st && st.engine;
  if (!e || !lxOn()) return null;
  const lists = e.tables_on || (e.weights_on && e.weights_on.tables);
  if (!lists) return null;
  const by = {}, at = {};
  for (const [p, names] of Object.entries(lists)) for (const n of names) if (!at[n]) at[n] = p;
  const used = M.moe && M.moe.nUsed ? M.moe.nUsed / M.moe.nExpert : 1;
  for (const t of M.tensors) {
    const p = at[t.name]; if (!p) continue;
    let b = t.bytes;
    if (/_exps/.test(t.name)) b *= used;
    else if (/^(token_embd|per_layer_token_embd)\./.test(t.name)) b /= t.shape[t.shape.length - 1];
    by[p] = (by[p] || 0) + b;
  }
  return by;
}

function machineRoom(el) {
  MC.el = el;
  el.classList.add("mc-room");
  const bpw = bytesPerWord(M);
  el.innerHTML = `<h1>The ground</h1>
    <p class="lead">Every word the model writes reads ${wk(fGB(bpw.total), bpw.sum)} of weights. Those bytes travel a
      <b>memory road</b> from wherever they are stored to the chip doing the sums. However clever the software, a word can't
      be written faster than its bytes can be read: the road sets a speed limit.</p>
    <div class="mc-facts" id="mc-facts"></div>
    ${API.online ? `<div class="mc-ask"><button class="primary" id="mc-go">Measure the roads</button>
      <span class="dim">timed with the model's own storage type, ${nm(esc(mcType()))}; no model is loaded, and it takes a few seconds</span>
      <span id="mc-st" class="mc-st"></span></div>` : needsHelper("how fast this machine moves bytes")}
    <div id="mc-roads"></div><div id="mc-limit"></div>`;
  mcFacts();
  const b = $("#mc-go", el); if (b) b.onclick = mcRun;
  if (MC.res) mcDraw();
}
function mcFacts() {
  const rows = FLOOR_REAL[0].facts(M);
  $("#mc-facts", MC.el).innerHTML = rows.map(([k, v]) => `<div class="mc-fact"><span>${esc(k)}</span><b>${v}</b></div>`).join("");
}

async function mcRun() {
  if (MC.busy) return;
  MC.busy = true; MC.err = ""; mcSt();
  try { MC.res = await pollJob(await API.post("/api/roads", { type: mcType(), mib: 512 })); }
  catch (e) { MC.err = e.message; }
  MC.busy = false; if (MC.el) { mcSt(); if (MC.res) mcDraw(); }
}
function mcSt() {
  const s = MC.el && $("#mc-st", MC.el); if (!s) return;
  s.innerHTML = MC.busy ? `<span class="pulse">filling a test table on each device and timing it…</span>` : MC.err ? `<span class="err">${esc(MC.err)}</span>` : "";
}

function mcDraw() {
  const el = MC.el, r = MC.res; if (!el || !r) return;
  const how = d => `bytes moved ÷ time, median of ${d.runs} runs on this PC (best ${d.best_ms.toFixed(2)} ms for ${fmt(d.bytes)} bytes: ${d.gb_s_best.toFixed(1)} GB/s); ${MC_SRC.roads}`;
  const max = Math.max(...r.devices.flatMap(d => [d.read, d.read_all_threads, d.link && d.link.to_card].filter(x => x && !x.error).map(x => x.gb_s_median)), 1);
  const lane = (label, x, cls) => !x ? "" : x.error ? `<div class="mc-lane"><span>${label}</span>${na(x.error)}</div>`
    : `<div class="mc-lane ${cls}"><span>${label}</span><div class="mc-road"><i style="width:${clamp(x.gb_s_median / max * 100, 1, 100)}%"><b class="mc-truck"></b></i></div>${mcGB(x.gb_s_median, how(x))}</div>`;
  $("#mc-roads", el).innerHTML = `<div class="card"><div class="mc-h">The memory roads <span class="dim">${r.type_note ? esc(r.type_note) : `a ${nm(esc(r.type))} table times one column on each device`}</span></div>
    ${r.devices.map(d => `<div class="mc-dev ${d.type === "cpu" ? "cpu" : "card"}"><div class="mc-dname">${d.type === "cpu" ? "Processor and normal memory" : "Graphics card"} <code>${esc(d.name)}</code> <span class="dim">${nm(esc(d.description || ""))}</span></div>
      ${lane(d.type === "cpu" ? `reading, with Live's ${ms(fmt(d.read && d.read.threads || r.live_threads), "threads: " + MC_SRC.threads)} threads` : "reading its own memory", d.read, "rd")}
      ${d.read_all_threads ? lane(`reading, with all ${ms(fmt(r.all_threads), "std::thread::hardware_concurrency on this PC")} threads`, d.read_all_threads, "rd2") : ""}
      ${d.link ? lane("over the link, to the card", d.link.to_card, "lk") + lane("over the link, back", d.link.from_card, "lk") : ""}</div>`).join("")}
    <p class="dim mc-small">Live never sets a thread count, so llama.cpp uses its default (<code>${esc(MC_SRC.threads)}</code>). On a machine with more cores,
      the second processor lane shows what that leaves on the table.</p></div>`;
  mcLimit();
}

// the speed limit: bytes per word ÷ road speed, per place when Live has loaded the model
function mcLimit() {
  const el = MC.el, r = MC.res; if (!r) return;
  const bpw = bytesPerWord(M), per = mcPerPlace();
  const speedOf = name => {
    const d = r.devices.find(x => x.name === name || name.startsWith(x.name)) || (/^CPU/.test(name) ? r.devices.find(x => x.type === "cpu") : null);
    return d && d.read && !d.read.error ? d.read.gb_s_median : null;
  };
  let secs = 0, parts = [], ok = true;
  if (per) {
    for (const [p, b] of Object.entries(per)) {
      const s = speedOf(p); if (!s) { ok = false; continue; }
      secs += b / (s * 1e9); parts.push(`${p}: ${fmt(Math.round(b))} bytes ÷ ${s.toFixed(1)} GB/s`);
    }
  } else {
    const card = r.devices.find(x => x.type !== "cpu" && x.read && !x.read.error), cpu = r.devices.find(x => x.type === "cpu");
    const d = card || cpu, s = d && d.read && !d.read.error ? d.read.gb_s_median : null;
    if (s) { secs = bpw.total / (s * 1e9); parts.push(`all ${fmt(Math.round(bpw.total))} bytes on ${d.name} ÷ ${s.toFixed(1)} GB/s (as if the whole model sat there; switch Live on for where it really is)`); }
    else ok = false;
  }
  if (!ok || !secs) { $("#mc-limit", el).innerHTML = `<div class="card">${na("a road could not be measured, so no speed limit can be worked out")}</div>`; return; }
  const limit = 1 / secs, live = liveSpeed();
  const top = Math.max(limit, live ? live.value : 0) * 1.1;
  $("#mc-limit", el).innerHTML = `<div class="card"><div class="mc-h">The speed limit <span class="dim">${per ? "where Live really put each table" : "if every table sat on the fastest road"}</span></div>
    <div class="mc-bar"><div class="mc-lim" style="width:${limit / top * 100}%"><span>${wk(limit.toFixed(1) + " words/s", "1 ÷ (" + parts.join(" + ") + ")")} at most</span></div>
      ${live ? `<div class="mc-dot" style="left:${clamp(live.value / top * 100, 0, 100)}%" data-tip="Live's measured writing speed on this PC"><i></i><span>${ms(live.value.toFixed(1) + " words/s", live.how)} measured</span></div>` : ""}</div>
    <p class="mc-small">${live ? `Live writes at ${wk(Math.round(live.value / limit * 100) + "%", `${live.value.toFixed(2)} measured ÷ ${limit.toFixed(2)} limit`)} of the limit. The rest goes to sums, waiting between steps, and work the road test doesn't do.`
      : `Switch Live on to put its measured writing speed under the limit.`}</p>
    <p class="dim mc-small">Found in the code: <code>${esc(MC_SRC.route)}</code>; <code>${esc(MC_SRC.tablesOn)}</code>.</p></div>`;
}

function mcStop() { MC.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(0, { room: el => machineRoom(el), stop: mcStop, state: "shown" });
}
