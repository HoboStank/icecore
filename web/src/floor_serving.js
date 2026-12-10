"use strict";
// Floor 8, the counter: reading speed and writing speed, measured apart. Both are the same call, llama_decode; the only
// difference is how many words go through the weights in one trip. Reading your prompt, Live packs up to n_ubatch words
// into each call; writing, it can pass only one, because the next word doesn't exist until this one is chosen.
// Measured by icecore-probe's live request `speed` (POST /api/live/speed, in the loaded Live process):
//   sweep: one text read again and again from an empty memory, cut into pieces of 1, 2, 4 ... n_ubatch words per call;
//   serve: your prompt read the way Live reads it, then words written one call each, every call timed on its own.
// Self-contained: registerFloor(8, ...) lets the cutaway building open it as a room at #/floor/8.

const SV = { el: null, busy: false, err: "", res: null, q: null, max: 64 };
const SV_SRC = {
  run: "probe/icecore-probe.cpp:1736-1866 (speed_run: every call is llama_decode plus llama_synchronize, timed with std::chrono::steady_clock)",
  render: "probe/icecore-probe.cpp:1698-1734 (speed_render: your words in the model's chat template, thinking off as Live does it)",
  request: "probe/icecore-probe.cpp:2277-2283 (the speed request in Live's loop; the notepad is emptied)",
  helper: "helper/icecore/live.py:348 (Session.speed) and helper/icecore/api.py:250-255 (POST /api/live/speed)",
};
const svTok = (v, how) => ms((v >= 100 ? Math.round(v) : v.toFixed(1)) + " words/s", how);
const svMs = (v, how) => ms((v >= 100 ? Math.round(v) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + " ms", how);

function servingRoom(el) {
  SV.el = el;
  el.classList.add("sv-room");
  const intro = `<h1>The counter</h1>
    <p class="lead">The kitchen makes words with one call, <code>llama_decode</code>: every weight the call needs is read from memory
      once per trip. Reading your prompt, Live packs many words into each trip. Writing, it can carry only one, because the next
      word doesn't exist until this one is chosen. Think of a delivery van that takes as long to drive with one parcel as with a
      full load: the trip costs the same, so reading is fast and writing is slow. This room times both, on this PC.</p>`;
  const links = `<p class="sv-links">${FLOORS[8].links.map(([t, h]) => `<a class="btn" href="${h}">${esc(t)}</a>`).join(" ")}</p>`;
  if (!API.online) { el.innerHTML = intro + needsHelper("reading and writing speed, measured apart") + svFacts() + links; return; }
  if (!lxOn()) {
    const st = LX.state, loading = LX.busy || (st && ["loading", "measuring"].includes(st.phase));
    el.innerHTML = intro + `<div class="card sv-need"><h2>${loading ? "Loading the model…" : "Load the model to time the counter"}</h2>
      <p>${loading ? `<span class="pulse">llama.cpp is loading ${mname()}.</span> This room fills in by itself when it's ready.`
        : `The trips are timed inside the running model, so ${mname()} has to be loaded. Switching Live on loads it.`}</p>
      ${loading ? "" : `<button class="primary" id="sv-on">Switch Live on for ${mname()}</button>`}</div>` + svFacts() + links;
    const b = $("#sv-on", el); if (b) b.onclick = () => lxSwitch(true);
    return;
  }
  if (SV.q == null) SV.q = typeof BD !== "undefined" ? BD.prompt : "Why does ice float?";
  el.innerHTML = intro + svFacts() + `<div class="card sv-ask">
      <label class="dim" for="sv-q">Your prompt, read and answered</label>
      <textarea id="sv-q" rows="2">${esc(SV.q)}</textarea>
      <div class="sv-row"><button class="primary" id="sv-go">Time the counter</button>
        <label class="dim">words to write <select id="sv-max">${[32, 64, 128, 256].map(n => `<option${n === SV.max ? " selected" : ""}>${n}</option>`).join("")}</select></label>
        <span class="dim">a minute or so; it also reads a fixed text in pieces of every size, and empties the notepad</span></div>
      <div id="sv-st" class="sv-st"></div></div>
    <div id="sv-serve"></div><div id="sv-sweep"></div>` + links;
  $("#sv-q", el).oninput = e => { SV.q = e.target.value; };
  $("#sv-max", el).onchange = e => { SV.max = +e.target.value; };
  $("#sv-go", el).onclick = svRun;
  svSt();
  if (SV.res) svDraw();
}
function svFacts() {
  const rows = FLOOR_REAL[8].facts(M);
  return `<div class="sv-facts">${rows.map(([k, v]) => `<div class="sv-fact"><span>${esc(k)}</span><b>${v}</b></div>`).join("")}</div>`;
}

async function svRun() {
  if (SV.busy) return;
  SV.busy = true; SV.err = ""; svSt();
  try {
    SV.res = await API.post("/api/live/speed", { messages: [{ role: "user", content: SV.q }], think: false, max: SV.max,
      sweep: true, tokens: 256, repeat: 2 });
  } catch (e) { SV.err = e.message; }
  SV.busy = false;
  if (SV.el) { svSt(); if (SV.res) svDraw(); }
}
function svSt() {
  const s = SV.el && $("#sv-st", SV.el); if (!s) return;
  s.innerHTML = SV.busy ? `<span class="pulse">reading the text in pieces of every size, then your prompt, then writing…</span>`
    : SV.err ? `<span class="err">${esc(SV.err)}</span>` : "";
}

function svDraw() { svServe(); svSweep(); }

// reading and writing, measured apart, and every call laid end to end on one time line
function svServe() {
  const el = SV.el, sp = SV.res && SV.res.speed, sv = sp && sp.serve;
  const box = $("#sv-serve", el); if (!box) return;
  if (!sv) { box.innerHTML = ""; return; }
  const rd_ = sv.read, wr = sv.write;
  const how = (x, what) => `${what}: ${x.tokens} words in ${x.decode_ms.toFixed(1)} ms of llama_decode calls, on this PC; ${SV_SRC.run}`;
  const ratio = wr.tok_s ? rd_.tok_s / wr.tok_s : null;
  const total = rd_.decode_ms + wr.decode_ms;
  const blocks = [];
  rd_.call_ms.forEach((t, k) => {
    const n = Math.min(sp.n_ubatch, rd_.tokens - k * sp.n_ubatch);
    blocks.push(`<i class="rd" style="flex-grow:${t}" data-tip="reading call ${k + 1}: ${n} words in one trip, ${t.toFixed(1)} ms"></i>`);
  });
  wr.call_ms.forEach((t, k) => {
    const w = wr.words[k] || {};
    blocks.push(`<i class="wr" style="flex-grow:${t}" data-tip="writing call ${k + 1}: the word ${esc(JSON.stringify(w.piece || ""))}, ${t.toFixed(1)} ms"></i>`);
  });
  const avgW = wr.call_ms.length ? wr.decode_ms / wr.call_ms.length : 0;
  const avgR = rd_.call_ms.length ? rd_.decode_ms / rd_.call_ms.length : 0;
  box.innerHTML = `<div class="card"><div class="sv-h">Reading and writing, measured apart <span class="dim">your prompt, ${esc(sv.prompt_how)}</span></div>
    <div class="sv-two">
      <div class="sv-big rd"><span>reading the prompt</span><b>${svTok(rd_.tok_s, how(rd_, "words read ÷ time"))}</b>
        <small>${ms(fmt(rd_.tokens), "the prompt's tokens, counted by the probe")} words in ${ms(fmt(rd_.calls), "llama_decode calls the probe made")} ${rd_.calls === 1 ? "trip" : "trips"}</small></div>
      <div class="sv-vs">${ratio ? wk(ratio.toFixed(ratio >= 10 ? 0 : 1) + "×", `${rd_.tok_s.toFixed(1)} ÷ ${wr.tok_s.toFixed(1)}`) : na("no word was written")}<span>faster</span></div>
      <div class="sv-big wr"><span>writing the answer</span><b>${wr.tok_s ? svTok(wr.tok_s, how(wr, "words written ÷ time")) : na("no word was written")}</b>
        <small>${ms(fmt(wr.tokens), "words written, one llama_decode each")} words, one trip each; stopped: <span data-nonum="word">${esc(sv.reason)}</span></small></div>
    </div>
    <div class="sv-h sv-h2">Every trip, end to end <span class="dim">width is time; hover a trip</span></div>
    <div class="sv-line">${blocks.join("")}</div>
    <div class="sv-legend"><span><i class="rd"></i>reading: ${svMs(avgR, `${rd_.decode_ms.toFixed(1)} ms ÷ ${rd_.calls} calls`)} a trip, up to ${ms(fmt(sp.n_ubatch), "n_ubatch, as the probe reported it")} words each</span>
      <span><i class="wr"></i>writing: ${wr.call_ms.length ? svMs(avgW, `${wr.decode_ms.toFixed(1)} ms ÷ ${wr.call_ms.length} calls`) : na("no word was written")} a trip, one word each</span>
      <span class="dim">total ${svMs(total, "reading time + writing time, llama_decode only")}</span></div>
    <p class="dim sv-small">A reading trip carries many words but costs only a little more than a writing trip: the weights are read once either way.
      Times are the calls alone (<code>${esc(SV_SRC.run)}</code>); choosing each word and sending it to the page come on top.</p></div>`;
}

// one trip, many parcels: the same text read in pieces of each size
function svSweep() {
  const el = SV.el, sp = SV.res && SV.res.speed, sw = sp && sp.sweep;
  const box = $("#sv-sweep", el); if (!box) return;
  if (!sw || !sw.runs || !sw.runs.length) { box.innerHTML = ""; return; }
  const top = Math.max(...sw.runs.map(r => r.tok_s), 1), live = liveSpeed();
  const cols = sw.runs.map(r => {
    const per = r.decode_ms / r.calls;
    const tag = r.size === 1 ? "like writing" : r.size === Math.min(sp.n_ubatch, sw.tokens) ? "how Live reads" : "";   // a text shorter than n_ubatch goes in one piece
    return `<div class="sv-col${tag ? " mark" : ""}">
      <div class="sv-bar"><i style="height:${clamp(r.tok_s / top * 100, 1, 100)}%"><em>${ms(r.tok_s >= 100 ? fmt(Math.round(r.tok_s)) : r.tok_s.toFixed(1), `${sw.tokens} words ÷ ${r.decode_ms.toFixed(1)} ms, the fastest of ${r.repeats_ms.length} runs on this PC; ${SV_SRC.run}`)}</em></i></div>
      <div class="sv-size">${ms(fmt(r.size), "words per llama_decode call in this run")}</div>
      <div class="sv-per dim">${svMs(per, `${r.decode_ms.toFixed(1)} ms ÷ ${r.calls} calls`)}<br>a trip</div>
      ${tag ? `<div class="sv-tag">${tag}</div>` : ""}</div>`;
  }).join("");
  const one = sw.runs.find(r => r.size === 1), full = sw.runs[sw.runs.length - 1];
  box.innerHTML = `<div class="card"><div class="sv-h">One trip, many parcels <span class="dim">the same ${ms(fmt(sw.tokens), "tokens in the sweep's text")} words, read from an empty notepad in pieces of each size; bars are words a second</span></div>
    <div class="sv-cols">${cols}</div>
    <p class="sv-small">${one && full && full !== one ? `Packing ${ms(fmt(full.size), "the largest piece in this run")} words into a trip instead of one makes reading
      ${wk((full.tok_s / one.tok_s).toFixed(1) + "×", `${full.tok_s.toFixed(1)} ÷ ${one.tok_s.toFixed(1)}`)} faster, while one trip only takes
      ${wk((full.decode_ms / full.calls / (one.decode_ms / one.calls)).toFixed(1) + "×", `${(full.decode_ms / full.calls).toFixed(2)} ms ÷ ${(one.decode_ms / one.calls).toFixed(2)} ms`)} as long.
      That is why serving many people at once (batching) is cheap: their words can share the trip.` : ""}
      ${live ? ` Live's own writing speed, measured when it loaded, is ${ms(live.value.toFixed(1) + " words/s", live.how)}.` : ""}</p>
    <p class="dim sv-small">The first pass is a warm-up and isn't counted (${ms(Math.round(sw.warmup_ms) + " ms", "the warm-up pass, timed by the probe")}).
      Found in the code: <code>${esc(SV_SRC.request)}</code>; <code>${esc(SV_SRC.helper)}</code>.</p></div>`;
}

function svStop() { SV.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(8, { room: el => servingRoom(el), stop: svStop, state: "shown" });
}
