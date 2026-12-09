"use strict";
// Live mode on Explore: the Live switch (top bar), the dock at the bottom (ask, word chips, both speeds) and the
// lights on the whole model. Every light is a router's own pick for that word, read by icecore-probe on this PC while
// the model wrote it (helper/icecore/live.py streams the probe's lines). Nothing here is made up or smoothed.

const LX = {
  state: null,        // /api/live/state
  busy: false,        // switching on or off
  msgs: [],           // the conversation so far (thinking left out, as chat templates do)
  ans: null,          // the answer on screen: {id, question, steps, done, error, es, inThink}
  cur: -1,            // the word on screen (index into ans.steps)
  hold: false,        // a chip was clicked: stay on that word
  timer: null,
  pace: 4,            // words a second on screen (the engine is far faster; people can't read 180 a second)
  layer: null,        // the layer the right panel shows (the last plate hovered)
  err: "",
  saved: [],          // earlier answers on this model, kept on disk (/api/live/answers), newest first
  savedFor: null,     // the model path LX.saved belongs to
  replay: null,       // Live off, a kept answer on screen: {path, meta} (meta: null while the list shows)
};
const PACES = [1, 2, 3, 4, 6, 10, 20];   // the pace slider's steps, words a second (default 4)
const LX_EXPLORE = new Set(["model", "layer", "part", "expert", "neuron"]);
// on, and running the model this page has open (while the page switches models, the old answer must not be drawn
// on the new model's layers)
const lxOn = () => {
  const st = LX.state;
  if (!(st && st.on && ["ready", "writing"].includes(st.phase))) return false;
  const open = ((STATE.models && STATE.models.models) || []).find(x => x.id === STATE.modelId);
  return !open || !st.model || open.path === st.model.path;
};
const lxOpenPath = () => { const m = ((STATE.models && STATE.models.models) || []).find(x => x.id === STATE.modelId); return m ? m.path : null; };
// Live off, replaying a kept answer of the model this page has open: nothing is loaded, the lights are that run's picks
const lxReplaying = () => !lxOn() && !!LX.replay && LX.replay.path === lxOpenPath();
// the lights show: Live runs this model, or a kept answer of it plays again
const lxLit = () => lxOn() || lxReplaying();
const lxTag = () => lxReplaying() ? "Replay" : "Live";
// before a word is on screen: what to do to light this page up
const lxEmpty = here => lxReplaying() ? `Replay: pick an earlier answer on the whole model page and ${here}.`
  : `Live is on: ask the model something below and ${here}.`;
const lxHow = () => `the router's own pick, read by icecore-probe from llama.cpp on this PC while the model wrote this word` +
  ` (this run's picks)`;

// ---- the switch ----
const LX_TIP = $("#live-switch").dataset.tip;
function lxBar() {
  const sw = $("#live-switch");
  const on = !!(LX.state && LX.state.on), loading = LX.busy || (LX.state && ["loading", "measuring"].includes(LX.state.phase));
  sw.classList.toggle("on", on || loading);
  sw.classList.toggle("busy", !!loading);
  sw.setAttribute("aria-checked", on ? "true" : "false");
  // grey until one of your models is open (template.html starts it grey); Live that is already on can always go off
  sw.disabled = !API.online || (!STATE.modelId && !on);
  sw.dataset.tip = !API.online ? "Live needs the icecore helper: start icecore to use it."
    : sw.disabled ? "Live needs one of your own models: open one first." : LX_TIP;
  const explore = !!(CURRENT_ROUTE && LX_EXPLORE.has(CURRENT_ROUTE.view)), replay = lxReplaying();
  if (API.online && LX.savedFor !== lxOpenPath()) lxLoadSaved();
  // Live off: earlier answers of the open model can play again without loading it
  const rb = $("#live-replays");
  const rbShow = API.online && explore && !on && !loading && LX.saved.length > 0;
  if (rb.hidden === rbShow) { rb.hidden = !rbShow; fitSoon(); }
  rb.classList.toggle("on", replay);
  const dock = $("#dock");
  const show = API.online && (on || loading || LX.err || replay) && explore;
  if (dock.hidden === !!show) { dock.hidden = !show; fitSoon(); }
  if (!show) return;
  $("#dk-state").innerHTML = loading ? `<span class="pulse">Loading ${mname()} and measuring its speed on this PC…</span>`
    : LX.err ? `<span class="err" style="white-space:normal">${esc(LX.err)}</span>` : replay ? lxReplayState() : lxSpeeds();
  // a replay with Live off has nothing to ask: the box gives way to a close button
  $(".dk-think").hidden = $("#dk-in").hidden = $("#dk-send").hidden = replay;
  $("#dk-close").hidden = !replay;
  const writing = LX.ans && !LX.ans.done && !LX.ans.error;
  $("#dk-send").disabled = $("#dk-in").disabled = !lxOn() || !!writing;
  // pause, step, pace, replay: only once there are words to move through
  const a = LX.ans, ctl = $("#dk-ctl");
  ctl.hidden = !a || !a.steps.length;
  if (ctl.hidden) return;
  const last = a.steps.length - 1, playing = lxPlaying(), ended = LX.cur >= last && !!(a.done || a.error);
  const p = $("#dk-play");
  p.textContent = playing ? "⏸ pause" : "▶ play";
  p.setAttribute("aria-label", playing ? "Pause" : "Play");
  p.dataset.tip = playing ? "Pause on this word (space key)" : ended ? "Play this answer again from its first word (space key)"
    : "Play on from this word (space key)";
  $("#dk-first").disabled = $("#dk-prev").disabled = LX.cur <= 0;
  $("#dk-next").disabled = $("#dk-last").disabled = LX.cur >= last;
  $("#dk-pace-n").textContent = LX.pace + "/s";
  $("#dk-pace").value = Math.max(0, PACES.indexOf(LX.pace));
  $("#dk-replay").disabled = !(a.done || a.error);
}
const lxPlaying = () => !LX.hold && !!LX.timer;

function lxSpeeds() {
  const sp = LX.state && LX.state.speeds;
  if (!sp) return `<span class="dim">Live is on.</span>`;
  if (sp.error) return `<span class="dim">Live is on. Its speed could not be measured: ${esc(sp.error)}</span>`;
  const runs = sp.runs || {};
  const val = (x, name) => x.value == null ? na(x.why) :
    ms(`${x.value.toFixed(0)} tokens/s`, `${x.how}. The two runs: ${(runs[name] || []).join(" and ")} tokens/s.`);
  const nr = M.layers.filter(L => L.ffn === "experts").length;
  const same = sp.same_answer ? "Checked on this PC when Live was switched on: all four runs wrote exactly the same words."
    : "When Live was switched on, the runs on this PC did not all write the same words.";
  const why = `<b>Why is Live slower?</b><br>To show you each router's choice, the engine pauses at every router, for every word` +
    (nr ? ` (${nr} routers in this model)` : "") + `, so icecore can read what it picked. A model without experts has no routers` +
    ` to pause at. The answer is word-for-word the same either way. ${same}`;
  return `<span class="dk-speed">on this PC: ${val(sp.live_on, "live_on")} with Live on · ${val(sp.live_off, "live_off")} off
    <span class="dk-why" data-nonum="label" data-tip="${esc(why)}">why?</span></span>`;
}

// the dock's line during a replay with Live off: what it is, when it ran, and that run's own speeds
function lxReplayState() {
  const m = LX.replay.meta, a = LX.ans;
  if (!m || !a) return `<span class="dim">Live is off. Pick an earlier answer on the right: it plays again here with the picks
    of the run that wrote it, without loading the model.</span>`;
  const d = a.done, sp = m.speeds, off = sp && sp.live_off && sp.live_off.value != null ? sp.live_off : null;
  const on = d && d.write ? ms(`${d.write.tok_s.toFixed(0)} tokens/s`, `icecore-probe's own timing for this answer, with Live on: ` +
    `${d.write.tokens} tokens in ${(d.write.decode_ms / 1000).toFixed(2)} s of llama_decode`) + " with Live on" : "";
  const offs = off ? ` · ${ms(`${off.value.toFixed(0)} tokens/s`, `${off.how}, when Live was switched on for this run`)} off` : "";
  const why = `<b>A replay, with Live off</b><br>Nothing is loaded and nothing runs: every light is a pick the router really made` +
    ` when this answer was written, kept in icecore's own folder. The speeds are that run's own.`;
  return `<span class="dk-speed">replay, Live off · <span data-nonum="label">${esc(m.started || "")}</span>${on ? " · " + on : ""}${offs}
    <span class="dk-why" data-nonum="label" data-tip="${esc(why)}">what's this?</span></span>`;
}
// Live off: show the list of earlier answers (the button in the top bar), or close the replay (the dock's close button)
function lxClear(replay = null) {   // no answer on screen
  lxStop();
  LX.replay = replay; LX.ans = null; LX.cur = -1; LX.hold = false; LX.err = "";
  $("#dk-chips").innerHTML = ""; $("#dk-you").innerHTML = "";
}
function lxReplayList() {
  if (lxOn() || LX.busy) return;
  lxClear({ path: lxOpenPath(), meta: null });
  if (CURRENT_ROUTE.view !== "model" || (CURRENT_ROUTE.sel || "model") !== "model") go("#/model");
  else render();
}
function lxCloseReplay() {
  if (!LX.replay) return;
  lxClear();
  render();
}
$("#live-replays").addEventListener("click", lxReplayList);
$("#dk-close").addEventListener("click", lxCloseReplay);

async function lxSwitch(on) {
  if (LX.busy || !API.online || (on && !STATE.modelId)) return;     // no model open: #/live gets here too
  LX.busy = true; LX.err = "";
  lxStop();
  if (LX.replay) lxClear();
  lxBar();
  try {
    if (on) {
      const job = await API.post("/api/live/on", { id: STATE.modelId });
      await pollJob(job, () => API.get("/api/live/state").then(s => { LX.state = s; lxBar(); }).catch(() => {}));
      LX.msgs = []; LX.ans = null; LX.cur = -1;
      lxLoadSaved();
    } else {
      await API.post("/api/live/off");
    }
  } catch (e) { LX.err = (on ? "Live could not start: " : "") + e.message; }
  LX.state = await API.get("/api/live/state").catch(() => null);
  LX.busy = false;
  render();
}
$("#live-switch").addEventListener("click", () => lxSwitch(!(LX.state && LX.state.on)));
// another model in the top bar: Live stops (one model on the card at a time); switch it on again for the new one
$("#model-switch").addEventListener("change", () => {
  if (LX.state && LX.state.on) lxSwitch(false);
  if (LX.replay) lxClear();
});

async function lxBoot() {
  LX.state = await API.get("/api/live/state").catch(() => null);
  if (LX.state && LX.state.on && LX.state.model) {    // Live was left on: open the model it runs
    const m = ((STATE.models && STATE.models.models) || []).find(x => x.path === LX.state.model.path);
    if (m && m.id !== STATE.modelId) await openModel(m.id);
  }
  await lxLoadSaved();
}

// earlier answers on the open model (kept in icecore's own folder), to play again, with Live on or off
async function lxLoadSaved() {
  const path = lxOpenPath();
  LX.savedFor = path;
  const r = await API.get("/api/live/answers").catch(() => null);
  if (LX.savedFor !== path) return;     // the page opened another model meanwhile
  LX.saved = ((r && r.answers) || []).filter(x => x.model && x.model.path === path && x.state === "done").slice(0, 4);
  if (CURRENT_ROUTE && CURRENT_ROUTE.view === "model" && (CURRENT_ROUTE.sel || "model") === "model" && lxLit()
      && (!LX.ans || LX.cur < 0)) lxInfo();
  lxBar();
}
async function lxOpenSaved(id) {
  if (LX.ans && !LX.ans.done && !LX.ans.error) return;   // never while the model is writing
  let r;
  try { r = await API.get("/api/live/answer?id=" + encodeURIComponent(id)); }
  catch (e) { LX.err = "That answer could not be read: " + e.message; lxBar(); return; }
  const um = ((r.request && r.request.messages) || []).filter(m => m.role === "user").pop();
  const a = { id, question: r.meta.question || "", qfull: um ? um.content : (r.request && r.request.prompt) || r.meta.question || "",
    steps: [], inThink: false, done: null, error: null, saved: r.meta.started };
  const was = lxLit();
  lxStop();
  LX.ans = a; LX.cur = -1; LX.hold = false; LX.err = "";
  if (!lxOn()) LX.replay = { path: r.meta.model && r.meta.model.path, meta: r.meta };
  $("#dk-chips").innerHTML = "";
  lxYou(a, "Replay · ");
  r.events.forEach(ev => lxEvent(ev, a, false));
  if (!was) render();     // the page was drawn without lights: draw it again with them
  lxStart(); lxBar();
}

// ---- asking, and the stream of words ----
async function lxSend() {
  const q = $("#dk-in").value.trim();
  if (!q || !lxOn() || (LX.ans && !LX.ans.done && !LX.ans.error)) return;
  LX.err = "";
  LX.msgs.push({ role: "user", content: q });
  let r;
  try {
    r = await API.post("/api/live/ask", { messages: LX.msgs, think: $("#dk-think").checked, max: 1024 });
  } catch (e) {
    LX.msgs.pop(); LX.err = e.message; lxBar(); return;
  }
  $("#dk-in").value = "";
  if (LX.ans && LX.ans.es) LX.ans.es.close();
  LX.ans = { id: r.answer, question: q, qfull: q, steps: [], inThink: false, done: null, error: null, firstNext: null };
  LX.cur = -1; LX.hold = false;
  $("#dk-chips").innerHTML = "";
  lxYou(LX.ans, "");
  const es = new EventSource("/api/live/stream?answer=" + encodeURIComponent(r.answer));
  LX.ans.es = es;
  const a = LX.ans;
  es.onmessage = m => { if (LX.ans === a) lxEvent(JSON.parse(m.data)); };
  es.addEventListener("end", () => es.close());
  es.addEventListener("failed", m => { es.close(); if (LX.ans === a && !a.done) { a.error = JSON.parse(m.data).error; lxBar(); } });
  lxStart();
  lxBar();
}
$("#dk-send").addEventListener("click", lxSend);
$("#dk-in").addEventListener("keydown", e => { if (e.key === "Enter") lxSend(); });
// ---- pause, step, pace, replay ----
function lxGo(i) {   // stop on word i
  const a = LX.ans;
  if (!a || !a.steps.length) return;
  LX.hold = true; lxStop();
  lxShow(Math.max(0, Math.min(i, a.steps.length - 1)));
  lxBar();
}
function lxPlayPause() {
  const a = LX.ans;
  if (!a || !a.steps.length) return;
  if (lxPlaying()) { LX.hold = true; lxStop(); }
  else if (LX.cur >= a.steps.length - 1 && (a.done || a.error)) return lxReplay();
  else { LX.hold = false; lxStart(); }
  lxBar();
}
function lxReplay() {   // the same answer again, from the first word of your question
  if (!LX.ans || !LX.ans.steps.length) return;
  LX.hold = false; LX.cur = (LX.ans.youStart || 0) - 1;
  $$("#dk-chips .dk-chip").forEach(c => c.classList.remove("seen", "cur"));
  lxStart(); lxBar();
}
$("#dk-first").addEventListener("click", () => lxGo(0));
$("#dk-prev").addEventListener("click", () => lxGo(LX.cur - 1));
$("#dk-next").addEventListener("click", () => lxGo(LX.cur + 1));
$("#dk-last").addEventListener("click", () => {
  if (!LX.ans || !LX.ans.steps.length) return;
  LX.hold = false; lxShow(LX.ans.steps.length - 1); lxStart(); lxBar();
});
$("#dk-play").addEventListener("click", lxPlayPause);
$("#dk-replay").addEventListener("click", lxReplay);
$("#dk-pace").addEventListener("input", e => {
  LX.pace = PACES[+e.target.value] || 4;
  if (LX.timer) { clearInterval(LX.timer); LX.timer = setInterval(lxTick, 1000 / LX.pace); }
  lxBar();
});
// keys, while the dock shows an answer (not while typing in a box): space pauses or plays, arrows step. Space on a
// focused button is that button's own click, so it is left alone there.
document.addEventListener("keydown", e => {
  const t = e.target instanceof Element ? e.target : document.body;
  if (t.matches("input, textarea, select") || $("#dock").hidden || !LX.ans || !LX.ans.steps.length) return;
  if (e.key === " " && !t.matches("button")) { e.preventDefault(); lxPlayPause(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); lxGo(LX.cur - 1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); lxGo(LX.cur + 1); }
});

// one line of the stream (or of a kept answer, for a replay: live = false)
function lxEvent(ev, a = LX.ans, live = true) {
  if (ev.event === "step" && (ev.phase === "write" || ev.phase === "read")) {
    const piece = ev.token.piece, read = ev.phase === "read";
    if (!read && !a.readDone) lxReadDone(a);
    let think = a.inThink, tag = /^<\|[^|]*\|>$/.test(piece);
    if (piece === "<think>") { a.inThink = true; think = true; tag = true; }
    else if (piece === "</think>") { a.inThink = false; think = true; tag = true; }
    a.steps.push({ pos: ev.pos, piece, id: ev.token.id, experts: ev.experts || null, weights: ev.weights || null,
      next: ev.next || [], chosen: ev.chosen, think: think && !read, tag, read });
    lxChip(a.steps.length - 1);
  } else if (ev.event === "step" && ev.phase === "read-end") {
    // the real chances for the answer's first word, worked out after the question's last word
    const last = a.steps[a.steps.length - 1];
    if (last && last.read) { last.next = ev.next || []; last.chosen = ev.chosen; }
    lxReadDone(a);
  } else if (ev.event === "done") {
    if (!a.readDone) lxReadDone(a);
    a.done = ev;
    if (live) {
      const text = ev.text.includes("</think>") ? ev.text.split("</think>").pop().trim() : ev.text.trim();
      LX.msgs.push({ role: "assistant", content: text });
      API.get("/api/live/state").then(s => { LX.state = s; lxBar(); }).catch(() => {});
      lxLoadSaved();
    }
  } else if (ev.event === "error") {
    if (!a.readDone) lxReadDone(a);
    a.error = ev.error;
    if (live) LX.msgs.pop();   // the question had no answer: leave it out of the conversation
  }
  if (live) lxBar();
}

// a next-word candidate as text: a piece that is only part of a character (piece_hex) can't be shown on its own
const nextText = t => t.piece_hex ? "(part of a character)" : JSON.stringify(t.piece);
function chipText(s) {
  if (s.read && (s.piece === "<think>" || s.piece === "</think>")) return s.piece === "<think>" ? "‹think›" : "‹/think›";
  if (s.piece === "<think>") return "(thinking)";
  if (s.piece === "</think>") return "(end of thinking)";
  const sp = /^<\|([^|]*)\|>$/.exec(s.piece);
  if (sp) return "‹" + sp[1] + "›";
  const t = s.piece.replace(/\n/g, "↵").trim();
  return t || "·";
}
function lxChip(i) {
  const a = LX.ans, s = a.steps[i];
  if (!s.read && (i === 0 || a.steps[i - 1].read)) {   // where the question ends and the answer starts
    const d = document.createElement("span");
    d.className = "dk-sep"; d.textContent = "Model:"; d.dataset.nonum = "label";
    $("#dk-chips").appendChild(d);
  }
  const c = document.createElement("span");
  c.className = "dk-chip" + (s.think ? " think" : "") + (s.tag ? " tag" : "") + (s.read ? " rd" : "") + (i <= LX.cur ? " seen" : "");
  c.textContent = chipText(s);
  c.dataset.i = i;
  c.dataset.nonum = "label";
  lxChipTip(c, s, i);
  c.onclick = () => { LX.hold = true; lxShow(i); lxBar(); };
  $("#dk-chips").appendChild(c);
}
function lxChipTip(c, s, i) {
  const a = LX.ans;
  const nr = a.steps.filter(x => x.read).length;
  c.dataset.tip = `<b>${esc(JSON.stringify(s.piece))}</b><br>` + (!s.read ? `word ${i + 1 - nr} the model wrote${s.think ? " (thinking)" : ""}`
    : s.tpl ? "part of the chat template: words the engine adds around your message, so the model knows who is talking" +
      "<br>the model reads them like your own words"
    : `word ${i + 1} the model read: your question (it reads the whole question in one go)`) + `<br>click: show this word's picks`;
}
// "You:" in the dock (the question itself shows as chips, with its own lights)
function lxYou(a, pre) {
  $("#dk-you").innerHTML = `${pre ? `<b>${pre}</b>` : ""}<b data-nonum="label" data-tip="${esc("<b>You asked</b><br>" + esc(a.question))}">You:</b>`;
}
// once the question is read: which of its words are yours (the rest is the chat template), and play from your first one
function lxReadDone(a) {
  a.readDone = true;
  const reads = a.steps.filter(s => s.read);
  if (!reads.length) return;
  let at = 0;
  const spans = reads.map(s => { const b = at; at += s.piece.length; return [b, at]; });
  const text = reads.map(s => s.piece).join(""), q = (a.qfull || "").trim();
  const k = q ? text.lastIndexOf(q) : -1;
  reads.forEach((s, j) => {
    s.tpl = k < 0 ? s.tag : !(spans[j][1] > k && spans[j][0] < k + q.length);
    s.you = !s.tpl;
  });
  const first = reads.findIndex(s => s.you);
  a.youStart = first < 0 ? 0 : first;
  if (LX.ans !== a) return;
  $$("#dk-chips .dk-chip.rd").forEach(c => {
    const s = a.steps[+c.dataset.i];
    c.classList.toggle("tpl", !!s.tpl);
    lxChipTip(c, s, +c.dataset.i);
  });
  if (!LX.hold && LX.cur < a.youStart - 1) LX.cur = a.youStart - 1;   // the template's opening words count as seen
}

// ---- playing the words at a readable pace ----
function lxStart() {
  clearInterval(LX.timer);
  LX.timer = setInterval(lxTick, 1000 / LX.pace);
  lxTick();
}
function lxStop() { clearInterval(LX.timer); LX.timer = null; }
function lxTick() {
  const a = LX.ans;
  if (!a || LX.hold) return;
  if (!a.readDone && a.steps.length && a.steps[a.steps.length - 1].read) return;   // still reading: wait for it all
  if (LX.cur < a.steps.length - 1) lxShow(LX.cur + 1);
  else if (a.done || a.error) { lxStop(); lxBar(); }
}

function lxShow(i) {
  const a = LX.ans;
  if (!a || !a.steps[i]) return;
  const climb = LX.cur !== i;
  LX.cur = i;
  $$("#dk-chips .dk-chip").forEach(c => {
    const k = +c.dataset.i;
    c.classList.toggle("cur", k === i);
    c.classList.toggle("seen", k < i);
  });
  const cc = $(`#dk-chips .dk-chip[data-i="${i}"]`);
  if (cc) cc.scrollIntoView({ block: "nearest", inline: "nearest" });
  lxPaint(climb);
  lxBar();
}

// the page on screen shows the word on screen: the whole model, a layer, its expert grid, or one expert
function lxPaint(climb) {
  const r = CURRENT_ROUTE;
  if (!r || !lxLit()) return;
  if (r.view === "model") { lxLights(climb); if ((r.sel || "model") === "model") lxInfo(); }
  else if (r.view === "part" && r.part === "experts" && M.moe) lxGrid(r.il);
  else if (r.view === "expert") lxExpert(r.il, r.expert);
  else if (r.view === "layer") lxLayer(r.il);
}
const lxNow = () => (LX.ans && LX.cur >= 0 && LX.ans.steps[LX.cur]) || null;
const lxWord = s => `<span data-nonum="label">“${esc(chipText(s))}”</span>`;
// why a word has no picks on a layer with experts. Reading a question, llama.cpp runs the last layer only for the
// words whose next-word chances it needs: the question's last word (for the answer's first word).
const lxNone = (s, il) => s.read && il === M.layers.length - 1
  ? "skipped for this word: in the last layer llama.cpp only works on the question's last word, the one whose next-word chances it needs"
  : "no picks read for this word here";

// a layer's expert grid: white = picked for this word, green = picked for earlier words (brighter: more of them)
function lxGrid(il) {
  const svg = $("#stage svg");
  if (!svg || !$("[data-e]", svg)) return;
  const a = LX.ans, s = lxNow();
  svg.classList.toggle("lxg", !!s);
  const per = s ? (lxWoken(LX.cur)[il] || new Map()) : new Map();
  const ex = (s && s.experts && s.experts[il]) || [], wt = (s && s.weights && s.weights[il]) || [];
  $$("[data-e]", svg).forEach(g => {
    const e = +g.dataset.e, ks = per.get(e) || [], k = ex.indexOf(e);
    g.classList.toggle("lx-now", k >= 0);
    g.classList.toggle("lx-before", k < 0 && ks.length > 0);
    if (ks.length) g.style.setProperty("--lxo", Math.min(1, 0.3 + 0.12 * ks.length).toFixed(2));
    else g.style.removeProperty("--lxo");
    const words = ks.slice(-8).map(j => "“" + esc(chipText(a.steps[j])) + "”").join(" ");
    g.dataset.tip = `<b>Expert ${e} of layer ${il}</b>` + (s ? (k >= 0
      ? `<br>picked for “${esc(chipText(s))}”, router weight ${(wt[k] * 100).toFixed(0)}% (measured on this PC)`
      : `<br>not picked for “${esc(chipText(s))}”`) +
      `<br>${ks.length ? `woke for ${ks.length} word${ks.length > 1 ? "s" : ""} of this answer so far: ${words}${ks.length > 8 ? " …" : ""}`
        : "not woken yet in this answer"}` : "") + "<br>click to open";
  });
  const old = $("#lx-gridline", svg);
  if (old) old.remove();
  if (!s) return TL(svg, { id: "lx-gridline", x: 30, y: 100, class: "sub", style: "fill:var(--glow)",
    text: lxEmpty("the experts it picked light up here") });
  if (!(s.experts && s.experts[il])) return TL(svg, { id: "lx-gridline", x: 30, y: 100, class: "sub", style: "fill:var(--glow)",
    text: `${lxTag()}, “${chipText(s)}”: ${lxNone(s, il)}; green: earlier words` });
  T(svg, { id: "lx-gridline", x: 30, y: 100, class: "sub", style: "fill:var(--glow)",
    text: `${lxTag()}, “${chipText(s)}”: this layer's router picked ${ex.length} of ${M.moe.nExpert} experts (white); green: earlier words` },
  "measured", lxHow());
}

// one expert's page: is it picked for this word, and which words of the answer woke it
function lxExpert(il, e) {
  const pane = $("#stage .pane");
  if (!pane) return;
  let card = $("#lx-expert");
  if (!card) {
    card = document.createElement("div");
    card.id = "lx-expert"; card.className = "card lx-xcard";
    const lead = $(".lead", pane);
    if (lead) lead.after(card); else pane.prepend(card);
  }
  const a = LX.ans, s = lxNow();
  if (!s) {
    card.innerHTML = `<h3>${lxTag()}</h3><p class="dim">${lxReplaying() ? "Pick an earlier answer on the whole model page" :
      "Ask the model something below"}: this card shows the words that wake this expert up.</p>`;
    return;
  }
  const ks = (lxWoken(LX.cur)[il] || new Map()).get(e) || [];
  const ex = (s.experts && s.experts[il]) || [], wt = (s.weights && s.weights[il]) || [], k = ex.indexOf(e);
  const now = k >= 0
    ? `<b>Picked</b> for ${lxWord(s)}, with router weight ${ms((wt[k] * 100).toFixed(0) + "%", "this expert's router weight for this word: " + wt[k] + "; " + lxHow())}.`
    : ex.length ? `Not picked for ${lxWord(s)}: this layer's router chose experts ${ms(ex.join(", "), lxHow())}.`
      : `No picks for ${lxWord(s)} on this layer: ${lxNone(s, il)}.`;
  const chips = ks.slice(-40).map(j => `<span class="dk-chip seen${j === LX.cur ? " cur" : ""}${a.steps[j].think ? " think" : ""}"
    data-i="${j}" data-nonum="label" data-tip="click: show this word">${esc(chipText(a.steps[j]))}</span>`).join("");
  card.innerHTML = `<h3>${lxTag()}: <span data-nonum="label">expert ${e}</span> in this answer</h3><p>${now}</p>
    <p>${ks.length ? `Woke for ${wk(fmt(ks.length), "words of this answer that picked this expert, counted")} of the
      ${wk(fmt(LX.cur + 1), "words shown so far, counted")} words so far${ks.length > 40 ? " (the last 40 below)" : ""}:`
      : "No word of this answer has woken it so far."}</p>${ks.length ? `<div class="lx-words">${chips}</div>` : ""}`;
  $$(".dk-chip", card).forEach(c => c.addEventListener("click", () => lxGo(+c.dataset.i)));
}

// inside one layer: one line with this word's picks here
function lxLayer(il) {
  const svg = $("#stage svg");
  if (!svg) return;
  const old = $("#lx-layerline", svg);
  if (old) old.remove();
  const s = lxNow(), L = M.layers[il];
  const at = { id: "lx-layerline", x: 30, y: 104, class: "sub", style: "fill:var(--glow)" };
  if (!s) return TL(svg, Object.assign(at, { text: lxEmpty("this layer's picks show here") }));
  const ex = s.experts && s.experts[il];
  if (L.ffn !== "experts" || !ex) return TL(svg, Object.assign(at, { text: `${lxTag()}, “${chipText(s)}”: passes through this layer` +
    (L.ffn === "experts" ? ` (${lxNone(s, il)})` : " (no experts here: every word uses the same block)") }));
  T(svg, Object.assign(at, { text: `${lxTag()}, “${chipText(s)}”: this layer's router picked experts ${ex.join(", ")}. Open the experts to see them.` }),
    "measured", lxHow());
}

// which experts each layer used, this word and the words before it: per layer, expert -> [word indices]
function lxWoken(upto) {
  const per = M.layers.map(() => new Map());
  for (let k = 0; k <= upto; k++) {
    const ex = LX.ans.steps[k].experts;
    if (!ex) continue;
    ex.forEach((list, il) => {
      if (!list || !per[il]) return;
      for (const e of list) {
        const m = per[il];
        if (!m.has(e)) m.set(e, []);
        m.get(e).push(k);
      }
    });
  }
  return per;
}

// ---- the lights on the whole model ----
function lxDecorate(svg) {
  if (!lxLit() || !MODEL_GEOM || MODEL_GEOM.svg !== svg) return;
  svg.classList.add("lx");
  const { x0, d, yOf, outY } = MODEL_GEOM;
  S("g", { id: "lx-spots" }, svg);
  const mk = S("g", { id: "lx-mark", "data-nonum": "label" }, svg);
  S("path", { d: `M${x0 - 34},${yOf(0)} l-10,-6 v12 z`, fill: "var(--glow)" }, mk);
  S("text", { id: "lx-word", x: x0 - 50, y: yOf(0) + 4, "text-anchor": "end", class: "lbl", fill: "var(--glow)" }, mk);
  // four lines of small text, above the line that leaves the top layer: free on every model, however many layers it has
  S("g", { id: "lx-next", transform: `translate(${x0 + MODEL_GEOM.w + d + 14}, ${outY - 60})`, "data-nonum": "label" }, svg);
  $$(".plate", svg).forEach(g => g.addEventListener("mouseover", () => {
    const il = +g.dataset.il;
    g.setAttribute("data-tip", lxPlateTip(il));
    if (LX.layer !== il) { LX.layer = il; if ((CURRENT_ROUTE.sel || "model") === "model") lxInfo(); }
  }));
  if (LX.ans && LX.cur >= 0) lxLights(false);
}

function lxLights(climb) {
  const G = MODEL_GEOM, a = LX.ans;
  if (!G || !a || LX.cur < 0 || !$("#lx-spots")) return;
  const s = a.steps[LX.cur], per = lxWoken(LX.cur);
  const nExp = lxEngine().n_expert || (M.moe && M.moe.nExpert) || 0;
  // spots on each expert layer's front edge: white = picked for this word, green = picked for an earlier word
  let html = "";
  if (nExp) {
    const cw = G.w / nExp;
    per.forEach((m, il) => {
      if (!m.size) return;
      const y = G.yOf(il), now = new Set((s.experts && s.experts[il]) || []);
      for (const [e, ks] of m) {
        const isNow = now.has(e);
        const op = isNow ? 1 : Math.min(1, 0.35 + 0.15 * ks.length);
        html += `<rect class="${isNow ? "lx-now" : "lx-before"}" x="${(G.x0 + e * cw).toFixed(2)}" y="${y}" width="${Math.max(1.2, cw - 0.4).toFixed(2)}" height="${G.thick}" opacity="${op.toFixed(2)}"/>`;
      }
    });
  }
  $("#lx-spots").innerHTML = html;
  // the word climbs the stack; each plate glows as the word passes it
  const ms_ = Math.min(600, 800 / LX.pace);
  const plates = $$(".plate", G.svg);
  if (climb) {
    plates.forEach(p => { p.classList.remove("lx-pass"); p.style.transitionDelay = ""; });
    void G.svg.getBoundingClientRect();
  }
  plates.forEach(p => { if (climb) p.style.setProperty("--lxd", (+p.dataset.il / G.n * ms_).toFixed(0) + "ms"); p.classList.add("lx-pass"); });
  const mk = $("#lx-mark");
  $("#lx-word").textContent = `“${chipText(s)}”`;
  if (climb) {
    mk.style.transition = "none";
    mk.style.transform = "translate(0px, 0px)";
    void mk.getBoundingClientRect();
    mk.style.transition = `transform ${ms_}ms linear`;
  }
  mk.style.transform = `translate(0px, ${G.yOf(G.n - 1) - G.yOf(0)}px)`;
  // at the top: the real next-word chances
  const nx = $("#lx-next");
  nx.innerHTML = "";
  TL(nx, { x: 0, y: 0, class: "sub", text: !s.read ? "next word, as this word reaches the top:"
    : s.next.length ? "the answer's first word, after the question's last:" : "reading the question: no next-word guess yet" });
  s.next.slice(0, 3).forEach((t, k) => T(nx, { x: 0, y: 16 + k * 15, class: "sub", style: `fill:${k ? "var(--dim)" : "var(--ink)"}`,
    text: `${nextText(t)} ${(t.prob * 100).toFixed(t.prob < 0.01 ? 2 : 0)}%` }, "measured",
    "the model's own scores for the next word after this one, turned into chances (softmax over the whole vocabulary), on this PC"));
}

function lxPlateTip(il) {
  const L = M.layers[il], a = LX.ans;
  const head = `<b>Layer ${il}</b> · ${layerName(L)}${L.ffn === "experts" ? " + experts" : ""}`;
  if (!a || LX.cur < 0) return `${head}<br>Ask the model something below: this layer lights up with the experts it really picks.`;
  const s = a.steps[LX.cur], ex = s.experts && s.experts[il];
  if (!ex) return `${head}<br>${L.ffn === "experts" ? lxNone(s, il) : "no experts here: every word goes through the same block"}<br>click to open`;
  const per = lxWoken(LX.cur - 1)[il];
  const again = ex.filter(e => per.has(e));
  return `${head}<br>for “${esc(chipText(s))}” the router picked experts ${ex.join(", ")}` +
    `<br>${again.length} of them also woke for earlier words of this answer<br>hover moves the panel on the right here · click to open`;
}

// ---- the right-hand panel while Live is on ----
// where the answer on screen ran: the engine running now, or, for a replay with Live off, what the answer kept
function lxEngine() {
  if (lxReplaying()) {
    const e = (LX.replay.meta && LX.replay.meta.engine) || {};
    return { probe: e.probe, devices: e.devices, weights_on: e.weights_on, n_expert: e.n_expert != null ? e.n_expert : (M.moe ? M.moe.nExpert : 0), kept: true };
  }
  const eng = (LX.state && LX.state.engine) || {};
  return { probe: eng.probe, devices: eng.devices, weights_on: eng.weights_on, n_expert: (eng.model || {}).n_expert || 0 };
}
function lxInfo() {
  const a = LX.ans, eng = lxEngine(), replay = lxReplaying();
  const nExp = eng.n_expert || 0;
  const expLayers = M.layers.filter(L => L.ffn === "experts").map(L => L.il);
  const ran = whereRan(eng.devices, eng.weights_on), card = (eng.devices || []).filter(dv => dv.type !== "cpu").map(dv => dv.description || dv.name)[0];
  const cardHow = "the card llama.cpp reported" + (eng.kept ? ", kept with this answer" : "");
  const where = ran ? whereWords(ran, x => nm(esc(x), cardHow), x => ms(x, WHERE_HOW + (eng.kept ? ", kept with this answer" : "")))
    : card && nm(esc(card), cardHow);      // an answer kept by icecore 1.0.1 has no sizes
  $("#info").classList.remove("lx-tight");
  const build = eng.probe && eng.probe.llama_build;
  const engine = `<div class="lx-sub lx-eng">${eng.kept ? (build ? `ran in icecore-probe on llama.cpp ${nm(esc(build), "llama.cpp's build number, kept with this answer")}` +
      (eng.devices ? (where ? ", on " + where : ", on the CPU") : "") :
      "kept before icecore wrote down where answers ran") + " · nothing is loaded now"
    : `running in icecore-probe on llama.cpp ${nm(esc(build || ""), "llama.cpp's build number")}` +
      `${where ? ", on " + where : ", on the CPU"}`} · ${nm("this run's picks", "")}` +
    ` <span class="dk-why" data-nonum="label" data-tip="${esc("<b>Did you know?</b><br>How words are fed to the engine changes some picks: read all at once or one at a time, about 1 pick in 5 can differ, because two experts are often almost tied and the card adds numbers up in a different order. Both are real. A replay shows exactly this run's picks.")}">did you know?</span></div>`;
  if (!a || LX.cur < 0) {
    const ask = replay ? `<p>Live is off, so nothing is loaded. Every answer Live wrote on this model is kept with the picks of
      the run that wrote it: pick one below and it plays again on this stack of layers, word by word.` :
      `<p>Ask the model something in the bar at the bottom.`;
    $("#info").innerHTML = `<div><span class="chip" style="color:var(--exp);border-color:var(--exp)">${replay ? "replay" : "live"}</span></div>
      <h2>${replay ? "Replay" : "Live"}: ${mname()}</h2>${replay ? "" : engine}
      ${ask} As ${replay ? "it plays" : "it writes"}, every word climbs this stack of layers and each
      layer lights up the experts its router really picked for it: <span class="lx-key now"></span> this word,
      <span class="lx-key before"></span> earlier words of the answer.</p>
      ${nExp ? `<p class="dim">Hover a layer to see its picks here. Click it to open it, as in Explore.</p>` :
        `<p class="dim">This model has no experts, so there are no picks to show: every word goes through every layer's same
        block. The layers still light up as each word passes them.</p>`}
      ${LX.saved.length ? `<div class="lx-card"><div class="lx-h">Earlier answers on this model</div>
        ${LX.saved.map(x => `<div class="lx-saved"><span data-nonum="label" title="${esc(x.question)}">${esc(x.question)}</span>
          <button class="lx-open" data-id="${esc(x.id)}" data-tip="Play this answer again, word by word, with this run's picks">↻ replay</button></div>`).join("")}
        <div class="lx-sub">Kept in icecore's own folder, with the picks of the run that wrote them.</div></div>` : ""}`;
    $$("#info .lx-open").forEach(b => b.addEventListener("click", () => lxOpenSaved(b.dataset.id)));
    return;
  }
  const s = a.steps[LX.cur], per = lxWoken(LX.cur);
  const il = LX.layer != null && s.experts && s.experts[LX.layer] ? LX.layer
    : expLayers.length ? expLayers[Math.floor(expLayers.length / 2)] : null;
  const how = lxHow();
  let layerHtml = "";
  if (nExp && il != null && s.experts && s.experts[il]) {
    const ex = s.experts[il], wt = s.weights[il] || [];
    const top = Math.max(...wt, 1e-9);
    layerHtml = `<div class="lx-card"><div class="lx-h">Layer <span data-nonum="label">${il}</span>: what its router picked</div>
      <div class="lx-sub">${wk(fmt(ex.length), "experts picked, counted")} of ${rd(fmt(nExp), "the model's expert count")} experts, with how much each one counts</div>
      <table class="lx-bars">${ex.map((e, k) => `<tr><td data-nonum="label">expert ${e}</td>
        <td><div class="bar"><span style="width:${(wt[k] / top * 100).toFixed(1)}%;background:var(--exp)"></span></div></td>
        <td class="n">${ms((wt[k] * 100).toFixed(0) + "%", "this expert's router weight for this word: " + wt[k] + "; " + how)}</td></tr>`).join("")}</table>
      <div class="lx-mini"><div class="lx-h">Layer <span data-nonum="label">${il}</span>'s experts, this answer so far</div>
      <div class="lx-grid" style="grid-template-columns:repeat(${Math.min(32, nExp)}, 1fr)">${Array.from({ length: nExp }, (_, e) => {
        const ks = per[il].get(e) || [], now = ex.includes(e);
        const cls = now ? "now" : ks.length ? "before" : "";
        const words = ks.slice(-6).map(k => "“" + esc(chipText(a.steps[k])) + "”").join(" ");
        return `<i class="${cls}" style="${!now && ks.length ? `opacity:${Math.min(1, 0.35 + 0.15 * ks.length).toFixed(2)}` : ""}"
          data-tip="<b>expert ${e}</b><br>${ks.length ? `woke for ${ks.length} word${ks.length > 1 ? "s" : ""} so far: ${esc(words)}${ks.length > 6 ? " …" : ""}` : "not woken yet in this answer"}"></i>`;
      }).join("")}</div>
      <div class="lx-sub"><span class="lx-key now"></span> this word <span class="lx-key before"></span> earlier words (brighter: more of them) · hover one</div></div></div>`;
  } else if (!nExp) {
    layerHtml = `<div class="lx-card"><div class="lx-sub">This model has no experts: every word goes through every layer's same block,
      so there are no picks to show. The layers light up as the word passes them.</div></div>`;
  }
  // this answer so far
  let woken = 0, best = null;
  per.forEach((m, l) => m.forEach((ks, e) => { woken++; if (!best || ks.length > best[2]) best = [l, e, ks.length]; }));
  const cells = expLayers.length * nExp, shown = LX.cur + 1;
  const rTot = a.steps.filter(x => x.read).length, rShown = a.steps.slice(0, shown).filter(x => x.read).length;
  const d = a.done;
  const stats = `<div class="lx-card"><div class="lx-h">So far</div><div class="kv">
    ${rTot ? `<div>Question read</div><div>${wk(fmt(rShown), "words of the question shown so far, counted")} of ${wk(fmt(rTot), "words the model read: your question and the chat template around it, counted")} words</div>` : ""}
    <div>Answer written</div><div>${wk(fmt(shown - rShown), "words of the answer shown so far, counted")} of ${wk(fmt(a.steps.length - rTot), "words the model has written so far, counted")} words${d ? "" : " (still writing)"}</div>
    ${nExp ? `<div>Experts woken</div><div>${wk(fmt(woken), "different (layer, expert) pairs picked by the words so far, counted")} of
      ${wk(fmt(cells), `${expLayers.length} layers with experts × ${nExp} experts`)} (${wk((woken / cells * 100).toFixed(0) + "%", `${woken} ÷ ${cells}`)})</div>
    <div>Busiest expert</div><div>${best ? `<span data-nonum="label">layer ${best[0]}, expert ${best[1]}</span>: ${wk(fmt(best[2]), "words that picked it, counted")} of ${wk(fmt(shown), "words so far")} words` : ""}</div>` : ""}
    ${d && d.read && d.read.tokens ? `<div>Reading speed</div><div>${ms(d.read.tok_s.toFixed(0) + " tokens/s", `icecore-probe's own timing for this question: ${d.read.tokens} tokens read in one go in ${(d.read.decode_ms / 1000).toFixed(2)} s of llama_decode, with Live on`)}</div>` : ""}
    ${d ? `<div>Writing speed</div><div>${ms(d.write.tok_s.toFixed(0) + " tokens/s", `icecore-probe's own timing for this answer: ${d.write.tokens} tokens in ${(d.write.decode_ms / 1000).toFixed(2)} s of llama_decode, with Live on`)}</div>` : ""}
  </div></div>`;
  const next = s.read && !s.next.length ? `<div class="lx-card"><div class="lx-h">Next word</div><div class="lx-sub">Reading the
    question: llama.cpp works out next-word chances only after its last word.</div></div>` :
    `<div class="lx-card"><div class="lx-h">${s.read ? "The answer's first word" : "Next word"}</div><div class="lx-sub">${s.next.slice(0, 4).map((t, k) =>
    `<span data-nonum="label">${esc(nextText(t))}</span> ${ms((t.prob * 100).toFixed(t.prob < 0.01 ? 2 : 0) + "%",
      "the model's own score for this next word, as a chance (softmax over the whole vocabulary), on this PC")}`).join(" · ")}</div>
    <div class="lx-sub"><a href="#/dice" data-tip="The dice tray: how llama.cpp turns these chances into one word, step by step, on this model">How one of them gets picked: the dice tray →</a></div></div>`;
  // the same frame as the other panels (head + body), so fitInfo() shrinks it to fit the screen
  $("#info").innerHTML = `<div class="info-head"><div><span class="chip" style="color:var(--exp);border-color:var(--exp)">${replay ? "replay" : "live"}</span>${s.think ? `<span class="chip">thinking</span>` : ""}${s.read ? `<span class="chip">${s.tpl ? "chat template" : "your question"}</span>` : ""}</div>
    <h2>Right now: “${esc(chipText(s))}”</h2>${engine}</div><div class="info-body"><div class="info-tab">${layerHtml}${next}${stats}</div></div>`;
  fitInfo();
  // a short screen: still too tall at the smallest zoom, so leave out the engine line and the small grid (the plates'
  // green spots and the layer's expert grid page show the same picks)
  const body = $("#info .info-body");
  if (body && body.scrollHeight > body.clientHeight + 1) { $("#info").classList.add("lx-tight"); fitInfo(); }
}

// after every page change: show or hide the dock, and light the new page with the word on screen (the whole model
// lights itself as it draws: lxDecorate)
STOPPERS.push(() => setTimeout(() => {
  lxBar();
  if (CURRENT_ROUTE && CURRENT_ROUTE.view !== "model") lxPaint(false);
}, 0));
