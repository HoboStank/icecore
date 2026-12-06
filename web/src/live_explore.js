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
};
const LX_EXPLORE = new Set(["model", "layer", "part", "expert", "neuron"]);
// on, and running the model this page has open (while the page switches models, the old answer must not be drawn
// on the new model's layers)
const lxOn = () => {
  const st = LX.state;
  if (!(st && st.on && ["ready", "writing"].includes(st.phase))) return false;
  const open = ((STATE.models && STATE.models.models) || []).find(x => x.id === STATE.modelId);
  return !open || !st.model || open.path === st.model.path;
};
const lxHow = () => `the router's own pick, read by icecore-probe from llama.cpp on this PC while the model wrote this word` +
  ` (this run's picks)`;

// ---- the switch ----
function lxBar() {
  const sw = $("#live-switch");
  const on = !!(LX.state && LX.state.on), loading = LX.busy || (LX.state && ["loading", "measuring"].includes(LX.state.phase));
  sw.classList.toggle("on", on || loading);
  sw.classList.toggle("busy", !!loading);
  sw.setAttribute("aria-checked", on ? "true" : "false");
  sw.disabled = !API.online;
  if (!API.online) sw.dataset.tip = "Live needs the icecore helper: start icecore to use it.";
  const dock = $("#dock");
  const show = API.online && (on || loading || LX.err) && CURRENT_ROUTE && LX_EXPLORE.has(CURRENT_ROUTE.view);
  if (dock.hidden === !!show) { dock.hidden = !show; fitSoon(); }
  if (!show) return;
  $("#dk-state").innerHTML = loading ? `<span class="pulse">Loading ${mname()} and measuring its speed on this PC…</span>`
    : LX.err ? `<span class="err">${esc(LX.err)}</span>` : lxSpeeds();
  const writing = LX.ans && !LX.ans.done && !LX.ans.error;
  $("#dk-send").disabled = $("#dk-in").disabled = !lxOn() || !!writing;
  const f = $("#dk-follow"), a = LX.ans;
  f.hidden = !a || !a.steps.length || (!LX.hold && LX.cur >= a.steps.length - 1);
  f.textContent = LX.hold ? "▶ play on" : "catch up ⏭";
  f.dataset.tip = LX.hold ? "Carry on from this word at the normal pace." :
    `Jump to the newest word. The words play at ${LX.pace} a second so you can follow them; the model writes much faster.`;
  f.dataset.nonum = "label";
}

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

async function lxSwitch(on) {
  if (LX.busy || !API.online) return;
  LX.busy = true; LX.err = "";
  lxStop();
  lxBar();
  try {
    if (on) {
      const job = await API.post("/api/live/on", { id: STATE.modelId });
      await pollJob(job, () => API.get("/api/live/state").then(s => { LX.state = s; lxBar(); }).catch(() => {}));
      LX.msgs = []; LX.ans = null; LX.cur = -1;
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
$("#model-switch").addEventListener("change", () => { if (LX.state && LX.state.on) lxSwitch(false); });

async function lxBoot() {
  LX.state = await API.get("/api/live/state").catch(() => null);
  if (LX.state && LX.state.on && LX.state.model) {    // Live was left on: open the model it runs
    const m = ((STATE.models && STATE.models.models) || []).find(x => x.path === LX.state.model.path);
    if (m && m.id !== STATE.modelId) await openModel(m.id);
  }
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
  LX.ans = { id: r.answer, question: q, steps: [], inThink: false, done: null, error: null, firstNext: null };
  LX.cur = -1; LX.hold = false;
  $("#dk-chips").innerHTML = "";
  $("#dk-you").innerHTML = `<b>You:</b> <span data-nonum="label">${esc(q)}</span> <b>Model:</b>`;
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
$("#dk-follow").addEventListener("click", () => {
  if (LX.hold) LX.hold = false;
  else if (LX.ans && LX.ans.steps.length) lxShow(LX.ans.steps.length - 1);
  lxStart(); lxBar();
});

function lxEvent(ev) {
  const a = LX.ans;
  if (ev.event === "step" && ev.phase === "write") {
    const piece = ev.token.piece;
    let think = a.inThink, tag = false;
    if (piece === "<think>") { a.inThink = true; think = true; tag = true; }
    else if (piece === "</think>") { a.inThink = false; think = true; tag = true; }
    a.steps.push({ pos: ev.pos, piece, id: ev.token.id, experts: ev.experts || null, weights: ev.weights || null,
      next: ev.next || [], chosen: ev.chosen, think, tag });
    lxChip(a.steps.length - 1);
  } else if (ev.event === "done") {
    a.done = ev;
    const text = ev.text.includes("</think>") ? ev.text.split("</think>").pop().trim() : ev.text.trim();
    LX.msgs.push({ role: "assistant", content: text });
    API.get("/api/live/state").then(s => { LX.state = s; lxBar(); }).catch(() => {});
  } else if (ev.event === "error") {
    a.error = ev.error;
    LX.msgs.pop();   // the question had no answer: leave it out of the conversation
  }
  lxBar();
}

// a next-word candidate as text: a piece that is only part of a character (piece_hex) can't be shown on its own
const nextText = t => t.piece_hex ? "(part of a character)" : JSON.stringify(t.piece);
function chipText(s) {
  if (s.piece === "<think>") return "(thinking)";
  if (s.piece === "</think>") return "(end of thinking)";
  const t = s.piece.replace(/\n/g, "↵").trim();
  return t || "·";
}
function lxChip(i) {
  const s = LX.ans.steps[i];
  const c = document.createElement("span");
  c.className = "dk-chip" + (s.think ? " think" : "") + (s.tag ? " tag" : "") + (i <= LX.cur ? " seen" : "");
  c.textContent = chipText(s);
  c.dataset.i = i;
  c.dataset.nonum = "label";
  c.dataset.tip = `<b>${esc(JSON.stringify(s.piece))}</b><br>word ${i + 1} the model wrote${s.think ? " (thinking)" : ""}` +
    `<br>click: show this word's picks`;
  c.onclick = () => { LX.hold = true; lxShow(i); lxBar(); };
  $("#dk-chips").appendChild(c);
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
  if (CURRENT_ROUTE && CURRENT_ROUTE.view === "model") {
    lxLights(climb);
    if ((CURRENT_ROUTE.sel || "model") === "model") lxInfo();
  }
  lxBar();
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
  if (!lxOn() || !MODEL_GEOM || MODEL_GEOM.svg !== svg) return;
  svg.classList.add("lx");
  const { x0, d, yOf, n } = MODEL_GEOM;
  S("g", { id: "lx-spots" }, svg);
  const mk = S("g", { id: "lx-mark", "data-nonum": "label" }, svg);
  S("path", { d: `M${x0 - 34},${yOf(0)} l-10,-6 v12 z`, fill: "var(--glow)" }, mk);
  S("text", { id: "lx-word", x: x0 - 50, y: yOf(0) + 4, "text-anchor": "end", class: "lbl", fill: "var(--glow)" }, mk);
  S("g", { id: "lx-next", transform: `translate(${x0 + MODEL_GEOM.w + d + 14}, ${yOf(n - 1) - d / 2 - 8})`, "data-nonum": "label" }, svg);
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
  const nExp = (LX.state.engine && LX.state.engine.model.n_expert) || (M.moe && M.moe.nExpert) || 0;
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
  TL(nx, { x: 0, y: 0, class: "sub", text: "next word, as this word reaches the top:" });
  s.next.slice(0, 3).forEach((t, k) => T(nx, { x: 0, y: 16 + k * 15, class: "sub", style: `fill:${k ? "var(--dim)" : "var(--ink)"}`,
    text: `${nextText(t)} ${(t.prob * 100).toFixed(t.prob < 0.01 ? 2 : 0)}%` }, "measured",
    "the model's own scores for the next word after this one, turned into chances (softmax over the whole vocabulary), on this PC"));
}

function lxPlateTip(il) {
  const L = M.layers[il], a = LX.ans;
  const head = `<b>Layer ${il}</b> · ${layerName(L)}${L.ffn === "experts" ? " + experts" : ""}`;
  if (!a || LX.cur < 0) return `${head}<br>Ask the model something below: this layer lights up with the experts it really picks.`;
  const s = a.steps[LX.cur], ex = s.experts && s.experts[il];
  if (!ex) return `${head}<br>${L.ffn === "experts" ? "no picks read for this word here" : "no experts here: every word goes through the same block"}<br>click to open`;
  const per = lxWoken(LX.cur - 1)[il];
  const again = ex.filter(e => per.has(e));
  return `${head}<br>for “${esc(chipText(s))}” the router picked experts ${ex.join(", ")}` +
    `<br>${again.length} of them also woke for earlier words of this answer<br>hover moves the panel on the right here · click to open`;
}

// ---- the right-hand panel while Live is on ----
function lxInfo() {
  const a = LX.ans, st = LX.state || {};
  const eng = st.engine || {}, em = eng.model || {};
  const nExp = em.n_expert || 0;
  const expLayers = M.layers.filter(L => L.ffn === "experts").map(L => L.il);
  const where = (eng.devices || []).filter(dv => dv.type !== "cpu").map(dv => dv.description || dv.name)[0];
  const engine = `<div class="lx-sub">running in icecore-probe on llama.cpp ${nm(esc((eng.probe && eng.probe.llama_build) || ""), "llama.cpp's build number")}` +
    `${where ? ", on " + nm(esc(where), "the card llama.cpp reported") : ", on the CPU"} · ${nm("this run's picks", "")}` +
    ` <span class="dk-why" data-nonum="label" data-tip="${esc("<b>Did you know?</b><br>How words are fed to the engine changes some picks: read all at once or one at a time, about 1 pick in 5 can differ, because two experts are often almost tied and the card adds numbers up in a different order. Both are real. A replay shows exactly this run's picks.")}">did you know?</span></div>`;
  if (!a || LX.cur < 0) {
    $("#info").innerHTML = `<div><span class="chip" style="color:var(--exp);border-color:var(--exp)">live</span></div>
      <h2>Live: ${mname()}</h2>${engine}
      <p>Ask the model something in the bar at the bottom. As it writes, every word climbs this stack of layers and each
      layer lights up the experts its router really picked for it: <span class="lx-key now"></span> this word,
      <span class="lx-key before"></span> earlier words of the answer.</p>
      ${nExp ? `<p class="dim">Hover a layer to see its picks here. Click it to open it, as in Explore.</p>` :
        `<p class="dim">This model has no experts, so there are no picks to show: every word goes through every layer's same
        block. The layers still light up as each word passes them.</p>`}`;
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
      <div class="lx-h">Layer <span data-nonum="label">${il}</span>'s experts, this answer so far</div>
      <div class="lx-grid" style="grid-template-columns:repeat(${Math.min(32, nExp)}, 1fr)">${Array.from({ length: nExp }, (_, e) => {
        const ks = per[il].get(e) || [], now = ex.includes(e);
        const cls = now ? "now" : ks.length ? "before" : "";
        const words = ks.slice(-6).map(k => "“" + esc(chipText(a.steps[k])) + "”").join(" ");
        return `<i class="${cls}" style="${!now && ks.length ? `opacity:${Math.min(1, 0.35 + 0.15 * ks.length).toFixed(2)}` : ""}"
          data-tip="<b>expert ${e}</b><br>${ks.length ? `woke for ${ks.length} word${ks.length > 1 ? "s" : ""} so far: ${esc(words)}${ks.length > 6 ? " …" : ""}` : "not woken yet in this answer"}"></i>`;
      }).join("")}</div>
      <div class="lx-sub"><span class="lx-key now"></span> this word <span class="lx-key before"></span> earlier words (brighter: more of them) · hover one</div></div>`;
  } else if (!nExp) {
    layerHtml = `<div class="lx-card"><div class="lx-sub">This model has no experts: every word goes through every layer's same block,
      so there are no picks to show. The layers light up as the word passes them.</div></div>`;
  }
  // this answer so far
  let woken = 0, best = null;
  per.forEach((m, l) => m.forEach((ks, e) => { woken++; if (!best || ks.length > best[2]) best = [l, e, ks.length]; }));
  const cells = expLayers.length * nExp, shown = LX.cur + 1;
  const d = a.done;
  const stats = `<div class="lx-card"><div class="lx-h">This answer so far</div><div class="kv">
    <div>Words on screen</div><div>${wk(fmt(shown), "words shown so far, counted")} of ${wk(fmt(a.steps.length), "words the model has written so far, counted")}${d ? "" : " (still writing)"}</div>
    ${nExp ? `<div>Experts woken</div><div>${wk(fmt(woken), "different (layer, expert) pairs picked by the words so far, counted")} of
      ${wk(fmt(cells), `${expLayers.length} layers with experts × ${nExp} experts`)} (${wk((woken / cells * 100).toFixed(0) + "%", `${woken} ÷ ${cells}`)})</div>
    <div>Busiest expert</div><div>${best ? `<span data-nonum="label">layer ${best[0]}, expert ${best[1]}</span>: ${wk(fmt(best[2]), "words that picked it, counted")} of ${wk(fmt(shown), "words so far")} words` : ""}</div>` : ""}
    ${d ? `<div>Writing speed</div><div>${ms(d.write.tok_s.toFixed(0) + " tokens/s", `icecore-probe's own timing for this answer: ${d.write.tokens} tokens in ${(d.write.decode_ms / 1000).toFixed(2)} s of llama_decode, with Live on`)}</div>` : ""}
  </div></div>`;
  const next = `<div class="lx-card"><div class="lx-h">Next word</div><div class="lx-sub">${s.next.slice(0, 4).map((t, k) =>
    `<span data-nonum="label">${esc(nextText(t))}</span> ${ms((t.prob * 100).toFixed(t.prob < 0.01 ? 2 : 0) + "%",
      "the model's own score for this next word, as a chance (softmax over the whole vocabulary), on this PC")}`).join(" · ")}</div></div>`;
  // the same frame as the other panels (head + body), so fitInfo() shrinks it to fit the screen
  $("#info").innerHTML = `<div class="info-head"><div><span class="chip" style="color:var(--exp);border-color:var(--exp)">live</span>${s.think ? `<span class="chip">thinking</span>` : ""}</div>
    <h2>Right now: “${esc(chipText(s))}”</h2>${engine}</div><div class="info-body"><div class="info-tab">${layerHtml}${next}${stats}</div></div>`;
  fitInfo();
}

STOPPERS.push(() => setTimeout(lxBar, 0));   // after every page change: show or hide the dock
