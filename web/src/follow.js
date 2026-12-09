"use strict";
// Follow one word: a prompt traced for real through the open model on this PC by icecore-probe (llama.cpp's eval
// callback): the real tokens, each layer's output size, the real router picks, and the real next-word scores.
// Play / step / pause walks one token up the layers. No value here is made up: before a trace, the page shows none.

// a value the trace didn't keep (by default only the last token's values are kept in the last layer)
const notKept = why => `<span class="na" data-kind="na" data-tip="${esc(why)}">not kept by this trace</span>`;
const FL = { trace: null, tok: 0, layer: -1, timer: null, busy: false, prompt: "The capital of France is" };
STOPPERS.push(view => { if (view !== "follow" && FL.timer) { clearInterval(FL.timer); FL.timer = null; } });

// Where a model ran, for this page and for Live. on: the probe's weights_on, read from the loaded tables. Returns the cards
// that hold tables, and, only when some layers' tables are in normal memory, how many bytes are where (else null: the
// word table is always in normal memory, so "every layer on the card" is as full as it gets). null: the probe didn't say.
function whereRan(devices, on) {
  const places = on && on.places;
  if (!places || places.some(p => p.layer_tensors === undefined)) return null;
  const names = new Map((devices || []).map(d => [d.name, d.description || d.name]));
  const cards = places.filter(p => !p.system_memory).map(p => ({ name: names.get(p.name) || p.name, bytes: p.bytes }));
  const ram = places.filter(p => p.system_memory);
  return { cards, ram: cards.length && ram.some(p => p.layer_tensors) ? ram.reduce((a, p) => a + p.bytes, 0) : null };
}
const WHERE_HOW = "the sizes of the model's tables in this place, added up by icecore-probe after llama.cpp loaded them on this PC";
// the same in words. name and size wrap a card's name and an amount (on the page: with their source on hover)
const whereWords = (w, name = x => x, size = x => x) => w.cards.map(c => name(c.name) + (w.ram === null ? "" : ` (${size(fmtBytes(c.bytes))})`)).join(", ") +
  (w.ram === null ? "" : ` and in normal memory (${size(fmtBytes(w.ram))})`);

function traceHow(tr, name = x => x, size = x => x) {
  const devs = tr.system && tr.system.devices || [], w = whereRan(devs, tr.weights_on);
  const dev = w && w.cards.length ? whereWords(w, name, size)
    : devs.filter(d => !w || d.type === "cpu").map(d => name((d.description || d.name).trim())).join(", ") || "CPU";
  return `traced on this PC by icecore-probe ${name(tr.probe ? tr.probe.version : "")} (llama.cpp ${name(tr.probe ? tr.probe.llama_build : "")} eval callback) on ${dev}`;
}
// how many of this layer's tables the plan kept in normal memory (0 without a plan)
function tablesInRam(tr, il) {
  const on = tr.weights_on || {}, ram = new Set((on.places || []).filter(p => p.system_memory).map(p => p.name));
  return Object.entries(on.plan && on.plan.tensors || {}).reduce((n, [place, ts]) => n + (ram.has(place) ? ts.filter(t => t.startsWith(`blk.${il}.`)).length : 0), 0);
}
VIEWS.follow = function () {
  const pane = newPane();
  pane.dataset.cols = "none";
  if (!API.online) {
    pane.innerHTML = `<h1>Follow one word</h1>${needsHelper("a word traced through your model")}`;
    showInfo({ key: "model", title: "Follow one word", chip: "trace", plain: `Type a few words; icecore runs them through the model on your PC and records,
      layer by layer, what really happened: which experts the router picked, how big each layer's output was, and the scores for the next word.`,
      why: "Nothing on this page is drawn from imagination: before a trace, it shows nothing." });
    return;
  }
  pane.innerHTML = `<h1>Follow one word <span class="dim" style="font-size:15px">through ${mname()}</span></h1>
    <div class="row" style="align-items:center;margin-bottom:8px"><input type="text" id="fl-p" value="${esc(FL.prompt)}" style="flex:1">
      <label class="dim" style="font-size:13px;white-space:nowrap"><input type="checkbox" id="fl-chat"> as a chat message</label>
      <button class="primary" id="fl-go">Trace it</button></div>
    <div id="fl-toks" style="margin-bottom:6px"></div>
    <div class="fl-grid"><div class="card fl-tower" id="fl-tower"></div><div class="fl-main"><div class="card" id="fl-now"></div><div class="card" id="fl-next"></div></div></div>`;
  $("#fl-go").onclick = runTrace;
  $("#fl-p").onkeydown = e => { if (e.key === "Enter") runTrace(); };
  drawFollow();
};
function runTrace() {
  if (FL.busy) return;
  FL.prompt = $("#fl-p").value;
  FL.busy = true;
  $("#fl-now").innerHTML = `<p class="dim">Tracing on this PC… (the model is loaded for this run, so big models take a minute)</p>`;
  API.post("/api/trace", { id: STATE.modelId, prompt: FL.prompt, chat: $("#fl-chat").checked, top: 10 }).then(j => pollJob(j)).then(tr => {
    if (!tr.ok) throw new Error(tr.error || "the trace failed");
    FL.trace = tr; FL.tok = tr.tokens.length - 1; FL.layer = -1;
    drawFollow();
  }).catch(e => { if ($("#fl-now")) $("#fl-now").innerHTML = `<p class="err">${esc(e.message)}</p>`; }).finally(() => { FL.busy = false; });
}
function drawFollow() {
  const tr = FL.trace;
  if (!$("#fl-tower")) return;
  if (!tr || tr.model.path && !(STATE.models && JSON.stringify(STATE.models).includes(tr.model.arch))) { /* still show */ }
  if (!tr) {
    $("#fl-tower").innerHTML = `<p class="dim" style="padding:8px">The layers appear here after a trace.</p>`;
    $("#fl-now").innerHTML = `<h3>How it works</h3><p>Press <b>Trace it</b>. icecore runs your words through the model once, on this PC,
      and records what each layer did for every token. Then pick a token and press play to walk it up the layers.</p>`;
    $("#fl-next").innerHTML = "";
    showInfo({ key: "model", title: "Follow one word", chip: "trace", plain: `A real run, recorded layer by layer.`, why: "Before a trace this page shows no numbers at all." });
    return;
  }
  const how = traceHow(tr);
  $("#fl-toks").innerHTML = tr.tokens.map((t, i) => `<span class="tok${i === FL.tok ? " sel" : ""}" data-i="${i}" data-kind="measured"
    data-tip="token ${i}: id ${t.id}<br>the model's own tokenizer, ${esc(how)}"><span>${esc(t.piece).replace(/ /g, "<span class=sp>·</span>") || "∅"}</span><small>${t.id}</small></span>`).join("");
  $$("#fl-toks .tok").forEach(el => el.onclick = () => { FL.tok = +el.dataset.i; FL.layer = -1; drawFollow(); });
  // the tower: one row per layer, bar = this token's layer output size, dots = the experts the router picked
  const n = tr.layers.length, W = 230, rowH = Math.min(18, 560 / n), H = n * rowH + 40;
  const maxN = Math.max(...tr.layers.map(L => L.out_norm[FL.tok] || 0)) || 1;
  let svg = `<svg viewBox="0 0 ${W} ${H}"><text x="0" y="12" class="tiny" data-nonum="label">layer · output size · experts</text>`;
  tr.layers.forEach((L, i) => {
    const y = H - 10 - (i + 1) * rowH, v = L.out_norm[FL.tok], on = i === FL.layer, past = FL.layer >= 0 && i < FL.layer;
    svg += `<g class="click" data-layer="${i}" data-kind="measured" data-tip="layer ${i}: ${v === null ? "not recorded for this token (" + esc(tr.null_means || "the trace kept only the last token here") + ")" : "output size " + v + " (" + esc(tr.layer_out_norm_is) + ")"}<br>${esc(how)}">
      <rect x="0" y="${y}" width="${W}" height="${rowH - 2}" rx="3" fill="${on ? "rgba(130,200,232,.25)" : "transparent"}"/>
      <text x="2" y="${y + rowH - 6}" class="tiny">${i}</text>
      <rect x="22" y="${y + 2}" width="${(110 * (v || 0) / maxN).toFixed(1)}" height="${rowH - 6}" rx="2" fill="${on ? "var(--glow)" : past ? "var(--s0)" : "var(--faint)"}"/>`;
    if (L.router && L.router.experts[FL.tok]) L.router.experts[FL.tok].forEach((e, k) => {
      const w = L.router.weights[FL.tok][k];
      svg += `<rect x="${140 + k * (88 / L.router.experts[FL.tok].length)}" y="${y + 2}" width="${88 / L.router.experts[FL.tok].length - 1.5}" height="${rowH - 6}" rx="1.5" fill="var(--exp)" opacity="${(0.25 + 0.75 * Math.min(1, w * 2)).toFixed(2)}"/>`;
    });
    svg += `</g>`;
  });
  svg += `</svg>`;
  $("#fl-tower").innerHTML = svg + `<div class="btns" style="margin:6px 0 0"><button id="fl-play">${FL.timer ? "Pause" : "Play"}</button><button id="fl-step">Step</button><button id="fl-reset">Reset</button></div>`;
  $$("#fl-tower [data-layer]").forEach(g => g.onclick = () => { FL.layer = +g.dataset.layer; drawFollow(); });
  $("#fl-play").onclick = () => { if (FL.timer) { clearInterval(FL.timer); FL.timer = null; drawFollow(); } else { FL.timer = setInterval(stepLayer, 450); drawFollow(); } };
  $("#fl-step").onclick = stepLayer;
  $("#fl-reset").onclick = () => { FL.layer = -1; drawFollow(); };
  const tok = tr.tokens[FL.tok];
  const Lr = FL.layer >= 0 ? tr.layers[FL.layer] : null, kept = Lr ? tablesInRam(tr, FL.layer) : 0;
  $("#fl-now").innerHTML = Lr ? `<h3>Layer ${ms(FL.layer, "the layer the trace is at")} · token ${ms(esc(JSON.stringify(tok.piece)), "the model's own tokenizer")}</h3>
    <div class="kv"><div>output size</div><div>${Lr.out_norm[FL.tok] === null ? notKept(tr.null_means || "the trace kept only the last token in this layer") : ms(Lr.out_norm[FL.tok].toPrecision(5), tr.layer_out_norm_is + "; " + how)}</div>
    <div>ran on</div><div>${nm(esc(Lr.ran_on || ""), "where llama.cpp worked out this layer's output, recorded by the trace")}${kept ?
      ` · ${ms(kept, "this layer's tables that the fit calculator's plan keeps in normal memory, checked by icecore-probe after loading")} of its tables in normal memory` : ""}</div></div>
    ${Lr.router && !Lr.router.experts[FL.tok] ? `<p>Experts the router picked: ${notKept(tr.null_means || "the trace kept only the last token in this layer")}</p>` : Lr.router ? `<h3 style="margin-top:10px">Experts the router picked</h3><table class="facts"><tr><th>expert</th><th class="n">weight</th></tr>
      ${Lr.router.experts[FL.tok].map((e, k) => `<tr><td><a href="#/layer/${FL.layer}/expert/${e}">${ms(e, "the router's pick, " + how)}</a></td>
      <td class="n">${ms(Lr.router.weights[FL.tok][k].toFixed(4), tr.router_weights_are + "; " + how)}</td></tr>`).join("")}</table>` :
      `<p class="dim">No router in this layer: every word goes through the whole layer.</p>`}` :
    `<h3>Token ${ms(esc(JSON.stringify(tok.piece)), "the model's own tokenizer")}</h3><p>Press <b>Play</b> or <b>Step</b> to walk it up the
      ${ms(fmt(n), "layers the trace recorded")} layers, or click a layer.</p>`;
  const last = FL.tok === tr.tokens.length - 1;
  $("#fl-next").innerHTML = last ? `<h3>What comes next (after the last token)</h3><table class="facts"><tr><th>next token</th><th class="n">score (logit)</th><th class="n">chance</th></tr>
    ${tr.next.top.map(c => `<tr><td><code>${esc(JSON.stringify(c.piece))}</code></td><td class="n">${ms(c.logit.toFixed(3), "the model's raw score; " + how)}</td>
      <td class="n">${ms((c.prob * 100).toFixed(2) + "%", tr.next.probs_are + "; " + how)}</td></tr>`).join("")}</table>` :
    `<p class="dim">The next-word scores belong to the last token: pick it to see them.</p>`;
  const L = M.layers[FL.layer >= 0 ? FL.layer : 0];
  showInfo({ key: Lr ? "layer" : "model", L: Lr ? L : null, title: Lr ? undefined : "Follow one word", chip: "trace",
    plain: Lr ? undefined : `A real run of your words through ${mname()} on this PC. Each layer row shows how big that layer's output was for the
      chosen token and, in layers with experts, which experts the router really picked (brighter = more weight).`,
    why: Lr ? undefined : `Measured, not drawn: <span data-nonum="label">${traceHow(tr, esc, x => ms(x, WHERE_HOW))}</span>.`,
    buttons: Lr ? [["Open layer " + FL.layer, `#/layer/${FL.layer}`]] : [] });
  fitSoon();
}
function stepLayer() {
  if (!FL.trace) return;
  FL.layer++;
  if (FL.layer >= FL.trace.layers.length) { FL.layer = FL.trace.layers.length - 1; if (FL.timer) { clearInterval(FL.timer); FL.timer = null; } }
  drawFollow();
}
