"use strict";
// Explore, level 5: one neuron, with its real weights decoded from your file by the helper.

function weightStrip(vals, title, how) {
  const max = Math.max(...vals.map(Math.abs)) || 1;
  const cells = vals.map((v, i) => {
    const a = Math.abs(v) / max;
    const col = v >= 0 ? `rgba(130,200,232,${(0.1 + 0.9 * a).toFixed(3)})` : `rgba(240,143,174,${(0.1 + 0.9 * a).toFixed(3)})`;
    return `<i style="background:${col}" data-kind="read" data-tip="number ${i}: ${v}<br>${esc(how)}"></i>`;
  }).join("");
  const mean = vals.reduce((a, v) => a + v, 0) / vals.length;
  const rms = Math.sqrt(vals.reduce((a, v) => a + v * v, 0) / vals.length);
  return `<div class="card"><h3>${title}</h3>
    <div class="weights dense" style="grid-template-columns:repeat(${Math.max(16, Math.ceil(vals.length / 8))},minmax(0,1fr))">${cells}</div>
    <p class="dim" style="font-size:12.5px;margin:6px 0 0">${rd(fmt(vals.length), "numbers in this row, decoded from the file")} numbers · largest size
      ${wk(max.toPrecision(4), "the largest |value| of the numbers shown")} · average ${wk(mean.toPrecision(3), "the numbers added up ÷ their count")} ·
      typical size ${wk(rms.toPrecision(4), "square root of the average squared number")} · <span style="color:var(--s0)">blue</span> = positive,
      <span style="color:#f08fae">pink</span> = negative, brighter = bigger.</p></div>`;
}

VIEWS.neuron = function (route) {
  const L = M.layers[route.il], k = route.neuron, kind = route.kind;
  const pane = newPane();
  const ts = (kind === "experts" ? L.parts.experts : L.parts[kind]) || [];
  const find = re => ts.find(t => re.test(t.name));
  const gate = find(/ffn_gate(_exps|_shexp)?\.weight$/), up = find(/ffn_up(_exps|_shexp)?\.weight$/), down = find(/ffn_down(_exps|_shexp)?\.weight$/);
  const where = kind === "experts" ? `expert ${route.expert} of layer ${L.il}` : `the ${PART_LABEL[kind].toLowerCase()} of layer ${L.il}`;
  pane.innerHTML = `<h1>Neuron ${rd(k, "a position in the tables")} <span class="dim">of ${kind === "experts" ? `expert ${rd(route.expert, "a position in the expert tables")} of layer ${rd(L.il, "tensor names blk." + L.il + ".*")}` : `the ${esc(PART_LABEL[kind].toLowerCase())} of layer ${rd(L.il, "tensor names blk." + L.il + ".*")}`}</span></h1>
    <p class="lead">Its real weights, read from your file and decoded from ${gate ? rd(gate.type, gate.name + " in the tensor table") : "its"} storage by the icecore helper.
      Hover a cell for its exact value.</p><div id="nw">${API.online ? `<div class="card dim">Reading the weights from the file…</div>` : needsHelper("this neuron's real weights")}</div>`;
  showInfo({ key: "neuron", L, tensors: [gate, up, down].filter(Boolean),
    buttons: [k > 0 ? ["← Neuron " + (k - 1), neuronHref(route, k - 1)] : null, ["Neuron " + (k + 1) + " →", neuronHref(route, k + 1)],
      kind === "experts" ? ["Back to expert " + route.expert, `#/layer/${L.il}/expert/${route.expert}`] : ["Back to the part", `#/layer/${L.il}/part/${kind}`]].filter(Boolean) });
  if (!API.online || !gate) return;
  const e = kind === "experts" ? route.expert : null;
  const q = (t, extra) => `/api/rows?id=${encodeURIComponent(STATE.modelId)}&t=${encodeURIComponent(t.name)}&${extra}`;
  const rowOf = t => e === null ? `rows=${k}` : `rows=${e * t.shape[1] + k}`;
  Promise.all([API.get(q(gate, rowOf(gate))), up ? API.get(q(up, rowOf(up))) : null,
    down ? API.get(q(down, `column=${k}` + (e === null ? "" : `&expert=${e}`))) : null]).then(([g, u, d]) => {
    if (CURRENT_ROUTE.view !== "neuron") return;
    $("#nw").innerHTML = weightStrip(g.rows[0], `Gate row <code class="dim">${esc(gate.name)}</code>`, `decoded from ${gate.name}, ${gate.type}`) +
      (u ? weightStrip(u.rows[0], `Up row <code class="dim">${esc(up.name)}</code>`, `decoded from ${up.name}, ${up.type}`) : "") +
      (d ? weightStrip(d.column, `Down column <code class="dim">${esc(down.name)}</code>`, `decoded from ${down.name}, ${down.type}`) : "");
    layoutPane(); fitSoon();
  }).catch(err => { $("#nw").innerHTML = `<div class="card err">Couldn't read the weights: ${esc(err.message)}</div>`; });
};
function neuronHref(route, k) {
  return route.kind === "experts" ? `#/layer/${route.il}/expert/${route.expert}/neuron/${k}` : `#/layer/${route.il}/neuron/${route.kind}/${k}`;
}
