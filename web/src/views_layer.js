"use strict";
// Explore, levels 2-4: one layer, one part of it, one expert. Only the parts this file's layer really has.

function sumWk(ts, what) {
  const b = ts.reduce((a, t) => a + t.bytes, 0);
  return wk(fmtBytes(b), `the sizes of ${what}'s ${ts.length} table${ts.length > 1 ? "s" : ""} added up = ${fmt(b)} bytes`);
}
function layerNav(svg, L, x = 1100, y = 40) {
  const n = M.layers.length;
  const g = S("g", { transform: `translate(${x},${y})` }, svg);
  TL(g, { x: 0, y: 0, class: "sub", text: "Other layers:" });
  const cols = 10, cw = 19;
  M.layers.forEach((K, i) => {
    const cx = (i % cols) * cw, cy = 10 + Math.floor(i / cols) * cw;
    const b = S("g", { class: "click", "data-kind": "read", "data-tip": `Layer ${i}: ${layerName(K)}` }, g);
    S("rect", { x: cx, y: cy, width: cw - 3, height: cw - 3, rx: 3, fill: layerColor(K), "fill-opacity": i === L.il ? 1 : .35, stroke: i === L.il ? "#fff" : "none" }, b);
    if (n <= 64) S("text", { x: cx + (cw - 3) / 2, y: cy + 11.5, class: "tiny", "text-anchor": "middle", style: "font-size:8px;fill:#0c1924;font-weight:700", text: i }, b);
    b.addEventListener("click", () => go(`#/layer/${i}`));
  });
}

VIEWS.layer = function (route) {
  const L = M.layers[route.il];
  const svg = newView(1320, 900);
  TL(svg, { x: 30, y: 40, class: "lbl", "font-size": 22, text: `Inside layer ${L.il}` });
  T(svg, { x: 30, y: 62, class: "sub", text: `${layerName(L)} · ${L.tensors.length} tables · ${fmtBytes(L.bytes)}` }, "worked",
    `this layer's tables (names starting blk.${L.il}.) counted and their sizes added up = ${fmt(L.bytes)} bytes`);
  TL(svg, { x: 30, y: 80, class: "sub", text: "The word comes in at the bottom and leaves at the top. Click a part." });
  layerNav(svg, L);
  // the parts in the order a word meets them, bottom to top
  const order = L.partKeys.filter(k => k !== "norm");
  const hasNorm = !!L.parts.norm;
  const boxes = [];
  if (hasNorm) boxes.push("norm");
  order.forEach(k => boxes.push(k));
  const x = 420, w = 480, gap = 22;
  const h = Math.min(92, (700 - gap * boxes.length) / Math.max(boxes.length, 1));
  let y = 830;
  S("path", { d: `M${x + w / 2},870 V${830 - boxes.length * (h + gap) + gap - 10}`, stroke: "var(--s0)", "stroke-width": 3, class: "flow", fill: "none" }, svg);
  TL(svg, { x: x + w / 2 + 10, y: 868, class: "tiny", text: "in: the word's numbers from the layer below" });
  boxes.forEach(k => {
    y -= h;
    const ts = L.parts[k];
    const col = PART_COLOR[k];
    const g = S("g", { class: "click", "data-tip": `<b>${PART_LABEL[k]}</b><br>${ts.length} tables · click to open` }, svg);
    S("rect", { x, y, width: w, height: h, rx: 12, fill: "var(--bg2)", stroke: col, "stroke-width": 2, class: "box hl" }, g);
    TL(g, { x: x + 16, y: y + 26, class: "lbl", style: "font-size:16px", text: PART_LABEL[k] });
    T(g, { x: x + 16, y: y + 46, class: "sub", text: `${ts.length} table${ts.length > 1 ? "s" : ""} · ${fmtBytes(ts.reduce((a, t) => a + t.bytes, 0))}` }, "worked",
      `this part's tables counted and their sizes added up`);
    if (h > 60) TL(g, { x: x + 16, y: y + 64, class: "tiny", text: ts.slice(0, 4).map(t => tensorShort(t.name)).join(" · ") + (ts.length > 4 ? " …" : "") });
    // share of the layer as a bar on the right
    const share = ts.reduce((a, t) => a + t.bytes, 0) / L.bytes;
    S("rect", { x: x + w + 20, y: y + h / 2 - 6, width: Math.max(2, 260 * share), height: 12, rx: 3, fill: col, opacity: .8 }, g);
    T(g, { x: x + w + 28 + 260 * share, y: y + h / 2 + 4, class: "tiny", text: `${(share * 100).toFixed(1)}%` }, "worked", `this part's bytes ÷ the layer's ${fmt(L.bytes)} bytes`);
    g.addEventListener("click", ev => { zoomFrom(ev); go(`#/layer/${L.il}/part/${k}`); });
    y -= gap;
  });
  TL(svg, { x: x + w / 2 + 10, y: y + gap - 14, class: "tiny", text: "out: to the next layer" });
  TL(svg, { x: x + w + 20, y: 830 - boxes.length * (h + gap) + gap - 22, class: "tiny", text: "share of this layer's bytes" });
  showInfo({ key: "layer", L, tensors: L.tensors,
    buttons: [L.il > 0 ? ["← Layer " + (L.il - 1), `#/layer/${L.il - 1}`] : null, L.il < M.layers.length - 1 ? ["Layer " + (L.il + 1) + " →", `#/layer/${L.il + 1}`] : null,
      ["Whole model", "#/model"]].filter(Boolean) });
};

VIEWS.part = function (route) {
  const L = M.layers[route.il], key = route.part, ts = L.parts[key] || [];
  if (key === "experts" && M.moe) return expertsGrid(route, L, ts);
  const pane = newPane();
  pane.innerHTML = `<h1>${esc(PART_LABEL[key] || key)} <span class="dim">in layer ${rd(L.il, "tensor names blk." + L.il + ".*")}</span></h1>
    <p class="lead">${ts.length ? `The real tables of this part, drawn to scale: each bar's length is its share of the part's ${sumWk(ts, "this part")}.` : "This layer has no such part."}</p>
    <div class="card">${ts.map(t => {
      const share = t.bytes / ts.reduce((a, x) => a + x.bytes, 0);
      return `<div style="margin:8px 0" data-kind="read" data-tip="<b>${esc(t.name)}</b><br>read from the tensor table">
        <div style="display:flex;justify-content:space-between;font-size:13px"><code>${esc(tensorShort(t.name))}</code>
        <span class="dim">${t.shape.map(fmt).join(" × ")} · ${t.type} · ${fmtBytes(t.bytes)}</span></div>
        <div class="bar" style="height:14px"><span style="width:${(share * 100).toFixed(2)}%;background:${PART_COLOR[key] || "#8899aa"}"></span></div></div>`;
    }).join("")}</div>
    ${neuronLinks(L, key)}`;
  showInfo({ key, L, tensors: ts, buttons: [["Back to layer " + L.il, `#/layer/${L.il}`]] });
};

// the neurons of a dense feed-forward network or the shared expert: a strip to pick one from
function neuronLinks(L, key) {
  const gate = L.parts[key] && L.parts[key].find(t => /ffn_(gate|up)(_shexp)?\.weight$/.test(t.name));
  if (!gate || !["ffn", "shared"].includes(key)) return "";
  const nN = gate.shape[1];
  const pick = [0, 1, 2, Math.floor(nN / 4), Math.floor(nN / 2), nN - 1];
  return `<div class="card"><h3>Open one neuron</h3><p class="dim" style="font-size:13px">This part has
    ${rd(fmt(nN), gate.name + ": the second number of its shape")} neurons. Each one is a row of the gate and up tables and a column of
    the down table.</p><div class="btns">${pick.map(k => `<a class="btn" href="#/layer/${L.il}/neuron/${key}/${k}" data-kind="read" data-tip="neuron ${k} of ${nN}">Neuron ${k}</a>`).join("")}</div></div>`;
}

function expertsGrid(route, L, ts) {
  const nE = M.moe.nExpert;
  const svg = newView(1320, 900);
  TL(svg, { x: 30, y: 40, class: "lbl", "font-size": 22, text: `The experts of layer ${L.il}` });
  T(svg, { x: 30, y: 62, class: "sub", text: `${nE} experts in ${ts.length} tables · ${fmtBytes(ts.reduce((a, t) => a + t.bytes, 0))}` }, "worked",
    `${M.KN("expert_count")} read from the header; the expert tables' sizes added up`);
  TL(svg, { x: 30, y: 80, class: "sub", text: lxLit() ? "Every square is one expert. Hover one: which words of the answer woke it. Click to open it."
    : "Every square is one expert. Click one to open it. Follow one word or Live shows which ones really wake up." });
  const cols = Math.ceil(Math.sqrt(nE * 1.6)), rows = Math.ceil(nE / cols);
  const cell = Math.min(60, 1000 / cols, 760 / rows);
  const x0 = 60, y0 = 110;
  for (let e = 0; e < nE; e++) {
    const cx = x0 + (e % cols) * cell, cy = y0 + Math.floor(e / cols) * cell;
    const g = S("g", { class: "click", "data-kind": "read", "data-e": e, "data-tip": `Expert ${e} of layer ${L.il}: click to open` }, svg);
    S("rect", { x: cx, y: cy, width: cell - 3, height: cell - 3, rx: 4, fill: "var(--exp)", "fill-opacity": .28, stroke: "var(--exp)", "stroke-opacity": .6, class: "hl xcell" }, g);
    if (cell >= 24) S("text", { x: cx + (cell - 3) / 2, y: cy + cell / 2 + 3, class: "tiny", "text-anchor": "middle", text: e }, g);
    g.addEventListener("click", ev => { zoomFrom(ev); go(`#/layer/${L.il}/expert/${e}`); });
  }
  showInfo({ key: "experts", L, tensors: [...ts, ...(L.parts.router || []), ...(L.parts.shared || [])],
    buttons: [["The router", `#/layer/${L.il}/part/router`], L.parts.shared ? ["The shared expert", `#/layer/${L.il}/part/shared`] : null, ["Back to layer " + L.il, `#/layer/${L.il}`]].filter(Boolean) });
}

VIEWS.expert = function (route) {
  const L = M.layers[route.il], e = route.expert;
  const ts = (L.parts.experts || []);
  const pane = newPane();
  const gate = ts.find(t => /gate_exps|gate_up_exps/.test(t.name)) || ts[0];
  const nN = gate ? gate.shape[1] : 0;
  pane.innerHTML = `<h1>Expert ${rd(e, "a position in the expert tables")} <span class="dim">of layer ${rd(L.il, "tensor names blk." + L.il + ".*")}</span></h1>
    <p class="lead">Its own slice of each expert table. The tables hold all ${rd(fmt(M.moe.nExpert), "header key " + M.KN("expert_count"))} experts side by side;
      this one is slice ${rd(e, "position in the tables' last dimension")}.</p>
    <div class="card"><table class="facts"><tr><th>table</th><th class="n">this expert's slice</th><th class="n">type</th><th class="n">slice size</th></tr>
    ${ts.map(t => `<tr><td><code>${esc(tensorShort(t.name))}</code></td><td class="n">${rd(t.shape.slice(0, 2).map(fmt).join(" × "), t.name + ": the first two numbers of its shape")}</td>
      <td class="n">${rd(t.type, t.name + " in the tensor table")}</td><td class="n">${wk(fmtBytes(t.bytes / t.shape[2]), `${fmt(t.bytes)} bytes ÷ ${t.shape[2]} experts`)}</td></tr>`).join("")}</table></div>
    <div class="card"><h3>Open one of its neurons</h3><p class="dim" style="font-size:13px">${rd(fmt(nN), gate ? gate.name + ": the second number of its shape" : "")} neurons.</p>
      <div class="btns">${[0, 1, 2, Math.floor(nN / 2), nN - 1].map(k => `<a class="btn" href="#/layer/${L.il}/expert/${e}/neuron/${k}" data-kind="read" data-tip="neuron ${k} of ${nN}">Neuron ${k}</a>`).join("")}</div></div>`;
  showInfo({ key: "expert", L, tensors: ts, buttons: [e > 0 ? ["← Expert " + (e - 1), `#/layer/${L.il}/expert/${e - 1}`] : null,
    e < M.moe.nExpert - 1 ? ["Expert " + (e + 1) + " →", `#/layer/${L.il}/expert/${e + 1}`] : null, ["All experts", `#/layer/${L.il}/part/experts`]].filter(Boolean) });
};
