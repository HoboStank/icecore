"use strict";
// Explore, level 1: the whole model as a stack of layer plates, drawn from the file's own block map.
const MIXER_COLOR = { linear: "var(--lin)", attention: "var(--full)", none: "var(--faint)" };
const layerColor = L => L.mixer === "attention" && L.window ? "var(--win)" : MIXER_COLOR[L.mixer];

function partBox(parent, { x, y, w, h = 44, label, sub, subKind, subHow, col, key, selected, href, tip }) {
  const g = S("g", { class: "click", "data-tip": tip || `<b>${esc(label)}</b><br>Click to read about it.` }, parent);
  S("rect", { x, y, width: w, height: h, rx: 9, fill: "var(--bg2)", stroke: col, class: "box hl", "stroke-width": selected ? 3 : 1.5 }, g);
  TL(g, { x: x + 12, y: y + (sub ? 19 : h / 2 + 5), class: "lbl", text: label });
  if (sub) (subKind ? T(g, { x: x + 12, y: y + 35, class: "sub", text: sub }, subKind, subHow) : TL(g, { x: x + 12, y: y + 35, class: "sub", text: sub }));
  g.addEventListener("click", ev => { zoomFrom(ev); go(href || `#/model/${key}`); });
  return g;
}

VIEWS.model = function (route) {
  const sel = route.sel || "model";
  const svg = newView(1320, 900);
  const n = M.layers.length;
  const x0 = 440, w = 360, d = 80, base = 800;
  const step = Math.min(24, 680 / Math.max(n, 1)), thick = clamp(step * 0.42, 3, 9);
  const yOf = il => base - il * step;
  const outY = 100;   // the line from the top layer to the final norm runs at this height
  MODEL_GEOM = { svg, n, x0, w, d, thick, yOf, outY };   // Live mode draws its lights on these plates (live_explore.js)

  TL(svg, { x: 30, y: 40, class: "lbl", "font-size": 22, text: M.name });
  T(svg, { x: 30, y: 62, class: "sub", text: `${M.arch} · ${fmtBytes(M.fileBytes)} · ${n} layers` }, "read",
    `general.architecture, the file's size on disk (${fmt(M.fileBytes)} bytes) and ${M.KN("block_count")}`);
  ["Text goes in bottom-left, climbs every layer,", "and the next token comes out top-right.", "Hover for a note, click any part to look inside."]
    .forEach((t, i) => TL(svg, { x: 30, y: 82 + i * 15, class: "sub", text: t }));

  const emb = M.byName["token_embd.weight"];
  partBox(svg, { x: 30, y: 832, w: 290, label: "Your text", sub: "the words you type", col: "var(--dim)", key: "text", href: "#/model/tokenizer" });
  partBox(svg, { x: 30, y: 772, w: 290, label: "Tokenizer", sub: M.vocab ? `${fmt(M.vocab)}-token vocabulary` : "vocabulary", subKind: "read", subHow: M.vocabHow, col: "var(--dim)", key: "tokenizer", selected: sel === "tokenizer" });
  if (emb) partBox(svg, { x: 30, y: 712, w: 290, label: "Token embedding table", sub: `${emb.shape.map(fmt).join(" × ")} · ${emb.type}`, subKind: "read", subHow: "token_embd.weight in the tensor table", col: "var(--emb)", key: "embed", selected: sel === "embed" });
  for (const y of [832, 772]) S("path", { d: `M175,${y} v-16`, stroke: "var(--dim)", "stroke-width": 2 }, svg);
  S("path", { d: `M320,736 H${x0 - 30} V${yOf(0) + 3} H${x0}`, fill: "none", stroke: "var(--emb)", "stroke-width": 3 }, svg);
  S("path", { d: `M${x0 + w + d / 2},${yOf(n - 1) - d / 2} V${outY} H1060`, fill: "none", stroke: "var(--s0)", "stroke-width": 3 }, svg);

  for (let il = 0; il < n; il++) {
    const L = M.layers[il], y = yOf(il), col = layerColor(L);
    const g = S("g", { class: "plate", "data-il": il, "data-kind": "read", "data-tip": `<b>Layer ${il}</b> · ${layerName(L)}${L.ffn === "experts" ? " + experts" : ""}<br>${fmtBytes(L.bytes)} in ${L.tensors.length} tables (read from the file) · click to open` }, svg);
    S("polygon", { class: "top", points: isoTop(x0, y, w, d), fill: col, "fill-opacity": .32, stroke: col, "stroke-width": 1 }, g);
    S("rect", { x: x0, y, width: w, height: thick, fill: col, "fill-opacity": .75 }, g);
    S("polygon", { points: `${x0 + w},${y} ${x0 + w + d},${y - d / 2} ${x0 + w + d},${y - d / 2 + thick} ${x0 + w},${y + thick}`, fill: col, "fill-opacity": .5 }, g);
    if (step >= 12 || il % 5 === 0 || il === n - 1) S("text", { x: x0 - 8, y: y + thick, class: "tiny", "text-anchor": "end", text: `${il}` }, g);
    if (L.ffn === "experts") S("circle", { class: "exp-dot", cx: x0 + w - 14, cy: y + thick / 2, r: Math.min(4, thick / 2), fill: "var(--exp)" }, g);
    if (L.parts.ngram) S("circle", { cx: x0 + w - 28, cy: y + thick / 2, r: Math.min(4, thick / 2), fill: "var(--ple)" }, g);
    if (L.parts.other) S("circle", { cx: x0 + w - 42, cy: y + thick / 2, r: Math.min(4, thick / 2), fill: "#8899aa" }, g);
    g.addEventListener("click", ev => { zoomFrom(ev); go(`#/layer/${il}`); });
  }

  // output chain (top right)
  const outT = M.byName["output.weight"];
  const onorm = (M.globals.output_norm || [])[0];
  partBox(svg, { x: 1060, y: 100, w: 240, label: "Final norm", sub: onorm ? `${onorm.type} · ${fmtBytes(onorm.bytes)}` : "not in this file", subKind: onorm ? "read" : undefined, subHow: onorm ? onorm.name + " in the tensor table" : "", col: "var(--s1)", key: "output_norm", selected: sel === "output_norm" });
  partBox(svg, { x: 1060, y: 166, w: 240, label: "Output scorer", sub: outT ? `${outT.shape.map(fmt).join(" × ")} · ${outT.type}` : "reuses the input table", subKind: outT ? "read" : undefined, subHow: "output.weight in the tensor table", col: "var(--out)", key: "output", selected: sel === "output" });
  partBox(svg, { x: 1060, y: 232, w: 240, label: "Next token", sub: "one token is picked", col: "var(--out)", key: "next", selected: sel === "next" });
  for (const y of [144, 210]) S("path", { d: `M1180,${y} v22`, stroke: "var(--dim)", "stroke-width": 2 }, svg);
  if (M.globals.ngram_table) {
    const t = M.globals.ngram_table[0];
    partBox(svg, { x: 1060, y: 690, w: 240, label: "N-gram table", sub: `${fmtBytes(t.bytes)} · ${t.type}`, subKind: "read", subHow: t.name + " in the tensor table", col: "var(--ple)", key: "ngram", href: "#/model/ngram", selected: sel === "ngram" });
  }
  if (M.globals.global_other) partBox(svg, { x: 1060, y: 750, w: 240, label: "Other tables", sub: `${M.globals.global_other.length} not explained yet`, subKind: "read", subHow: "tables outside the layers, counted from the tensor table", col: "#8899aa", key: "global_other", selected: sel === "global_other" });

  // legend: only the kinds this model has
  const lg = S("g", { transform: "translate(30, 150)" }, svg);
  const kinds = [];
  const cnt = f => M.layers.filter(f).length;
  if (cnt(L => L.mixer === "attention" && !L.window)) kinds.push([MIXER_COLOR.attention, cnt(L => L.mixer === "attention" && !L.window), "look-back (attention) layers", "attention"]);
  if (cnt(L => L.mixer === "attention" && L.window)) kinds.push(["var(--win)", cnt(L => L.mixer === "attention" && L.window), "look-back layers with a window", "attention"]);
  if (cnt(L => L.mixer === "linear")) kinds.push([MIXER_COLOR.linear, cnt(L => L.mixer === "linear"), "fast-memory layers", "linear"]);
  if (cnt(L => L.mixer === "none")) kinds.push([MIXER_COLOR.none, cnt(L => L.mixer === "none"), "layers with no token mixer", "other"]);
  if (cnt(L => L.ffn === "experts")) kinds.push(["var(--exp)", cnt(L => L.ffn === "experts"), "layers with experts (green dot)", "experts"]);
  if (cnt(L => L.parts.other)) kinds.push(["#8899aa", cnt(L => L.parts.other), "layers with parts not explained yet (grey dot)", "other"]);
  kinds.forEach(([c, k, t, key], i) => {
    const g = S("g", { class: "click", transform: `translate(0, ${i * 24})` }, lg);
    S("rect", { width: 15, height: 15, rx: 3, fill: c }, g);
    T(g, { x: 24, y: 12.5, class: "sub", style: "font-size:12.5px", text: `${k} ${t}` }, "worked", "layers counted from the tensor names in each layer (see Layer pages)");
    g.addEventListener("click", () => go(`#/model/${key}`));
  });
  if (!M.family) TL(svg, { x: 30, y: 150 + kinds.length * 24 + 16, class: "sub", style: "fill:var(--s2)", text: `"${M.arch}" isn't explained yet: every table is shown, grouped by name.` });
  if (M.info && M.info.demo) TL(svg, { x: 30, y: 880, class: "tiny", style: "fill:var(--s2)", text: "Built-in example (read from the file's header). Start icecore to open your own models." });
  lxDecorate(svg);
  modelInfo(sel);
};

let MODEL_GEOM = null;
function modelInfo(sel) {
  if (sel === "model" && lxLit()) return lxInfo();
  if (sel !== "model") {
    const ts = { embed: [M.byName["token_embd.weight"]], output: [M.byName["output.weight"]], output_norm: M.globals.output_norm || [],
      ngram: M.globals.ngram_table || [], global_other: M.globals.global_other || [], rope: M.globals.rope || [] }[sel] || [];
    return showInfo({ key: sel, tensors: ts.filter(Boolean), buttons: sel === "tokenizer" ? [["Follow one word", "#/follow"]] : sel === "embed" ? [["How it's stored", "#/storage"]] : [] });
  }
  const groups = {};
  for (const t of M.tensors) {
    const m = /^blk\.\d+\.(.+)$/.exec(t.name);
    const key = m ? partOf(m[1]) : (GLOBAL_RULES.find(r => r.re.test(t.name)) || { key: "global_other" }).key;
    const g = groups[key] = groups[key] || { bytes: 0, n: 0, count: 0 };
    g.bytes += t.bytes; g.n += t.n; g.count++;
  }
  const label = k => PART_LABEL[k] || (GLOBAL_RULES.find(r => r.key === k) || { label: "Other tables" }).label;
  const color = k => PART_COLOR[k] || (GLOBAL_RULES.find(r => r.key === k) || { color: "#8899aa" }).color;
  const bars = Object.entries(groups).sort((a, b) => b[1].bytes - a[1].bytes).map(([k, g]) => {
    const pct = g.bytes / M.totalBytes * 100;
    return `<tr><td>${esc(label(k))}</td><td style="width:34%"><div class="bar"><span style="width:${pct.toFixed(1)}%;background:${color(k)}"></span></div></td>
      <td class="n">${wk(fmtBytes(g.bytes), `the sizes of ${g.count} tables added up = ${fmt(g.bytes)} bytes, ${pct.toFixed(1)}% of ${fmt(M.totalBytes)}`)}</td></tr>`;
  }).join("");
  const types = Object.entries(M.typeStats).sort((a, b) => b[1].bytes - a[1].bytes).map(([ty, s]) =>
    `<tr><td><code>${ty}</code></td><td class="n">${wk(fmt(s.count), `tables of type ${ty}, counted`)}</td>
     <td class="n">${wk((s.bytes * 8 / s.n).toFixed(2) + " bits", `${fmt(s.bytes)} bytes × 8 ÷ ${fmt(s.n)} numbers`)}</td>
     <td class="n">${wk(fmtBytes(s.bytes), `sizes of the ${s.count} ${ty} tables added up`)}</td></tr>`).join("");
  const nL = M.layers.length;
  const mix = [["attention", "look-back"], ["linear", "fast-memory"]].map(([k, t]) => [M.layers.filter(L => L.mixer === k).length, t]).filter(x => x[0]);
  showInfo({
    key: "model",
    extra: `${M.family ? `<div class="why" style="border-color:var(--s2)"><b style="color:var(--s2)">${nm(esc(M.family))}.</b> ${nm(FAMILY_NOTES[M.arch])}</div>` :
      `<div class="why" style="border-color:var(--s2)"><b style="color:var(--s2)">Generic view.</b> icecore doesn't explain "${esc(M.arch)}" models yet.
       Every part is grouped by its tables' names, and every table is shown exactly as the file stores it.</div>`}
      <h3>Real numbers from the file</h3>
      <div class="kv">
        <div>File</div><div><code>${esc(M.fileName)}</code>, ${rd(fmtBytes(M.fileBytes), `the file's size on disk: ${fmt(M.fileBytes)} bytes`)}</div>
        <div>Design</div><div>${rkey(M, "general.architecture", x => esc(x))}</div>
        ${M.meta["general.license"] ? `<div>Licence</div><div>${rkey(M, "general.license", x => esc(x))}</div>` : ""}
        <div>Tables</div><div>${wk(fmt(M.tensors.length), "tables listed in the file's tensor table, counted")}</div>
        <div>Stored numbers</div><div>${wk(fmtBig(M.totalParams), "every table's number count added up: " + fmt(M.totalParams))}</div>
        ${M.activeParams ? `<div>Used per token</div><div>≈ ${wk(fmtBig(M.activeParams), activeSumText(M))}</div>` : ""}
        <div>Layers</div><div>${rd(fmt(nL), "header key " + M.KN("block_count"))}${mix.length > 1 ? ": " + mix.map(([k, t]) => wk(fmt(k), `${t} layers counted from each layer's tables`) + " " + t).join(", ") : ""}</div>
        ${M.embd ? `<div>Width</div><div>${rk(M, "embedding_length")} numbers per word</div>` : ""}
        ${M.moe ? `<div>Experts</div><div>${rd(fmt(M.moe.nExpert), "header key " + M.KN("expert_count"))} per layer, ${M.moe.nUsed ? rd(fmt(M.moe.nUsed), "header key " + M.KN("expert_used_count")) : na("the file doesn't say")} used</div>` : ""}
        ${M.vocab ? `<div>Vocabulary</div><div>${rd(fmt(M.vocab), M.vocabHow)} tokens</div>` : ""}
        ${M.ctx ? `<div>Context</div><div>up to ${rk(M, "context_length")} tokens</div>` : ""}
      </div>
      <h3>Where the bytes go</h3><p class="dim" style="font-size:12.5px;margin:2px 0">All tables: ${wk(fmtBytes(M.totalBytes), "every table's size added up: " + fmt(M.totalBytes) + " bytes")}</p><table class="facts">${bars}</table>
      <h3>Storage types</h3><table class="facts"><tr><th>type</th><th class="n">tables</th><th class="n">per number</th><th class="n">total</th></tr>${types}</table>`,
    buttons: [["Open layer 0", "#/layer/0"], ["Follow one word", "#/follow"], ["How it's stored", "#/storage"]],
  });
}
