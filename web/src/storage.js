"use strict";
// How it's stored: one real block from your file, decoded byte by byte by the helper (the same decoders as the
// gguf package; checked to match it exactly), with the formula for every value and its rounding step.

// where each field sits inside one block (bytes), from ggml's block layouts
const LAYOUT = {
  Q4_K: [["d", 0, 2], ["dmin", 2, 4], ["scales", 4, 16], ["qs", 16, 144]],
  Q5_K: [["d", 0, 2], ["dmin", 2, 4], ["scales", 4, 16], ["qh", 16, 48], ["qs", 48, 176]],
  Q6_K: [["ql", 0, 128], ["qh", 128, 192], ["scales", 192, 208], ["d", 208, 210]],
  Q3_K: [["hmask", 0, 32], ["qs", 32, 96], ["scales", 96, 108], ["d", 108, 110]],
  Q2_K: [["scales", 0, 16], ["qs", 16, 80], ["d", 80, 82], ["dmin", 82, 84]],
  Q8_0: [["d", 0, 2], ["qs", 2, 34]], Q4_0: [["d", 0, 2], ["qs", 2, 18]], Q4_1: [["d", 0, 2], ["m", 2, 4], ["qs", 4, 20]],
  Q5_0: [["d", 0, 2], ["qh", 2, 6], ["qs", 6, 22]], Q5_1: [["d", 0, 2], ["m", 2, 4], ["qh", 4, 8], ["qs", 8, 24]],
  MXFP4: [["e", 0, 1], ["qs", 1, 17]],
};
const FIELD_COLOR = { d: "var(--s2)", dmin: "var(--s3)", m: "var(--s3)", e: "var(--s2)", scales: "var(--s1)", qs: "var(--s0)", ql: "var(--s0)",
  qh: "var(--exp)", hmask: "var(--exp)" };
const FIELD_PLAIN = { d: "the block's main scale (a <code>16-bit</code> number)", dmin: "the block's offset scale (<code>16-bit</code>)", m: "the block's offset (<code>16-bit</code>)",
  e: "a shared power-of-two scale", scales: "small scales (and offsets) for each group of numbers, packed in a few bits each",
  qs: "the numbers themselves, squeezed to a few bits each", ql: "the low 4 bits of each number", qh: "one or two extra high bits per number",
  hmask: "one extra high bit per number" };

const STORE = { t: null, i: 0 };
VIEWS.storage = function () {
  const pane = newPane();
  pane.dataset.cols = "0,1";
  const quant = M.tensors.filter(t => LAYOUT[t.type] || ["F16", "BF16", "F32"].includes(t.type));
  const byType = {};
  for (const t of quant) (byType[t.type] = byType[t.type] || []).push(t);
  if (!STORE.t || !M.byName[STORE.t]) {
    const main = Object.entries(M.typeStats).filter(([ty]) => LAYOUT[ty]).sort((a, b) => b[1].bytes - a[1].bytes)[0];
    STORE.t = main ? byType[main[0]][0].name : (quant[0] || M.tensors[0]).name;
    STORE.i = 0;
  }
  const t = M.byName[STORE.t];
  pane.innerHTML = `<h1>How it's stored</h1>
    <p class="lead">A model file doesn't keep each number at full size. It packs them in small blocks that share a scale. Here is one
      real block of <code>${esc(t.name)}</code>, read from your file and decoded byte by byte.</p>
    <div class="card"><div class="row" style="align-items:center;gap:10px">
      <label>Table <select id="sg-t">${Object.entries(byType).map(([ty, ts]) => `<optgroup label="${ty}">${ts.slice(0, 40).map(x =>
        `<option value="${esc(x.name)}"${x.name === t.name ? " selected" : ""}>${esc(x.name)}</option>`).join("")}</optgroup>`).join("")}</select></label>
      <label>Block <input type="number" id="sg-i" value="${STORE.i}" min="0" style="width:110px"></label>
      <button id="sg-prev">‹</button><button id="sg-next">›</button></div>
      <div id="sg-bytes" style="margin-top:10px">${API.online ? `<p class="dim">Reading the block…</p>` : needsHelper("a real block from your file")}</div></div>
    <div class="card" id="sg-dec"><h3>Decoded</h3><p class="dim">…</p></div>`;
  $("#sg-t").onchange = e => { STORE.t = e.target.value; STORE.i = 0; render(); };
  $("#sg-i").onchange = e => { STORE.i = Math.max(0, parseInt(e.target.value, 10) || 0); loadBlock(); };
  $("#sg-prev").onclick = () => { STORE.i = Math.max(0, STORE.i - 1); $("#sg-i").value = STORE.i; loadBlock(); };
  $("#sg-next").onclick = () => { STORE.i++; $("#sg-i").value = STORE.i; loadBlock(); };
  const bits = t.bytes * 8 / t.n;
  showInfo({ key: "model", title: `The ${nm(esc(t.type))} format`, chip: "storage",
    plain: `This table is stored as <b>${nm(esc(t.type))}</b>: ${wk(bits.toFixed(2), `${fmt(t.bytes)} bytes × 8 ÷ ${fmt(t.n)} numbers`)} bits per number
      on average, against ${rd("16", "a 16-bit float: the size most models are trained and shared in")} bits for a plain ${nm("16-bit")} float.
      ${LAYOUT[t.type] ? `Each block holds a few shared scales and then the numbers themselves as small whole numbers ("quants").
      To get a number back: multiply its quant by its group's scale (and subtract an offset where there is one).` : "Plain floats: every number is stored as it is."}`,
    why: `Squeezing is why a big model fits in your memory at all. The price is rounding: every number in a group is rounded to a
      multiple of that group's step, shown on the right.`,
    extra: `<h3>How to read it</h3><p>Coloured bytes on the left are the block's fields: ${(LAYOUT[t.type] || []).map(([f]) =>
      `<span style="color:${FIELD_COLOR[f]}">■</span> <b>${f}</b>: ${FIELD_PLAIN[f]}`).join("; ")}.</p>`,
    tensors: [t] });
  if (API.online) loadBlock();
};

function loadBlock() {
  const t = M.byName[STORE.t];
  API.get(`/api/block?id=${encodeURIComponent(STATE.modelId)}&t=${encodeURIComponent(t.name)}&i=${STORE.i}`).then(b => {
    if (CURRENT_ROUTE.view !== "storage") return;
    const raw = b.raw_hex.match(/../g);
    const lay = LAYOUT[b.type] || [["value", 0, raw.length]];
    const fieldAt = i => (lay.find(([, a, z]) => i >= a && i < z) || ["?"])[0];
    const how = `byte {i} of block ${b.block_index}, at file offset ${fmt(b.file_offset)} + {i}`;
    $("#sg-bytes").innerHTML = `<p class="dim" style="font-size:12.5px;margin:0 0 6px">Block ${rd(fmt(b.block_index), "you picked it")} of
      ${rd(fmt(b.n_blocks), "the table's size ÷ its block size")} · ${rd(fmt(b.bytes_per_block), "ggml's block size for " + b.type)} bytes holding
      ${rd(fmt(b.n_values), "ggml's numbers per block for " + b.type)} numbers · from row ${rd(fmt(b.row), "worked out from the block's position")}
      at file offset ${rd(fmt(b.file_offset), "where the block starts in your file")}</p>
      <div class="bytes">${raw.map((h, i) => `<span style="background:${FIELD_COLOR[fieldAt(i)] || "transparent"};color:#0c1924" data-kind="read"
        data-tip="<b>${fieldAt(i)}</b>: ${how.replace(/\{i\}/g, i)}">${h}</span>`).join(" ")}</div>`;
    const f = b.fields || {};
    const scalar = Object.entries(f).filter(([k, v]) => typeof v === "number");
    const arr = Object.entries(f).filter(([k, v]) => Array.isArray(v) && k !== "quants" && k !== "value_hex" && v.length <= 32);
    const sub = f.sub_block_size || b.values_per_block;
    const step = s => f.scales ? f.d * f.scales[s] : f.d;
    const vals = b.values.map((v, i) => {
      const s = Math.floor(i / sub), q = f.quants ? f.quants[i] : null;
      const sum = q === null ? `stored as ${b.type}, decoded as it is` : f.dmin !== undefined && f.mins ?
        `d ${f.d} × scale ${f.scales[s]} × quant ${q} − dmin ${f.dmin} × min ${f.mins[s]} = ${v}` :
        f.scales ? `d ${f.d} × scale ${f.scales[s]} × quant ${q} = ${v}` : `d ${f.d} × quant ${q} = ${v}`;
      const max = Math.max(...b.values.map(Math.abs)) || 1, a = Math.abs(v) / max;
      return `<i style="background:${v >= 0 ? `rgba(130,200,232,${(0.12 + 0.88 * a).toFixed(3)})` : `rgba(240,143,174,${(0.12 + 0.88 * a).toFixed(3)})`}" data-kind="worked" data-tip="number ${i} (group ${s}): ${esc(sum)}"></i>`;
    }).join("");
    $("#sg-dec").innerHTML = `<h3>Decoded</h3>
      <div class="kv">${scalar.map(([k, v]) => `<div>${esc(k)}</div><div>${rd(String(v), "decoded from the block's bytes")}</div>`).join("")}
      ${arr.map(([k, v]) => `<div>${esc(k)}</div><div class="mono">${rd(v.join(" "), "decoded from the block's bytes")}</div>`).join("")}</div>
      ${f.formula ? `<p class="dim" style="font-size:12.5px">How each number is rebuilt: <code>${esc(f.formula)}</code></p>` : ""}
      <h3 style="margin-top:10px">The ${rd(fmt(b.n_values), "ggml's numbers per block")} numbers it holds <span class="dim" style="text-transform:none;letter-spacing:0">(hover one for its sum)</span></h3>
      <div class="weights" style="grid-template-columns:repeat(32,minmax(0,1fr))">${vals}</div>
      ${f.scales && f.d !== undefined ? `<p style="font-size:12.5px;margin-top:8px">Rounding steps per group (d × scale): ${f.scales.map((s, k) =>
        wk(step(k).toPrecision(3), `d ${f.d} × scale ${s} = ${step(k)}: every number in group ${k} is a whole multiple of this, minus the group's offset`)).join(" ")}</p>` :
        f.d !== undefined ? `<p style="font-size:12.5px;margin-top:8px">Rounding step: ${wk(String(f.d), "d: every number in the block is a whole multiple of it")}</p>` : ""}`;
    fitSoon();
  }).catch(e => { $("#sg-bytes").innerHTML = `<p class="err">${esc(e.message)}</p>`; });
}
