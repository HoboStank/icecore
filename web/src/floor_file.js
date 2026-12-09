"use strict";
// Floor 1, the warehouse: the model file itself. Every table (tensor) is a packed box with a label (name, shape,
// storage type) in the file's header, and the boxes sit one after another in the data part of the file.
// Everything here is the file's own header, as the helper reads it (helper/icecore/gguf.py, read_gguf) and sends it
// to the page (helper/icecore/api.py, header_json): sizes and offsets are read; the header's own size, the padding
// between boxes and the bits per number are worked out from them, and say so. No model needs to be loaded.
// Self-contained: registerFloor(1, ...) lets the cutaway building open it as a room at #/floor/1.

const FI = { el: null, sel: null, type: null };
const FI_SRC = {
  reader: "helper/icecore/gguf.py:294 (read_gguf: the header, the metadata and the tensor table)",
  dataStart: "helper/icecore/gguf.py:345-346 (the data starts after the header, padded to the alignment)",
  offsets: "helper/icecore/gguf.py:100-101 (the page gets each table's place in the file: where the data starts + its offset there)",
  align: "helper/icecore/gguf.py:16 (DEFAULT_ALIGNMENT = 32 when the file doesn't set general.alignment)",
  page: "helper/icecore/api.py:22-39 (header_json: the tensor table the page gets: name, shape, type, numbers, bytes, offset)",
};
const FI_ROWS = 28;   // the file drawn as rows of equal bytes, front to back

// the file's parts, worked out from the tensor table: each offset is where the table starts in the file
function fiLayout() {
  const ts = [...M.tensors].sort((a, b) => a.offset - b.offset);
  const head = ts.length ? ts[0].offset : M.fileBytes;  // header + padding: everything before the first table
  const dataEnd = ts.reduce((m, t) => Math.max(m, t.offset + t.bytes), head);
  const packed = ts.reduce((a, t) => a + t.bytes, 0);
  const gaps = dataEnd - head - packed;              // alignment padding between the boxes
  const tail = M.fileBytes - dataEnd;                // anything after the last table (none in a whole file)
  const align = M.meta["general.alignment"];
  return { ts, dataEnd, head, packed, gaps, tail, align };
}

const fiTypes = () => Object.entries(M.typeStats).sort((a, b) => b[1].bytes - a[1].bytes).map(([ty]) => ty);
const fiCol = ty => "fi-c" + Math.min(fiTypes().indexOf(ty), 7);
const fiBits = (bytes, n) => (bytes * 8 / n).toFixed(bytes * 8 / n < 10 ? 2 : 1);

function fileRoom(el) {
  FI.el = el;
  el.classList.add("fi-room");
  if (!M) { el.innerHTML = `<p class="dim">Open a model first.</p>`; return; }
  const lay = fiLayout();
  if (!FI.sel || !M.byName[FI.sel]) FI.sel = [...M.tensors].sort((a, b) => b.bytes - a.bytes)[0].name;
  if (FI.type && !M.typeStats[FI.type]) FI.type = null;
  el.innerHTML = `<h1>The warehouse</h1>
    <p class="lead">Before anything runs, the model is one file. At the front sits a shelf of <b>labels</b>: what the model
      is, and for every table its name, its shape and how it is packed. Behind it, the tables themselves, packed tight one
      after another. Everything below is ${nm(esc(M.fileName))}'s own header, read from the file.</p>
    <div class="card"><div class="fi-h">The file, front to back <span class="dim" data-nonum="label">each row an equal slice of the bytes · hover a box, click to read its label</span></div>
      <div id="fi-map" class="fi-map"></div>
      <div class="fi-key" id="fi-key"></div></div>
    <div class="fi-grid">
      <div><div class="card" id="fi-label"></div><div class="card" id="fi-shelf"></div></div>
      <div class="card" id="fi-pack"></div>
    </div>
    <p class="fi-small">Found in the code: ${Object.values(FI_SRC).map(s => `<code data-nonum="code">${esc(s)}</code>`).join("; ")}</p>`;
  fiMap(lay); fiKey(); fiLabel(lay); fiShelf(lay); fiPack(lay);
}

// the whole file as rows of equal bytes: the label shelf first, then every table where its offset puts it
function fiMap(lay) {
  const W = 1000, rowH = 13, gap = 3, per = M.fileBytes / FI_ROWS;
  const parts = [{ start: 0, end: lay.head, head: true }]
    .concat(lay.ts.map(t => ({ start: t.offset, end: t.offset + t.bytes, t })));
  let svg = "";
  for (const p of parts) {
    const cls = p.head ? "fi-head" : fiCol(p.t.type) + (FI.type && p.t.type !== FI.type ? " fi-dim" : "") + (p.t.name === FI.sel ? " fi-sel" : "");
    const tip = p.head ? `<b>The label shelf</b><br>the header and its padding: ${fmt(lay.head)} bytes (everything before the first table)`
      : `<b>${esc(p.t.name)}</b><br>${esc(p.t.type)} · shape [${p.t.shape.join(", ")}]<br>${fmt(p.t.bytes)} bytes at byte ${fmt(p.t.offset)} of the file`;
    for (let r = Math.floor(p.start / per); r < FI_ROWS && r * per < p.end; r++) {
      const a = Math.max(p.start, r * per), b = Math.min(p.end, (r + 1) * per);
      const x = (a - r * per) / per * W, w = Math.max((b - a) / per * W, 0.6);
      svg += `<rect class="${cls}" x="${x.toFixed(2)}" y="${r * (rowH + gap)}" width="${w.toFixed(2)}" height="${rowH}"
        data-tip="${esc(tip)}"${p.t ? ` data-t="${esc(p.t.name)}"` : ""}></rect>`;
    }
  }
  const box = $("#fi-map", FI.el);
  box.innerHTML = `<svg viewBox="0 0 ${W} ${FI_ROWS * (rowH + gap) - gap}" preserveAspectRatio="none" role="img" aria-label="the file, front to back">${svg}</svg>
    <div class="fi-ends" data-nonum="label"><span>byte 0: the front</span><span>${rd(fGB(M.fileBytes), `the file's size on disk: ${fmt(M.fileBytes)} bytes`)}: the back</span></div>`;
  box.querySelector("svg").onclick = ev => {
    const n = ev.target.dataset && ev.target.dataset.t;
    if (n) { FI.sel = n; fiMap(lay); fiLabel(lay); }
  };
}

function fiKey() {
  const tys = fiTypes();
  $("#fi-key", FI.el).innerHTML = `<span><i class="fi-head"></i>the label shelf (header)</span>` +
    tys.slice(0, 7).map(ty => `<span><i class="${fiCol(ty)}"></i>${nm(esc(ty))}</span>`).join("") +
    (tys.length > 7 ? `<span><i class="fi-c7"></i>the other ${rd(fmt(tys.length - 7), "storage types in the tensor table beyond the seven largest")}</span>` : "");
}

// one box's label, as the header has it
function fiLabel(lay) {
  const t = M.byName[FI.sel], m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
  const part = m ? partOf(m[2]) : null;
  const dims = t.shape.length >= 2 ? `${rd(fmt(t.shape[1]), "ne[1] in the tensor table: the number of rows")} rows of ${rd(fmt(t.shape[0]), "ne[0] in the tensor table: numbers in one row")} numbers` +
    (t.shape.length > 2 ? `, ${t.shape.slice(2).map((d, i) => rd(fmt(d), `ne[${i + 2}] in the tensor table`)).join(" × ")} times` : "")
    : `one row of ${rd(fmt(t.shape[0]), "ne[0] in the tensor table")} numbers`;
  const where = m ? `<a href="#/layer/${m[1]}/part/${part}">layer ${rd(m[1], "the blk.N in the table's name")}, ${esc(PART_LABEL[part] || part)}</a>` : `outside the layers (${esc(t.name.split(".")[0])})`;
  $("#fi-label", FI.el).innerHTML = `<div class="fi-h">The label <span class="dim">click another box to read its label</span></div>
    <div class="fi-name"><code>${esc(t.name)}</code></div>
    <table class="facts fi-facts">
      <tr><td>Packed as</td><td>${nm(esc(t.type))}, ${wk(fiBits(t.bytes, t.n), `bits per number: ${fmt(t.bytes)} bytes × 8 ÷ ${fmt(t.n)} numbers`)} bits a number</td></tr>
      <tr><td>Shape</td><td>${dims}</td></tr>
      <tr><td>Numbers</td><td>${rd(fmt(t.n), "the table's element count: the shape multiplied out")}</td></tr>
      <tr><td>Bytes</td><td>${rd(fmt(t.bytes), "the table's size in the file")}</td></tr>
      <tr><td>Starts at</td><td>byte ${rd(fmt(t.offset), "the table's place in the file: where the data starts + its offset in the tensor table")}</td></tr>
      <tr><td>Belongs to</td><td>${where}</td></tr>
    </table>
    <div class="fi-btns"><button id="fi-unpack" class="primary">Unpack a block of it</button>
      <span class="dim">“How it's stored” decodes one real block of this table, byte by byte.</span></div>`;
  $("#fi-unpack", FI.el).onclick = () => {
    if (typeof STORE !== "undefined") { STORE.t = t.name; STORE.i = 0; }
    location.hash = "#/storage";
  };
}

// the label shelf: what the header itself holds
function fiShelf(lay) {
  const nKeys = Object.keys(M.meta).length;
  $("#fi-shelf", FI.el).innerHTML = `<div class="fi-h">The label shelf <span class="dim">the front of the file</span></div>
    <table class="facts fi-facts">
      <tr><td>Format</td><td>${nm("GGUF")} version ${rd(fmt(M.h.gguf_version), "the version number at the start of the file")}</td></tr>
      <tr><td>Facts about the model</td><td>${rd(fmt(nKeys), "metadata entries in the header (name, architecture, sizes, the tokenizer's word list, the chat template)")} entries</td></tr>
      <tr><td>Table labels</td><td>${rd(fmt(M.tensors.length), "entries in the file's tensor table")}</td></tr>
      <tr><td>Shelf size</td><td>${wk(fmtBytes(lay.head), "where the first table starts: the header, padded to the alignment")}, ${wk((lay.head / M.fileBytes * 100).toFixed(lay.head / M.fileBytes < 0.001 ? 4 : 2) + "%", "shelf size ÷ file size")} of the file</td></tr>
      <tr><td>Boxes line up every</td><td>${lay.align != null ? rd(fmt(lay.align) + " bytes", "general.alignment in the header") : rd("32 bytes", "the GGUF default: the header sets no general.alignment")}</td></tr>
      ${lay.tail ? `<tr><td>After the last box</td><td>${wk(fmtBytes(lay.tail), `file size − where the last table ends (${fmt(lay.dataEnd)})`)}</td></tr>` : ""}
      <tr><td>Padding between boxes</td><td>${wk(fmtBytes(lay.gaps), `where the last table ends (${fmt(lay.dataEnd)}) − where the first starts (${fmt(lay.head)}) − all tables' bytes added up (${fmt(lay.packed)})`)}</td></tr>
    </table>
    <p class="fi-small">The shelf is tiny next to the boxes, but it is everything llama.cpp needs to find each one: it reads the
      labels first, then jumps straight to a table's bytes.</p>`;
}

// how tightly each kind of box is packed
function fiPack(lay) {
  const tys = fiTypes(), total = M.totalBytes;
  const rows = tys.map(ty => {
    const s = M.typeStats[ty];
    return `<tr class="fi-trow${FI.type === ty ? " on" : ""}" data-ty="${esc(ty)}"><td><i class="${fiCol(ty)}"></i>${nm(esc(ty))}</td>
      <td>${rd(fmt(s.count), "tables of this type in the tensor table")}</td>
      <td>${wk(fiBits(s.bytes, s.n), `bits per number: ${fmt(s.bytes)} bytes × 8 ÷ ${fmt(s.n)} numbers`)}</td>
      <td>${wk(fGB(s.bytes), `${fmt(s.bytes)} bytes: the tables of this type added up`)}</td>
      <td><div class="fi-bar"><b class="${fiCol(ty)}" style="width:${(s.bytes / total * 100).toFixed(2)}%"></b></div></td></tr>`;
  }).join("");
  const f32 = M.totalParams * 4;
  $("#fi-pack", FI.el).innerHTML = `<div class="fi-h">Packed tight <span class="dim">click a type to find its boxes</span></div>
    <table class="fi-tab"><thead><tr><th>packed as</th><th>tables</th><th>bits a number</th><th>size</th><th></th></tr></thead><tbody>${rows}</tbody></table>
    <div class="fi-unpacked">
      <div><b>${wk(fGB(f32), `${fmt(M.totalParams)} numbers × 4 bytes (32 bits each)`)}</b><span data-nonum="label">unpacked to 32-bit numbers</span></div>
      <div><b>${wk(fGB(total), `all tables' bytes added up: ${fmt(total)}`)}</b><span>as this file packs them</span></div>
      <div><b>${wk((f32 / total).toFixed(1) + "×", "unpacked size ÷ packed size")}</b><span>smaller packed than unpacked</span></div>
    </div>
    <p class="fi-small">A packed box keeps a few bits per number and a shared scale for each small block; “How it's stored”
      shows one real block. The norms are usually left at full size: they are tiny, and the model is touchy about them.</p>`;
  for (const tr of $("#fi-pack", FI.el).querySelectorAll(".fi-trow")) tr.onclick = () => {
    FI.type = FI.type === tr.dataset.ty ? null : tr.dataset.ty;
    fiPack(lay); fiMap(lay);
  };
}

function fiStop() { FI.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(1, { room: el => fileRoom(el), stop: fiStop, state: "shown" });
}
