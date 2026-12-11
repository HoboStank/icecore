"use strict";
// Floor 6, the notepad: the KV cache. For every word, each attention layer writes a short note (a key and a value);
// the next word reads the notepad instead of reading the whole chat again. Layers with a running memory (ssm_* tables)
// keep one fixed-size memory instead, and window layers only keep their last few words.
// What is shown:
//   - the size of one note, worked out from the file's own attn_k / attn_v shapes (the columns llama.cpp stores);
//   - the notepad for any number of words, up to Live's context and the file's longest;
//   - after a Live answer, the notepad llama.cpp really holds: icecore-probe's `done` event carries
//     memory {pos_min, pos_max, n_ctx, state_bytes} (probe/icecore-probe.cpp, cmd_live), and the page compares it
//     with the worked-out size; and (the big picture, "look inside", at the end of this file) the notepad itself.
// Self-contained: registerFloor(6, ...) lets the cutaway building open it as a room at #/floor/6.

const KV = {
  el: null,
  words: null,       // the what-if slider: words in the chat (null: start from the last answer, else 1,000)
  hover: -1,         // the layer under the mouse
  timer: null,       tab: "what",   // tab: the left side, "what" (worked out from the file) or "look" (read from the running model)
};
// where each fact was found, so every claim on this page can be checked in the code
const KV_SRC = {
  noteType: "probe/icecore-probe.cpp:1895-1904 (cmd_live: llama_context_default_params(), type_k and type_v left as they are)",
  defType: "llama.cpp llama_context_default_params(): type_k = type_v = GGML_TYPE_F16",
  liveCtx: "helper/icecore/live.py:27 (CTX = 8192, passed as -c at live.py:177)",
  swaFull: "probe/icecore-probe.cpp:1900 (swa_full = false: window layers keep only their window, like llama-server)",
  memDone: "probe/icecore-probe.cpp:2451-2460 (llama_memory_seq_pos_min/max and llama_state_seq_get_size after each answer)",
  reuse: "probe/icecore-probe.cpp:1956-1965 and 1641 (the notes a question shares with the last one are kept: reused_tokens)",
  mixer: "web/src/arch.js:83-116 (attention, running memory or none, per layer, from its tables; window layers by llama.cpp's rule)",
};
const KV_NOTE_BYTES = 2;   // F16: two bytes per stored number (see KV_SRC.defType)

// ---- the notepad's shape, from the open model's file ----
function kvShape(M) {
  const per = [];
  let kvWord = 0, kvWordWin = 0;
  const hk = M.K("attention.key_length"), hv = M.K("attention.value_length"), hkv = M.nHeadKV;
  for (const L of M.layers) {
    const row = { il: L.il, mixer: L.mixer, window: L.window || null, windowHow: L.windowHow || "", k: null, v: null, how: "" };
    if (L.mixer === "attention") {
      const tk = M.byName[`blk.${L.il}.attn_k.weight`], tv = M.byName[`blk.${L.il}.attn_v.weight`];
      const nkv = Array.isArray(hkv) ? hkv[L.il] : hkv;
      if (tk) { row.k = tk.shape[1]; row.kHow = `blk.${L.il}.attn_k.weight is ${tk.shape.join(" × ")}: each word's key has ${tk.shape[1]} numbers`; }
      else if (hk && nkv) { row.k = hk * nkv; row.kHow = `${M.KN("attention.key_length")} ${hk} × ${M.KN("attention.head_count_kv")} ${nkv}`; }
      if (tv) { row.v = tv.shape[1]; row.vHow = `blk.${L.il}.attn_v.weight is ${tv.shape.join(" × ")}: each word's value has ${tv.shape[1]} numbers`; }
      else if ((hv || hk) && nkv) { row.v = (hv || hk) * nkv; row.vHow = `${M.KN(hv ? "attention.value_length" : "attention.key_length")} ${hv || hk} × ${M.KN("attention.head_count_kv")} ${nkv}`; }
      if (row.k != null && row.v != null) {
        row.bytes = (row.k + row.v) * KV_NOTE_BYTES;
        if (row.window) kvWordWin += row.bytes; else kvWord += row.bytes;
      }
    }
    per.push(row);
  }
  const attn = per.filter(r => r.mixer === "attention"), full = attn.filter(r => !r.window), win = attn.filter(r => r.window);
  const lin = per.filter(r => r.mixer === "linear");
  const known = attn.every(r => r.bytes != null);
  return { per, attn, full, win, lin, kvWord, kvWordWin, known };
}
const kvB = b => b >= 1024 ** 3 ? (b / 1024 ** 3).toFixed(2) + " GiB" : b >= 1024 ** 2 ? (b / 1024 ** 2).toFixed(1) + " MiB"
  : b >= 1024 ? (b / 1024).toFixed(1) + " KiB" : Math.round(b) + " bytes";
// bytes for n words: full layers keep every word; window layers keep at most their window
function kvBytes(sh, n) {
  let b = sh.kvWord * n;
  for (const r of sh.win) b += r.bytes * Math.min(n, r.window);
  return b;
}
function kvBytesSum(sh, n) {
  const parts = [`${fmt(n)} words × ${fmt(sh.kvWord)} bytes per word in the ${sh.full.length} layers that keep every word`];
  if (sh.win.length) parts.push(`the ${sh.win.length} window layers keep at most their window: ` +
    sh.win.slice(0, 3).map(r => `${fmt(Math.min(n, r.window))} × ${fmt(r.bytes)}`).join(" + ") + (sh.win.length > 3 ? " + …" : ""));
  return parts.join("; ") + ` = ${fmt(kvBytes(sh, n))} bytes. Note size from the file's attn_k / attn_v shapes, ${KV_NOTE_BYTES} bytes per number (${nmPlain("F16")}, ${KV_SRC.defType}).`;
}
const nmPlain = s => s;   // inside tooltips (plain text), names stay as they are

// the last Live answer's notepad, if there is one for this model
function kvLast() {
  const a = typeof LX !== "undefined" && LX.ans;
  const d = a && a.done;
  if (!d || !d.memory) return null;
  return { q: a.question, d, m: d.memory };
}

// ---- the room: one big notepad, three drawers under it, the chat in the right-hand panel ----
// The picture is the notepad the running model holds, one row per word (look inside, at the end of this file). The
// what-if worked out from the file, the measured size and the explanations open in drawers over the picture's lower
// part; the what-if works with Live off. The chat is the Chat tab of the right-hand panel (kcInfo, below).
const ONLY_KV = new URLSearchParams(location.search).get("only") === "kv";   // the notepad in its own window (kvPop)
if (ONLY_KV) { document.body.classList.add("only-kv"); document.title = "icecore: the notepad"; }

function kvRoom(el) {
  KV.el = el;
  el.classList.add("kv-room");
  if (!M) { el.innerHTML = `<p class="dim">Open a model first.</p>`; return; }
  const sh = KV.sh = kvShape(M);
  const last = kvLast();
  if (KV.words == null) KV.words = last ? last.m.pos_max + 1 : Math.min(1000, M.ctx || 1000);
  KV.drawer = null; KV.sig = ""; KV.toolSig = "";
  el.innerHTML = `
    <div class="kv-a">
      <div class="kv-title"><h1>The model's notepad</h1>
        <span class="kv-one">Every row is one word of the chat. The colours are the note the model saved for it.</span>
        <button id="kv-pop" data-tip="The notepad and its toolbar alone, in a window of its own: put it on a second screen and chat here.">⧉ Open in its own window</button></div>
      <div class="kv-tools" id="kv-tools"></div>
      <div class="kv-np" id="kv-np"><canvas id="kv-cv" role="img" aria-label="The notepad: one row per word, one stripe of colour per stored number"></canvas>
        <div class="kv-empty" id="kv-empty" hidden></div></div>
      <div class="kv-hover" id="kv-hover"></div>
      <div class="kv-btns" id="kv-btns"></div>
    </div>`;
  $("#kv-pop", el).onclick = kvPop;
  kpWire($("#kv-np", el));
  if (API.online && !KL.res && !KL.lastTried) klLast();
  kvRefresh(true);
}

// the notepad alone in a new window (on a second screen): the same page, ?only=kv, showing only the picture and its toolbar.
// This window tells it what Live writes and when the notepad was read (BroadcastChannel, same page origin).
function kvPop() {
  const q = new URLSearchParams({ only: "kv" });
  if (STATE.modelId) q.set("model", STATE.modelId);
  const w = window.open(`${location.pathname}?${q}#/floor/6`, "icecore-notepad", "width=1280,height=820");
  if (w) { KVP.peer = true; KVP.sent = ""; }
}
const KVP = { bc: typeof BroadcastChannel === "function" ? new BroadcastChannel("icecore-kv") : null, ans: null, peer: false, sent: "" };
if (KVP.bc) KVP.bc.onmessage = e => {
  const m = e.data || {};
  if (ONLY_KV) {
    if (m.path && !kvOpenPaths().includes(m.path)) return;
    if (m.t === "rows") { KVP.ans = m.ans; kvRefresh(); }
    if (m.t === "read") klLast();
  } else if (m.t === "hello") { KVP.peer = true; KVP.sent = ""; }
};
if (ONLY_KV) {
  if (KVP.bc) KVP.bc.postMessage({ t: "hello" });
  window.addEventListener("hashchange", () => { if (location.hash !== "#/floor/6") location.replace("#/floor/6"); });
}

// every 300 ms: when Live's answer has ended, read the notepad (once per answer); tell a notepad window what Live
// writes; draw again what changed
setInterval(kvTick, 300);
function kvTick() {
  const shown = !!(KV.el && document.body.contains(KV.el));
  if (!shown && !(KVP.peer && !ONLY_KV)) return;
  if (!ONLY_KV && typeof LX !== "undefined") {
    const a = LX.ans;
    if (a && a.es && a.done && API.online && lxOn() && !KL.busy && KL.tried !== a && !(KL.res && KL.res.after && KL.res.after.id === a.id)) {
      KL.tried = a;
      klRead();
    }
    if (KVP.peer && KVP.bc) {
      const l = kvLiveAns(), sig = l ? `${l.id} ${l.steps.length} ${l.writing} ${l.steps.filter(s => s.kind === "you").length}` : "none";
      if (sig !== KVP.sent) { KVP.sent = sig; KVP.bc.postMessage({ t: "rows", path: lxOpenPath(), ans: l }); }
    }
  }
  if (shown) kvRefresh();
}

// draw again what changed: the toolbar, the picture, the line under it, the buttons, the chat
function kvRefresh(force) {
  if (!KV.el || !document.body.contains(KV.el)) return;
  const l = kvLiveAns(), rows = kvRows();
  const sig = [rows.length, rows.filter(r => r.pending).length, l && l.writing, l && l.id, KL.res && KL.res.read_at, KL.busy, KL.err,
    API.online && typeof lxOn === "function" && lxOn(), KL.il, KP.what, KP.upto, KL.img.size, typeof LX !== "undefined" && LX.busy].join("|");
  if (force || sig !== KV.sig) {
    KV.sig = sig;
    kvTools(); kvBtns(); kpPaint(); kvSay();
  }
  if (typeof kcDraw === "function") kcDraw();
}

// ---- the toolbar: keys or values, the layers, the colour scale, watch it fill ----
function kvLayerKinds() {
  const by = klOpen() ? klBy() : null;
  return M.layers.map(L => {
    const r = KV.sh.per[L.il];
    let k;
    if (by) { const ps = by.get(L.il) || []; k = ps.some(p => p.group === "notes") ? "n" : ps.some(p => p.group === "summary") ? "s" : "x"; }
    else k = r.mixer === "attention" ? "n" : r.mixer === "linear" ? "s" : "x";
    return { il: L.il, k, window: r.window };
  });
}
function kvTools() {
  const box = KV.el && $("#kv-tools", KV.el);
  if (!box) return;
  const kinds = kvLayerKinds(), notes = kinds.filter(x => x.k === "n");
  // the layer at first: the middle one of those that keep every word (the first layers' notes are often nearly all dark)
  const full = notes.filter(x => !x.window).length ? notes.filter(x => !x.window) : notes;
  if (KL.il == null || !notes.some(x => x.il === KL.il)) KL.il = full.length ? full[Math.floor(full.length / 2)].il : null;
  const p = kpPart(), pic = p && KL.img.get(p.i), live = kvLiveAns();
  const m = p ? Math.max(Math.abs(p.min), Math.abs(p.max)) : 0;
  const can = !!(klOpen() && !(live && live.writing && kvRows().some(r => r.pending)));
  const sig = [kinds.map(x => x.k).join(""), KL.il, KP.what, !!pic, can, KP.upto != null, p && p.i].join("|");
  if (sig === KV.toolSig) return;
  KV.toolSig = sig;
  const tip = x => x.k === "n" ? (x.window ? `<b>Layer ${x.il}: keeps a note for each of its last ${fmt(x.window)} words</b><br>a window layer: older notes are dropped` : `<b>Layer ${x.il}: keeps a note for every word</b>`) + "<br>click to show its notes"
    : x.k === "s" ? `<b>Layer ${x.il}: keeps a running summary</b><br>one block of fixed size, rewritten at every word: no notes to show here`
      : `<b>Layer ${x.il}</b><br>keeps nothing between words`;
  box.innerHTML = `<div class="kv-seg" role="group" aria-label="Keys or values">
      <button data-w="key" class="${KP.what === "key" ? "on" : ""}" aria-pressed="${KP.what === "key"}" data-tip="The key: what each word is about">Keys</button><button data-w="value" class="${KP.what === "value" ? "on" : ""}" aria-pressed="${KP.what === "value"}" data-tip="The value: what each word says">Values</button></div>
    <span class="kv-ll" data-nonum="label">${KL.il != null ? "Layer " + KL.il : "No layer keeps notes"}</span>
    <span class="kv-lay" aria-label="the model's layers">${kinds.map(x => `<i class="${x.k}${x.window ? " w" : ""}${x.il === KL.il ? " on" : ""}" data-il="${x.il}" data-tip="${esc(tip(x))}" data-nonum="label"${x.k === "n" ? ` role="button" tabindex="0" aria-label="layer ${x.il}"` : ""}></i>`).join("")}</span>
    ${pic ? `<span class="kv-scale"><i class="neg"></i>${ms("−" + (+m.toPrecision(4)), `the largest size stored in this part, ${fmt(p.rows * p.cols)} ${p.type} numbers: ` + KL_SRC.read)}
      <i class="zero"></i><i class="pos"></i>${ms("+" + (+m.toPrecision(4)), "the same, above zero")}</span>` : ""}
    <span class="kv-g"></span>
    <button id="kv-fill" class="${KP.upto != null ? "on" : ""}"${can || KP.upto != null ? "" : " disabled"} data-tip="${esc(can || KP.upto != null ? "Replay: the last answer's rows appear again one by one, in the order its words were written, with the notes read after the answer"
      : "Needs a notepad that has been read: ask the model something in the Chat, and wait until the answer ends")}">${KP.upto != null ? "■ Stop the replay" : "▶ Watch it fill"}</button>`;
  $$("[data-w]", box).forEach(b => b.onclick = () => { KP.what = b.dataset.w; kvRefresh(true); });
  $$(".kv-lay i.n", box).forEach(c => {
    c.onclick = () => { KL.il = +c.dataset.il; kvRefresh(true); };
    c.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); c.onclick(); } };
  });
  $("#kv-fill", box).onclick = kvFill;
}

// ---- the three buttons under the picture, and their drawers ----
function kvBtns() {
  const box = KV.el && $("#kv-btns", KV.el);
  if (!box) return;
  const read = klOpen() ? KL.res.kv : null, notes = read && read.sections.find(s => s.kind === "kv");
  const ok = read && read.check ? klCheckOk(read.check) : null;
  const real = !read ? "Is it real?" : !read.check ? "Not checked · Is it real?" : ok ? "✓ Checked · Is it real?" : "✗ The check failed · Is it real?";
  box.innerHTML = `<button data-d="size" class="${KV.drawer === "size" ? "on" : ""}">${notes ? `<b>${ms(fmt(notes.cells), "cells in the notepad: " + KL_SRC.read)}</b> words · ` : ""}How big is it?</button>
    <button data-d="real" class="${KV.drawer === "real" ? "on" : ""}${ok === false ? " bad" : ""}" data-nonum="label">${real}</button>
    <button data-d="how" class="${KV.drawer === "how" ? "on" : ""}">How does it work?</button>`;
  $$("[data-d]", box).forEach(b => b.onclick = () => kvDrawer(KV.drawer === b.dataset.d ? null : b.dataset.d));
}
// the drawer lies over the picture, from its bottom up; when the screen is short it may cover the toolbar too
function kvDrawer(which) {
  const host = KV.el && $(".kv-a", KV.el);
  if (!host) return;
  const old = $("#kv-drawer", host);
  if (old) old.remove();
  KV.drawer = which;
  kvBtns();
  if (!which) return;
  const d = document.createElement("div");
  d.className = "kv-drawer"; d.id = "kv-drawer"; d.dataset.d = which;
  d.innerHTML = `<button class="kv-x" aria-label="Close" data-tip="Close (or click the button again)">✕</button><div class="kv-din">${
    which === "size" ? kvDrawSize() : which === "real" ? kvDrawReal() : kvDrawHow()}</div>`;
  host.appendChild(d);
  $(".kv-x", d).onclick = () => kvDrawer(null);
  $$(".kv-dtabs button", d).forEach(b => b.onclick = () => { KV.dtab = b.dataset.t; kvFitDrawer(); });
  const sh = KV.sh;
  if (which === "size") {
    const w = $("#kv-w", d);
    w.oninput = () => { KV.words = +w.value; kvDraw(sh); kvFitDrawer(); };
    kvDraw(sh); kvNote(sh); kvLive(sh);
  }
  if (which === "how") kvKinds(sh);
  kvFitDrawer();
}
// the drawer covers the lower part of the picture, at most all of it: what is inside shrinks to fit (never below 60%)
function kvFitDrawer() {
  const np = KV.el && $("#kv-np", KV.el), tools = KV.el && $("#kv-tools", KV.el), d = KV.el && $("#kv-drawer", KV.el), inner = d && $(".kv-din", d);
  if (!inner || !np) return;
  const a = d.parentElement.getBoundingClientRect(), b = np.getBoundingClientRect(), t = tools ? tools.getBoundingClientRect().top : b.top;
  d.style.bottom = Math.max(0, a.bottom - b.bottom + 1) + "px";
  d.style.left = (b.left - a.left + 1) + "px"; d.style.right = Math.max(0, a.right - b.right + 1) + "px";
  d.style.maxHeight = Math.max(80, b.bottom - t - 1) + "px";
  let z = 1;
  inner.style.zoom = 1;
  // too short for the size drawer at full size: two steps (the what-if, then its size and one note) keep the text full size
  d.classList.remove("kv-tabbed");
  if (d.dataset.d === "size" && d.scrollHeight > d.clientHeight + 1) {
    d.classList.add("kv-tabbed");
    d.dataset.t = KV.dtab || "1";
    $$(".kv-dtabs button", d).forEach(b => b.classList.toggle("on", b.dataset.t === d.dataset.t));
  }
  for (let k = 0; k < 6 && z > 0.6; k++) {
    if (d.scrollHeight <= d.clientHeight + 1) break;
    z = Math.max(0.6, z * d.clientHeight / d.scrollHeight - 0.01);
    inner.style.zoom = z;
  }
}
function kvDrawSize() {
  const maxW = Math.max(8192, M.ctx || 0);   // Live's context (KV_SRC.liveCtx) or the file's longest
  const read = klOpen() ? KL.res : null, notes = read && read.kv.sections.find(s => s.kind === "kv");
  return `<div class="kv-dtabs"><button data-t="1">The what-if</button><button data-t="2">Its size and one note</button></div>
  <div class="kv-dcols">
    <div class="kv-c1"><div class="dt-h">What-if: worked out from the file <span class="dim">each row a layer, each column a stretch of words</span></div>
      <div class="kv-dial"><label for="kv-w"><b>words in the chat</b></label>
        <input type="range" id="kv-w" min="1" max="${maxW}" step="1" value="${KV.words}" aria-label="words in the chat">
        <output id="kv-wo" data-nonum="label"></output></div>
      <div class="kv-marks" id="kv-marks"></div>
      <div id="kv-pad" class="kv-pad"></div>
      <div class="kv-key" data-nonum="label">${[["reused", "kept from the last question"], ["new", "read this time"], ["wrote", "written in the answer"],
        ["note", "notes (what-if)"], ["free", "free"], ["run", "running memory, one size"]].map(([c, t]) => `<span><i class="kv-c-${c}"></i>${t}</span>`).join(" ")}</div></div>
    <div><div id="kv-sum"></div><div id="kv-live"></div>
      ${notes ? `<div class="dt-h">Read from the running model</div><p class="kv-small">After “${nm(esc((read.after || {}).question || ""))}”:
        ${ms(fmt(notes.cells), "cells in the notepad: " + KL_SRC.read)} words on the notepad,
        ${ms(kvB(read.kv.bytes), `${fmt(read.kv.bytes)} bytes: ${KL_SRC.read}`)} in all (${esc(read.kv.layout)}).</p>` : ""}</div>
    <div><div id="kv-note"></div></div>
  </div>`;
}
function kvDrawReal() {
  if (!klOpen()) return `<div class="kv-dcols2"><div><div class="dt-h">Is it real?</div>
    <p>Nothing has been read yet. When Live's answer ends, icecore reads the notepad from the running model and icecore-probe checks it
      at once: llama.cpp works out one more word, and its notes must equal the stored ones; the memory is wiped and loaded back, and
      the next-word scores must stay exactly the same; one layer's notes set to zero must change them; and wrong ways of reading
      the bytes must be refused. Then the memory is put back exactly as it was.</p></div>
    <div><div class="dt-h">Where it comes from</div><p class="kv-small">Read with <code>${esc(KL_SRC.read)}</code>.</p></div></div>`;
  const kv = KL.res.kv, p = kpPart(), r = KV.sh.per[KL.il];
  const fromFile = p && r && (p.what === "key" ? r.k : r.v);
  const match = !fromFile ? "" : fromFile === p.cols
    ? `<p class="kv-small"><span class="kl-ok">✓</span> Layer ${nm(String(KL.il))}'s ${p.what === "key" ? "keys" : "values"}: the file's ${p.what === "key" ? "attn_k" : "attn_v"} table makes
      ${rd(fmt(fromFile), "the file's attn_k / attn_v shape")} numbers per word, and the notepad holds ${ms(fmt(p.cols), "numbers per word in the notepad: " + KL_SRC.read)}.</p>`
    : `<p class="kv-small kl-err">Layer ${nm(String(KL.il))}: the notepad holds ${ms(fmt(p.cols), "numbers per word in the notepad: " + KL_SRC.read)} numbers per word,
      the file's table makes ${rd(fmt(fromFile), "the file's attn_k / attn_v shape")}.</p>`;
  return `<div class="kv-dcols2"><div>${klCheck(kv)}</div>
    <div><div class="dt-h">Where it comes from</div>${match}
      <p class="kv-small">Every stripe of colour is one number exactly as llama.cpp stores it (${nm(esc(p ? p.type : "f16"))}); nothing is drawn that wasn't read.
        Read with <code>${esc(KL_SRC.read)}</code>; one part's numbers come from <code>${esc(KL_SRC.rows)}</code>.</p></div></div>`;
}
function kvDrawHow() {
  return `<div class="kv-dcols">
    <div><div class="dt-h">A notepad</div><p class="kv-small">For every word it reads, each attention layer writes a short note: a <b>key</b>
      (what this word is about) and a <b>value</b> (what it says). The next word doesn't read the whole chat again; it reads the
      notepad. That is why the second word comes much faster than the first, and why a long chat costs memory even when nothing is
      being written.</p></div>
    <div><div class="dt-h">This model</div><p class="kv-small">${kvSaid()}</p></div>
    <div id="kv-kinds"></div>
  </div>`;
}
// this model's layers in one plain paragraph: from the notepad read, else from the file
function kvSaid() {
  const sh = KV.sh;
  if (klOpen()) {
    const L = KL.res.kv.layers, lr = (n, how) => rd(fmt(n), how || KL_SRC.layers);
    const said = L.running
      ? `This model has ${lr(L.total)} layers, and they remember in two ways. Only ${lr(L.attention)} keep a notepad:
         one note for every word. The other ${lr(L.running)} keep a <b>running summary</b> instead: one block of fixed size,
         rewritten at every word. It never grows, which is why the notepad stays small on long texts.`
      : sh.win.length ? `This model has ${lr(L.total)} layers. ${lr(sh.full.length, "layers without a look-back window (" + KV_SRC.mixer + ")")} keep a note for every word;
         the other ${lr(sh.win.length, "window layers (" + KV_SRC.mixer + ")")} keep only their last words, and the picture shows exactly the ones still kept.`
      : `This model has ${lr(L.total)} layers, and ${L.attention === L.total ? "every one" : lr(L.attention)} keeps a notepad: one note for every word.`;
    return said + (L.indexer ? ` The notepad layers also keep a small <b>index card</b> for every word (${lr(L.indexer)} layers), which helps them pick the notes to read.` : "");
  }
  const c = (n, how) => wk(fmt(n), how + " (" + KV_SRC.mixer + ")");
  if (!sh.attn.length) return `None of this model's layers keeps a notepad: it has no attention layers, so there are no notes per word.`;
  return `${sh.full.length ? `${c(sh.full.length, "attention layers that look back at every word")} layers keep a note for every word.` : ""}
    ${sh.win.length ? `${c(sh.win.length, "attention layers with a look-back window")} keep only their last words.` : ""}
    ${sh.lin.length ? `${c(sh.lin.length, "layers with ssm_* tables and no attention")} keep a <b>running summary</b> instead: one block of fixed size that never grows.` : ""}
    The picture fills in once Live has answered and the notepad is read.`;
}

// ---- the line under the picture: what the mouse is on, else what is happening ----
function kvSay() {
  const out = KV.el && $("#kv-hover", KV.el);
  if (!out) return;
  const h = KP.hv, rows = KP.rows || [];
  const w = h && rows[h.row];
  if (!w) { out.innerHTML = kvStatus(); return; }
  const word = `<span data-nonum="label">The word <b>“${esc(kvLab(w))}”</b> (position ${w.pos})</span>`;
  if (w.pending) { out.innerHTML = `${word}: not read yet. icecore reads the notepad when the answer ends.`; return; }
  const p = kpPart(), pic = p && KL.img.get(p.i);
  if (!pic) { out.innerHTML = word; return; }
  const sr = pic.row.get(w.pos), r = KV.sh.per[KL.il];
  if (sr == null) {
    out.innerHTML = `${word}: layer ${nm(String(KL.il))} is a window layer; it keeps only its last
      ${r && r.window ? rd(fmt(r.window), r.windowHow || KV_SRC.mixer) : "few"} words, so this word's note is gone.`;
    return;
  }
  const v = pic.vals[sr * p.cols + h.col];
  out.innerHTML = `${word}<span data-nonum="label">, ${p.what} number ${h.col}:</span> stored value
    ${ms(String(v), `stored as ${p.type} by llama.cpp in layer ${KL.il}; ${KL_SRC.rows}`)}`;
}
function kvStatus() {
  const live = kvLiveAns(), rows = KP.rows || [], read = klOpen() ? KL.res : null;
  const hint = "Move your mouse over the picture to read a number; scroll for more words.";
  if (KP.upto != null) return `<b>Replay</b>: the answer's rows appear again one by one, in the order its words were written. The colours are the notes read after the answer, not live.`;
  if (KL.err) return `<span class="kl-err" data-nonum="label">The notepad could not be read: ${esc(KL.err)}</span>`;
  if (KL.busy) return `<span class="pulse">Reading the notepad from the running model…</span>`;
  if (live && live.writing) return `<b>Live is writing</b>: a new row for every word. Their notes are read when the answer ends.`;
  if (rows.some(r => r.pending)) return `These words are not read yet. ${ONLY_KV ? "The page that opened this window reads them when Live is on." : "The notepad is read when Live is on and the answer has ended."}`;
  if (read) return `Read after “${nm(esc((read.after || {}).question || ""))}”. ${hint}`;
  if (!API.online) return `The notepad of a running model shows here: start icecore, switch Live on and ask something.`;
  return ONLY_KV ? "Ask the model something on the page that opened this window." : "Ask the model something in the Chat on the right.";
}

// ---- the picture: rows, what is on screen, the mouse ----
const KP = { first: 0, follow: true, hv: null, upto: null, timer: null, what: "key", rows: [], lkey: null, lval: null };
const KV_INK = { tpl: "#55748a", you: "#82c8e8", ans: "#e6f3f9", unk: "#55748a" };
const kvLab = w => w.piece == null ? "·" : (w.piece.replace(/\n/g, "⏎").trim() || "␣");

// Live's answer being written (or just written), as rows: this window's own Live, or what the page that opened a
// notepad window sends it. Only an answer asked live counts (a replay of a kept answer doesn't change the notepad).
function kvLiveAns() {
  if (ONLY_KV) return KVP.ans;
  const a = typeof LX !== "undefined" && LX.ans;
  if (!a || !a.es) return null;
  const key = `${a.id} ${a.steps.length} ${!!a.readDone} ${!!a.done} ${!!a.error}`;
  if (KP.lkey !== key) {
    KP.lkey = key;
    KP.lval = { id: a.id, question: a.question, writing: !a.done && !a.error,
      steps: a.steps.map(s => ({ pos: s.pos, piece: s.piece, kind: s.read ? (s.tpl ? "tpl" : "you") : s.tag ? "tpl" : "ans" })) };
  }
  return KP.lval;
}
// the rows of the picture: the notepad read (its words from Live's steps, kept with the read), then the words Live
// wrote after it, not read yet
function kvRows() {
  const out = [], read = klOpen() ? KL.res : null, live = kvLiveAns();
  const pend = live && (!read || !read.after || read.after.id !== live.id) ? live : null;
  const cut = pend && pend.steps.length ? Math.min(...pend.steps.map(s => s.pos)) : Infinity;
  const sec = read && read.kv.sections.find(s => s.kind === "kv");
  if (sec) sec.pos.forEach((pos, r) => {
    if (pos >= cut) return;
    const w = (read.words || [])[r];
    out.push({ pos, piece: w ? w[0] : null, kind: w ? w[1] : "unk" });
  });
  if (pend) for (const s of pend.steps) out.push({ pos: s.pos, piece: s.piece, kind: s.kind, pending: true });
  return out;
}
const klBy = () => { if (KL.byFor !== KL.res) { KL.byFor = KL.res; KL.by = klLayers(KL.res.kv, KV.sh); } return KL.by; };
// the part on screen: the picked layer's keys or values
function kpPart() {
  if (!klOpen() || KL.il == null) return null;
  return (klBy().get(KL.il) || []).find(p => p.group === "notes" && p.what === KP.what) || null;
}
// one part's numbers, fetched once and painted once into a picture of its own (one pixel per number)
async function kpLoad(p) {
  if (KL.loading.has(p.i)) return;
  KL.loading.add(p.i);
  const res = KL.res;
  try {
    let buf = KL.bytes.get(p.i);
    if (!buf) {
      const r = await fetch(`/api/live/kv/part?i=${p.i}`, { cache: "no-store" });
      if (!r.ok) throw new Error((await r.json()).error || r.statusText);
      buf = await r.arrayBuffer();
      if (buf.byteLength !== p.rows * p.row_bytes) throw new Error(`part ${p.i}: got ${buf.byteLength} bytes, the layout says ${p.rows * p.row_bytes}`);
    }
    if (KL.res !== res) return;   // read again meanwhile
    KL.bytes.set(p.i, buf);
    const vals = klValues(p, buf), geo = klGeo(p), cv = document.createElement("canvas");
    klPaint(cv, p, vals, geo);
    const row = new Map(res.kv.sections[p.section].pos.map((pos, r) => [pos, r]));
    KL.img.set(p.i, { cv, vals, row });
  } catch (e) { KL.err = e.message || String(e); }
  finally { KL.loading.delete(p.i); }
  kvRefresh(true);
}

function kpPaint() {
  const host = KV.el && $("#kv-np", KV.el), cv = host && $("#kv-cv", host);
  if (!cv) return;
  const W = host.clientWidth, H = host.clientHeight;
  if (!W || !H) return;
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const rows = KP.rows = kvRows();
  const empty = $("#kv-empty", host);
  empty.hidden = rows.length > 0;
  if (!rows.length) {
    empty.innerHTML = !API.online ? `The notepad of a running model shows here, one row for every word.<br>Start icecore, switch Live on and ask the model something.`
      : !KV.sh.attn.length ? `This model has no attention layers, so it keeps no notes per word: there is no notepad to show.`
      : ONLY_KV ? `Ask the model something on the page that opened this window.<br>A row appears here for every word it reads and writes.`
      : `Ask the model something in the Chat on the right.<br>A row appears here for every word it reads and writes; when the answer ends,
        icecore reads the notepad and the rows get their colours.`;
    return;
  }
  const n = KP.upto != null ? Math.min(KP.upto, rows.length) : rows.length;
  const rh = KP.rh = H >= 520 ? 20 : H >= 380 ? 18 : 16;
  const lw = KP.lw = ONLY_KV || W >= 900 ? 140 : 112, mw = KP.mw = W >= 900 ? 64 : 48, iw = KP.iw = Math.max(40, W - lw - mw - 14);
  const vis = KP.vis = Math.max(1, Math.floor((H - 8) / rh));
  if (KP.follow) KP.first = n - vis;
  KP.first = Math.round(Math.max(0, Math.min(n - vis, KP.first)));
  const p = kpPart(), pic = p && KL.img.get(p.i);
  if (p && !pic) kpLoad(p);
  const writing = (kvLiveAns() || {}).writing;
  g.font = `${rh >= 18 ? 13 : 12}px ui-monospace, "Cascadia Code", Consolas, monospace`;
  g.textBaseline = "middle";
  let saidGone = false;
  for (let k = 0; k < vis && KP.first + k < n; k++) {
    const i = KP.first + k, w = rows[i], y = 4 + k * rh, hv = KP.hv && KP.hv.row === i;
    let t = kvLab(w);
    while (t.length > 1 && g.measureText(t).width > lw - 18) t = t.slice(0, -2) + "…";
    g.fillStyle = hv ? "#fff" : KV_INK[w.kind] || KV_INK.unk;
    g.textAlign = "right";
    g.fillText(t, lw - 10, y + rh / 2 - 1);
    g.textAlign = "left";
    if (w.pending) {   // known word, notes not read yet: no colour is drawn
      g.strokeStyle = "#2f4d62"; g.lineWidth = 1; g.setLineDash([4, 3]);
      g.strokeRect(lw + 0.5, y + 0.5, iw - 1, rh - 4);
      g.setLineDash([]);
      g.fillStyle = "#5d7d92"; g.fillText("not read yet", lw + 8, y + rh / 2 - 1);
    } else if (!pic) {
      g.fillStyle = "#0e1f2d"; g.fillRect(lw, y, iw, rh - 3);
    } else {
      const sr = pic.row.get(w.pos);
      if (sr == null) {   // a window layer that no longer keeps this word
        g.fillStyle = "#0e1f2d"; g.fillRect(lw, y, iw, rh - 3);
        if (!saidGone) { g.fillStyle = "#5d7d92"; g.fillText("not kept by this window layer", lw + 8, y + rh / 2 - 1); saidGone = true; }
      } else {
        g.imageSmoothingEnabled = false;
        g.globalAlpha = w.kind === "tpl" ? 0.5 : 1;
        g.drawImage(pic.cv, 0, sr, p.cols, 1, lw, y, iw, rh - 3);
        g.globalAlpha = 1;
      }
    }
    if (i === n - 1 && (KP.upto != null || (w.pending && writing))) { g.strokeStyle = "#a8ecf7"; g.lineWidth = 2; g.strokeRect(lw - 1, y - 1, iw + 2, rh - 1); }
    if (hv) {
      g.strokeStyle = "#fff"; g.lineWidth = 2; g.strokeRect(lw - 1, y - 1, iw + 2, rh - 1);
      if (!w.pending) { g.fillStyle = "#fff"; g.fillRect(lw + (KP.hv.col + 0.5) / (p ? p.cols : 1) * iw - 1, y - 3, 3, rh + 2); }
    }
  }
  // the overview: the whole notepad, small, with a box where you are
  const mx = W - mw;
  g.fillStyle = "#0c1f2e"; g.fillRect(mx, 0, mw, H);
  const yOf = i => i / Math.max(n, vis) * H;
  if (pic) {
    const firstRow = rows.findIndex(w => !w.pending && pic.row.has(w.pos));
    if (firstRow >= 0) {
      let last = firstRow;
      while (last + 1 < n && !rows[last + 1].pending && pic.row.has(rows[last + 1].pos)) last++;
      const sr0 = pic.row.get(rows[firstRow].pos);
      g.imageSmoothingEnabled = true;
      g.drawImage(pic.cv, 0, sr0, p.cols, last - firstRow + 1, mx + 6, yOf(firstRow), mw - 12, yOf(last + 1) - yOf(firstRow));
    }
  }
  const pend = rows.findIndex(w => w.pending);
  if (pend >= 0 && pend < n) { g.fillStyle = "#1b3347"; g.fillRect(mx + 6, yOf(pend), mw - 12, yOf(n) - yOf(pend)); }
  g.strokeStyle = "#fff"; g.lineWidth = 2;
  g.strokeRect(mx + 3, yOf(KP.first) + 1, mw - 6, Math.max(4, yOf(Math.min(n, KP.first + vis)) - yOf(KP.first) - 2));
}

function kpWire(host) {
  const cv = $("#kv-cv", host);
  const n = () => KP.upto != null ? Math.min(KP.upto, KP.rows.length) : KP.rows.length;
  const jump = y => { KP.first = y / host.clientHeight * Math.max(n(), KP.vis) - KP.vis / 2; KP.follow = KP.first + KP.vis >= n(); kpPaint(); };
  cv.onwheel = e => {
    if (!KP.rows.length) return;
    e.preventDefault();
    KP.first += Math.sign(e.deltaY) * 3;
    KP.follow = KP.first + KP.vis >= n();
    kpPaint(); kvSay();
  };
  cv.onmousemove = e => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (!KP.rows.length) return;
    if (x > r.width - KP.mw) { if (e.buttons) jump(y); cv.style.cursor = "pointer"; return; }
    cv.style.cursor = "crosshair";
    const row = KP.first + Math.floor((y - 4) / KP.rh), p = kpPart();
    const col = p ? Math.max(0, Math.min(p.cols - 1, Math.floor((x - KP.lw) / KP.iw * p.cols))) : 0;
    const hv = row >= 0 && row < n() && row < KP.first + KP.vis ? { row, col } : null;
    if (JSON.stringify(hv) === JSON.stringify(KP.hv)) return;
    KP.hv = hv;
    kpPaint(); kvSay();
  };
  cv.onmousedown = e => { const r = cv.getBoundingClientRect(); if (e.clientX - r.left > r.width - KP.mw) jump(e.clientY - r.top); };
  cv.onmouseleave = () => { KP.hv = null; kpPaint(); kvSay(); };
  if (KV.ro) KV.ro.disconnect();
  KV.ro = new ResizeObserver(() => { kpPaint(); kvFitDrawer(); });
  KV.ro.observe(host);
}

// watch it fill: a replay from the notepad read; the question was read in one go, the answer's rows come one by one
function kvFill() {
  if (KP.upto != null) return kvFillStop();
  const rows = kvRows();
  if (!klOpen() || !rows.length || rows.some(r => r.pending)) return;
  // from the last answer's first word: everything before it (earlier turns, the question read in one go) is there at once
  const lastYou = rows.map(r => r.kind).lastIndexOf("you"), firstAns = rows.findIndex((r, i) => i > lastYou && r.kind === "ans");
  const start = Math.max(1, firstAns >= 0 ? firstAns : rows.findIndex(r => r.kind === "ans"));
  const rate = Math.max(8, Math.min(40, (rows.length - start) / 12));   // rows a second: at most about 12 s
  KP.upto = start; KP.follow = true; KP.hv = null;
  KP.timer = setInterval(() => {
    KP.upto++;
    if (KP.upto >= rows.length || !KV.el) return kvFillStop();
    kvRefresh();
  }, 1000 / rate);
  kvRefresh(true);
}
function kvFillStop() {
  clearInterval(KP.timer); KP.timer = null; KP.upto = null; KP.follow = true;
  kvRefresh(true);
}

// the notepad sheet in the "How big is it?" drawer: an SVG sheet, layers bottom to top as in the building
function kvDraw(sh) {
  const el = KV.el; if (!el || !$("#kv-pad", el)) return;
  const n = KV.words, last = kvLast();
  $("#kv-wo", el).innerHTML = fmt(n);
  // quick marks along the slider: the last answer, Live's context, the file's longest
  const marks = [];
  if (last) marks.push(["the last answer", last.m.pos_max + 1, ms(fmt(last.m.pos_max + 1), "cells llama.cpp held after Live's last answer: llama_memory_seq_pos_max + 1")]);
  marks.push(["Live's context", 8192, rd(fmt(8192), KV_SRC.liveCtx)]);
  if (M.ctx) marks.push(["the file's longest", M.ctx, rd(fmt(M.ctx), M.KN("context_length"))]);
  $("#kv-marks", el).innerHTML = marks.map(([t, v, h]) => `<button data-v="${v}" data-nonum="label">${t}: ${h}</button>`).join("");
  $$("#kv-marks button", el).forEach(b => b.onclick = () => { KV.words = +b.dataset.v; $("#kv-w", el).value = KV.words; kvDraw(sh); });

  const COLS = 32, W = 420, rowH = Math.max(7, Math.min(14, Math.floor(300 / M.layers.length))), padL = 50, padT = 8;
  let saidRun = false;
  const H = padT + M.layers.length * rowH + 22;
  const div = $("#kv-pad", el);
  div.innerHTML = "";
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, class: "kv-svg", role: "img", "aria-label": "The notepad: one row per layer" }, div);
  const reused = last ? last.d.reused_tokens || 0 : 0, read = last ? last.d.prompt_tokens || 0 : 0;
  const held = last ? last.m.pos_max + 1 : 0;
  // the sheet shows a quarter more than the words, so a short chat isn't one sliver on an empty page
  const cap = Math.max(COLS, Math.ceil(n * 1.25));
  const per = cap / COLS;   // words per column
  const colKind = c => {
    const w0 = c * per;
    if (last && n === held) return w0 < reused ? "reused" : w0 < read ? "new" : w0 < held ? "wrote" : "free";
    return w0 < n ? "note" : "free";
  };
  const cw = (W - padL - 8) / COLS;
  M.layers.forEach((L, i) => {
    const r = sh.per[L.il], y = padT + (M.layers.length - 1 - i) * rowH;
    const g = S("g", { class: "kv-row" + (KV.hover === L.il ? " hl" : ""), "data-il": L.il }, svg);
    TL(g, { x: padL - 6, y: y + rowH - 2, "text-anchor": "end", class: "kv-lab", text: "layer " + L.il });
    if (r.mixer === "linear") {
      S("rect", { x: padL, y: y + 1, width: cw * 3, height: rowH - 2, rx: 2, class: "kv-c-run" }, g);
      if (!saidRun) TL(g, { x: padL + cw * 3 + 6, y: y + rowH - 2, class: "kv-lab2", text: "running memory: one size at any length" });
      saidRun = true;
    } else if (r.mixer === "attention") {
      for (let c = 0; c < COLS; c++) {
        let k = colKind(c);
        if (r.window && k !== "free" && (c + 1) * per <= n - r.window) k = "free";   // a window layer has wiped its older notes
        S("rect", { x: padL + c * cw + 0.5, y: y + 1, width: cw - 1, height: rowH - 2, rx: 1.5, class: "kv-c-" + k }, g);
      }
      if (r.window) TL(g, { x: W - 4, y: y + rowH - 2, "text-anchor": "end", class: "kv-lab2", text: "window" });
    } else {
      TL(g, { x: padL, y: y + rowH - 2, class: "kv-lab2", text: "no notes here" });
    }
    const tip = r.mixer === "attention" ? `<b>Layer ${L.il}: keeps notes</b><br>${r.bytes != null ? `${fmt(r.bytes)} bytes a word: (${fmt(r.k)} + ${fmt(r.v)}) numbers × ${KV_NOTE_BYTES} bytes` : "note size not in the file"}${r.window ? `<br>looks back only ${fmt(r.window)} words (${esc(r.windowHow)})` : ""}`
      : r.mixer === "linear" ? `<b>Layer ${L.il}: running memory</b><br>no notes per word: one fixed-size memory it rewrites as it reads` : `<b>Layer ${L.il}</b><br>this layer has no attention and no running memory`;
    const hit = S("rect", { x: 0, y, width: W, height: rowH, fill: "transparent", "data-tip": tip, "data-nonum": "label" }, g);
    hit.onmouseenter = () => { KV.hover = L.il; $$(".kv-row", svg).forEach(x => x.classList.toggle("hl", +x.dataset.il === L.il)); };
  });
  // the word axis
  const ay = H - 8;
  TL(svg, { x: padL, y: ay, class: "kv-lab", text: "word 1" });
  TL(svg, { x: W - 8, y: ay, "text-anchor": "end", class: "kv-lab", text: "word " + fmt(Math.round(cap)) });
  kvSum(sh);
}

// the sum under the notepad: what n words cost, and at the two marks
function kvSum(sh) {
  const el = KV.el, n = KV.words;
  if (!sh.attn.length) {
    $("#kv-sum", el).innerHTML = `<div class="dt-h">What it costs</div><p>This model has no attention layers, so it keeps no notepad that grows with the chat.</p>`;
    return;
  }
  if (!sh.known) {
    $("#kv-sum", el).innerHTML = `<div class="dt-h">What it costs</div><p>${na("the file has neither attn_k / attn_v tables nor key_length and head_count_kv, so a note's size can't be worked out")}</p>`;
    return;
  }
  const row = (label, words, kindHtml) => { const b = kvBytes(sh, words); return `<tr><th>${label}</th><td>${kindHtml}</td>
    <td>${wk(kvB(b), kvBytesSum(sh, words))}</td><td><div class="kv-bar"><i style="width:${clamp(b / kvBytes(sh, Math.max(8192, M.ctx || 0)) * 100, 0.5, 100)}%"></i></div></td></tr>`; };
  $("#kv-sum", el).innerHTML = `<div class="dt-h">What it costs <span class="dim">notes only, worked out from the file</span></div>
    <table class="kv-table">
      ${row("this many words", n, `<span data-nonum="label">${fmt(n)}</span> words`)}
      ${row("Live's context", 8192, rd(fmt(8192), KV_SRC.liveCtx) + " words")}
      ${M.ctx ? row("the file's longest", M.ctx, rd(fmt(M.ctx), M.KN("context_length")) + " words") : ""}
    </table>
    <p class="dim kv-small">Live sets aside the whole context when it loads, so the Start page's context memory is the
      Live's context row, whatever you ask. The notepad's size grows with the words; the room for it does not.</p>`;
}

// one note: from two tables' shapes to bytes per word
function kvNote(sh) {
  const el = KV.el, r = sh.attn.find(x => x.bytes != null);
  if (!r) { $("#kv-note", el).innerHTML = `<div class="dt-h">One note</div><p class="dim">No attention layer in this file keeps notes.</p>`; return; }
  const same = sh.attn.every(x => x.bytes === r.bytes);
  $("#kv-note", el).innerHTML = `<div class="dt-h">One note <span class="dim">layer ${nm(String(r.il))}, one word</span></div>
    <div class="kv-eq">
      <div class="kv-tile kv-k"><span>key</span>${rd(fmt(r.k), r.kHow)}<small>numbers</small></div>
      <b>+</b>
      <div class="kv-tile kv-v"><span>value</span>${rd(fmt(r.v), r.vHow)}<small>numbers</small></div>
      <b>×</b>
      <div class="kv-tile"><span>${nm("F16")}</span>${rd(String(KV_NOTE_BYTES), KV_SRC.defType + "; " + KV_SRC.noteType)}<small>bytes each</small></div>
      <b>=</b>
      <div class="kv-tile kv-out"><span>a note</span>${wk(fmt(r.bytes), `(${fmt(r.k)} + ${fmt(r.v)}) × ${KV_NOTE_BYTES}`)}<small>bytes</small></div>
    </div>
    <p class="kv-small">${same ? `Every attention layer's note is the same size, so a word costs` : `Notes differ from layer to layer; added up, a word costs`}
      ${wk(fmt(sh.kvWord + sh.kvWordWin), `the note sizes of all ${sh.attn.length} attention layers added up` + (sh.win.length ? ` (${fmt(sh.kvWordWin)} of it in window layers)` : ""))} bytes
      in ${wk(fmt(sh.attn.length), "layers whose tables include attn_q / attn_k / attn_v (" + KV_SRC.mixer + ")")} layers.</p>
    <p class="dim kv-small">The key is much smaller than the word's own ${M.embd ? rd(fmt(M.embd), M.KN("embedding_length")) : na("the file doesn't say")} numbers:
      many question heads share a few note heads (${M.nHead && M.nHeadKV && !Array.isArray(M.nHeadKV) ? `${rd(fmt(M.nHead), M.KN("attention.head_count"))} ask, ${rd(fmt(M.nHeadKV), M.KN("attention.head_count_kv"))} keep notes` : "the file's head counts"}).
      That sharing is why a long chat still fits.</p>`;
}

// what llama.cpp really held after the last Live answer, against the worked-out notes
function kvLive(sh) {
  const el = KV.el, box = $("#kv-live", el), last = kvLast();
  if (!API.online) { box.innerHTML = `<div class="dt-h">Measured on this PC</div>${na("start icecore and ask Live a question: llama.cpp then reports the notepad it really holds")}`; return; }
  if (!last && klOpen()) { box.innerHTML = ""; return; }   // the read from the running model is shown just below
  if (!last) {
    box.innerHTML = `<div class="dt-h">Measured on this PC</div><p class="kv-small">Ask Live a question (in the Chat on the right). When the answer
      ends, llama.cpp reports the notepad it really holds, and it shows up here next to the worked-out size.</p>`;
    return;
  }
  const m = last.m, d = last.d, cells = m.pos_max + 1;
  const pred = sh.known ? kvBytes(sh, cells) : null;
  const rest = pred != null ? m.state_bytes - pred : null;
  const how = "reported by llama.cpp on this PC after Live's last answer (" + KV_SRC.memDone + ")";
  box.innerHTML = `<div class="dt-h">Measured on this PC <span class="dim">after “${nm(esc(last.q))}”</span></div>
    <div class="kv-strip" data-nonum="label">
      <i class="kv-c-reused" style="flex-grow:${d.reused_tokens || 0}" data-tip="kept from the last question"></i>
      <i class="kv-c-new" style="flex-grow:${Math.max(0, (d.prompt_tokens || 0) - (d.reused_tokens || 0))}" data-tip="read this time"></i>
      <i class="kv-c-wrote" style="flex-grow:${Math.max(0, cells - (d.prompt_tokens || 0))}" data-tip="written in the answer"></i>
      <i class="kv-c-free" style="flex-grow:${Math.max(0, m.n_ctx - cells)}" data-tip="free"></i></div>
    <table class="kv-table">
      <tr><th>Words on the notepad</th><td>${ms(fmt(cells), "llama_memory_seq_pos_max + 1, " + how)} of ${ms(fmt(m.n_ctx), "llama_n_ctx, " + how)}</td></tr>
      <tr><th>Kept from the last question</th><td>${ms(fmt(d.reused_tokens || 0), "reused_tokens: " + KV_SRC.reuse)}</td></tr>
      <tr><th>What llama.cpp would save</th><td>${ms(kvB(m.state_bytes), `llama_state_seq_get_size: ${fmt(m.state_bytes)} bytes, ` + how)}</td></tr>
      <tr><th>The notes, worked out</th><td>${pred != null ? wk(kvB(pred), kvBytesSum(sh, cells)) : na("the note size can't be worked out from this file")}</td></tr>
      ${rest != null ? `<tr><th>The rest</th><td>${wk(kvB(Math.abs(rest)), `${fmt(m.state_bytes)} measured − ${fmt(pred)} worked out = ${fmt(rest)} bytes`)}${rest < 0 ? " less than the notes" : ""}</td></tr>` : ""}
    </table>
    <p class="dim kv-small">${rest == null ? "" : rest < 0 ? `llama.cpp saved less than the worked-out notes. The worked-out size assumes ${nm("F16")} notes in every attention layer; a smaller note type, or window layers that kept fewer words, would explain it.` : sh.lin.length ? `The rest is mostly the ${wk(fmt(sh.lin.length), "layers with ssm_* tables and no attention")} running memories, plus a little bookkeeping (positions, sizes).`
      : `The rest is llama.cpp's bookkeeping (positions and sizes it saves with the notes).`} What llama.cpp saves is the notepad as it would write it to disk, so it is the
      fairest measure of what the notes hold.</p>`;
}

// the three kinds of layer, counted
function kvKinds(sh) {
  const el = KV.el;
  const item = (cls, count, how, title, text) => `<div class="kv-kind"><i class="${cls}"></i><div><b>${wk(fmt(count), how)} ${title}</b><p>${text}</p></div></div>`;
  $("#kv-kinds", el).innerHTML = `<div class="dt-h">Three ways to remember</div>
    ${item("kv-c-note", sh.full.length, "attention layers that look back at every word (" + KV_SRC.mixer + ")", "notepads",
      "One note per word, kept until the chat ends. Exact, and it grows with every word.")}
    ${sh.win.length ? item("kv-c-new", sh.win.length, "attention layers with a look-back window (" + KV_SRC.mixer + ")", "short notepads",
      "Only the last words' notes are kept, like llama-server. Like a whiteboard: wiped as you go.") : ""}
    ${sh.lin.length ? item("kv-c-run", sh.lin.length, "layers with ssm_* tables and no attention (" + KV_SRC.mixer + ")", "running memories",
      "No notes at all: one memory of fixed size, rewritten as each word passes. A diary summary instead of a transcript. It never grows, but it can't look a word up exactly.") : ""}
    <p class="dim kv-small">Found in the code: <code>${esc(KV_SRC.reuse)}</code>; <code>${esc(KV_SRC.memDone)}</code>; <code>${esc(KV_SRC.swaFull)}</code>.</p>`;
}

// ---- the chat: the right-hand panel's Chat tab on this floor (building.js calls kcInfo after drawing the panel) ----
// Asking goes through the Live dock's own lxSend (live_explore.js): one way of asking the model, not two. Two kinds of
// answer, drawn apart: the model's own (written on this PC, as it streams), and icecore's ready-written ones.
const KC = { guide: [], msgs: null, sig: "", el: null };
function kcInfo(info) {
  const first = info.querySelector(":scope > h3");
  const h = document.createElement("h3");
  h.textContent = "Chat"; h.dataset.nonum = "label";
  const box = H(`<div class="kc" id="kc"><div class="kc-msgs" id="kc-msgs" aria-live="polite"></div><div class="kc-qs" id="kc-qs"></div>
    <div class="kc-ask"><input type="text" id="kc-in" aria-label="Ask the model" autocomplete="off"><button class="primary" id="kc-send">Send</button></div>
    <div class="kc-note" id="kc-note"></div></div>`);
  info.insertBefore(h, first); info.insertBefore(box, first);
  KC.el = box; KC.sig = "";
  const inp = $("#kc-in", box);
  if (typeof BD !== "undefined" && !(typeof LX !== "undefined" && LX.msgs.length)) inp.value = BD.prompt;
  inp.addEventListener("keydown", e => { if (e.key === "Enter") kcSend(); });
  $("#kc-send", box).onclick = kcSend;
  kcDraw(true);
}
async function kcSend() {
  const inp = KC.el && $("#kc-in", KC.el), q = inp && inp.value.trim();
  if (!q || !API.online || !lxOn() || (LX.ans && !LX.ans.done && !LX.ans.error)) return;
  $("#dk-in").value = q;
  KP.follow = true;
  await lxSend();
  if (!LX.err && LX.ans && LX.ans.question === q) inp.value = "";
  kcDraw(true);
}
// the ready-written answers: true for any model, its own counts marked the way the page marks numbers
function kcAnswers() {
  const sh = KV.sh || kvShape(M), r = sh.attn.find(x => x.il === KL.il && x.k != null) || sh.attn.find(x => x.k != null);
  const mix = how => how + " (" + KV_SRC.mixer + ")";
  const out = {
    look: { q: "What am I looking at?", a: sh.attn.length
      ? `The model's short-term memory for this chat: its notepad. Each row is one word of the chat, the oldest at the top. The colours
        in a row are the note the model saved for that word, in the layer picked above the picture${r ? `: ${rd(fmt(r.k), r.kHow)} numbers for its key
        and ${rd(fmt(r.v), r.vHow)} for its value` : ""}. Grey words are the chat template, light blue ones your question, white ones the answer.`
      : `This model keeps no notepad: none of its layers is an attention layer, so there are no notes per word to show. It remembers
        with running summaries instead.` },
    colour: { q: "Why blue and orange?", a: `Each stripe of colour is one stored number. Blue is below zero, orange is above zero, and dark is close
      to zero; the brighter, the further from zero. Hover the picture to read any number exactly as llama.cpp stores it.` },
    kv: { q: "Keys and values?", a: `Every word leaves two notes in each notepad layer. The <b>key</b> says what the word is about; the
      <b>value</b> says what it carries. To write the next word, the model compares what it is looking for with every key, then mixes the
      values of the words that match best.${r ? ` In this model a key has ${rd(fmt(r.k), r.kHow)} numbers and a value ${rd(fmt(r.v), r.vHow)}
      (layer ${nm(String(r.il))}).` : ""}` },
  };
  if (sh.lin.length && sh.attn.length) {
    const n = wk(fmt(sh.attn.length), mix("attention layers, counted"));
    out.few = { q: `Why do only ${n} layers have notes?`, a: `This model has ${rd(fmt(M.layers.length), "the file's layer tables (blk.*), counted")} layers.
      Only ${n} of them keep a note for every word. The other ${wk(fmt(sh.lin.length), mix("layers with ssm_* tables and no attention, counted"))}
      keep a <b>running summary</b> instead: one block of fixed size, rewritten at every word. A summary never grows, so a long chat
      takes much less memory; but it can't look one exact word up the way a note can.` };
  }
  return out;
}
const kcBubble = (cls, label, html) => `<div class="kc-m kc-${cls}">${label ? `<small>${label}</small>` : ""}${html}</div>`;
const KC_GUIDE = "icecore guide · ready-written";
function kcDraw(force) {
  const box = KC.el;
  if (!box || !document.body.contains(box)) return;
  const st = LX.state, on = API.online && lxOn(), a = LX.ans;
  const writing = !!(a && a.es && !a.done && !a.error);
  const loading = LX.busy || (st && ["loading", "measuring"].includes(st.phase));
  if (KC.msgs !== LX.msgs) { KC.msgs = LX.msgs; KC.guide = []; }
  const sig = [LX.msgs.length, a && a.id, a && a.steps.length, a && !!a.done, a && a.error, on, loading, LX.err, KC.guide.length, KL.il, API.online].join("|");
  if (!force && sig === KC.sig) return;
  KC.sig = sig;
  const A = kcAnswers(), who = `${mname()} · on your PC`;
  const guide = g => kcBubble("you", "", A[g.key] ? A[g.key].q : "") +
    kcBubble("guide", KC_GUIDE, A[g.key] ? A[g.key].a : "");
  let html = kcBubble("guide", KC_GUIDE, `Ask the model something below. As it writes, a row appears on the notepad for every word; when it
    ends, icecore reads the notes and each row gets its colours. The buttons ask icecore instead: answers written in advance.`);
  const later = KC.guide.filter(g => g.at > LX.msgs.length);
  LX.msgs.forEach((m, i) => {
    KC.guide.filter(g => g.at === i).forEach(g => html += guide(g));
    html += m.role === "user" ? kcBubble("you", "", `<span data-nonum="label">${esc(m.content)}</span>`)
      : kcBubble("ai", who, `<span data-nonum="label">${esc(m.content)}</span>`);
  });
  KC.guide.filter(g => g.at === LX.msgs.length).forEach(g => html += guide(g));
  if (writing) {
    const text = a.steps.filter(s => !s.read && !s.think && !s.tag).map(s => s.piece).join("").trim();
    html += kcBubble("ai", who + ` <span class="pulse">· writing</span>`, `<span data-nonum="label">${esc(text) || (a.inThink ? "(thinking…)" : "…")}</span>`);
  } else if (a && a.es && a.error) html += kcBubble("ai", who, `<span class="err" data-nonum="label">It could not answer: ${esc(a.error)}</span>`);
  later.forEach(g => html += guide(g));
  const msgs = $("#kc-msgs", box), atEnd = msgs.scrollTop + msgs.clientHeight >= msgs.scrollHeight - 30;
  msgs.innerHTML = html;
  if (atEnd || force) msgs.scrollTop = msgs.scrollHeight;
  $("#kc-qs", box).innerHTML = Object.entries(A).map(([k, x]) => `<button data-q="${k}">${x.q}</button>`).join("");
  $$("#kc-qs button", box).forEach(b => b.onclick = () => {
    KC.guide.push({ key: b.dataset.q, at: LX.msgs.length + (writing ? 1 : 0) });
    kcDraw(true);
  });
  const inp = $("#kc-in", box), send = $("#kc-send", box);
  inp.disabled = send.disabled = !on || writing;
  inp.placeholder = on ? "Ask the model anything…" : "Switch Live on to ask the model";
  const other = st && st.on && st.model && st.model.path !== lxOpenPath();
  const note = $("#kc-note", box);
  note.innerHTML = !API.online ? `The model answers here when icecore runs on this PC: double-click <code>icecore-windows.bat</code> (Windows) or run
      <code>bash icecore-linux.sh</code> (Linux).`
    : LX.err ? `<span class="err" data-nonum="label">${esc(LX.err)}</span>`
    : loading ? `<span class="pulse">Loading ${mname()} and measuring its speed on this PC…</span>`
    : writing ? `${mname()} is writing on this PC: a row appears on the notepad for every word.`
    : on ? "" : `${other ? "Live is running another model." : "Live is off."} Switch it on with the Live switch in the top bar, or here: icecore
      loads ${mname()} on this PC and measures its speed, which takes a moment. Then ask it anything.
      <button id="kc-on" class="primary">Switch Live on</button>`;
  const b = $("#kc-on", note);
  if (b) b.onclick = () => lxSwitch(true);
}

// ---- look inside: the notepad the running model holds, read by icecore-probe from llama.cpp's own saved bytes ----
// POST /api/live/kv asks the probe to read the memory and check it; GET /api/live/kv/part?i=N gives one part's stored
// numbers exactly as llama.cpp stores them (F16, BF16 or F32); GET /api/live/kv gives the last read again (a page
// opened later, a notepad window). Every stripe of colour is one stored number, and hovering shows that number.
// Nothing here is drawn that wasn't read: words Live wrote after the read are rows without colour, marked not read yet.
// The probe reads llama.cpp's own saved bytes for the conversation (llama_state_seq_get_data), accounts for every byte
// and checks them (probe/README.md, "Look inside the notepad"). Attention layers keep notes (words down, numbers
// across); recurrent layers keep one running memory of fixed size, marked apart in the layer strip.
const KL = {
  res: null,         // the last notepad read: {kv, model, probe, read_at, words, after}
  tried: null,       // the Live answer an automatic read was last tried after
  lastTried: false,  // GET /api/live/kv asked once
  err: "",
  busy: false,
  il: null,          // the layer on screen
  bytes: new Map(),  // part index -> ArrayBuffer
  img: new Map(),    // part index -> {cv: one pixel per number, vals, row: position -> row}
  loading: new Set(),
  by: null, byFor: null,
};
const KL_SRC = {
  read: "icecore-probe's kv request (probe/icecore-probe.cpp, kv_request): llama_state_seq_get_data for the conversation, read with llama.cpp b13019's own layout, every byte accounted for",
  rows: "GET /api/live/kv/part (helper/icecore/live.py, Session.kv_part): the part's numbers exactly as llama.cpp stores them",
  layers: "the model file's own tables, counted by icecore-probe: attn_k keeps notes, ssm_* keeps a running memory, indexer.k_proj keeps index cards",
};
// the read belongs to the open model: the same file, under any of its names (a file can have several, as hard links)
const kvOpenPaths = () => { const m = ((STATE.models && STATE.models.models) || []).find(x => x.id === STATE.modelId); return m ? m.paths || [m.path] : []; };
const klOpen = () => !!(KL.res && KL.res.model && kvOpenPaths().includes(KL.res.model.path));

// one stored number, exactly: F16 and BF16 widen to a double without rounding
function klF16(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}
function klValues(p, buf) {
  const dv = new DataView(buf), n = p.rows * p.cols, out = new Float64Array(n);
  if (p.type === "f16") for (let i = 0; i < n; i++) out[i] = klF16(dv.getUint16(i * 2, true));
  else if (p.type === "bf16") {
    const t = new DataView(new ArrayBuffer(4));
    for (let i = 0; i < n; i++) { t.setUint32(0, dv.getUint16(i * 2, true) << 16); out[i] = t.getFloat32(0); }
  } else for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

// each part's layer: the probe's, else (a window model's two notepads) the k-th layer of the matching kind
function klLayers(kv, sh) {
  const by = new Map(), kvSecs = kv.sections.map((s, i) => s.kind === "kv" ? i : -1).filter(i => i >= 0);
  kv.parts.forEach((p, i) => {
    p.i = i;
    let il = p.il;
    if (il == null && p.group === "notes" && kvSecs.length === 2) {
      const list = p.section === kvSecs[0] ? sh.full : sh.win;
      if (list.length === kv.sections[p.section].n_layer && list[p.slot]) il = list[p.slot].il;
    }
    p.ilShown = il;
    if (il == null) return;
    if (!by.has(il)) by.set(il, []);
    by.get(il).push(p);
  });
  return by;
}
const KL_WHAT = { "notes key": "keys", "notes value": "values", "index key": "index cards", "summary conv": "short conv memory",
  "summary ple_conv": "PLE conv memory", "summary state": "running state" };

// where each number goes on its canvas: notes are words down, numbers across; a running state is one square per head
// when the file's ssm.state_size makes whole squares; anything else is wrapped in rows of 512
function klGeo(p) {
  if (p.group !== "summary") return { w: p.cols, h: p.rows, xy: k => [k % p.cols, Math.floor(k / p.cols)],
    k: (x, y) => y * p.cols + x, how: (k) => [Math.floor(k / p.cols), k % p.cols] };
  const d = +(M.K("ssm.state_size") || 0);
  if (p.what === "state" && d && p.cols % (d * d) === 0) {
    const heads = p.cols / (d * d), gc = Math.ceil(Math.sqrt(heads * 2)), gr = Math.ceil(heads / gc), s = d + 2;
    return { w: gc * s - 2, h: gr * s - 2, heads, d,
      xy: k => { const hd = Math.floor(k / (d * d)), r = Math.floor((k % (d * d)) / d), c = k % d; return [(hd % gc) * s + c, Math.floor(hd / gc) * s + r]; },
      k: (x, y) => { const hx = Math.floor(x / s), hy = Math.floor(y / s), c = x % s, r = y % s, hd = hy * gc + hx;
        return c >= d || r >= d || hd >= heads ? -1 : hd * d * d + r * d + c; } };
  }
  const W = Math.min(512, p.cols);
  return { w: W, h: Math.ceil(p.cols / W), xy: k => [k % W, Math.floor(k / W)], k: (x, y) => y * W + x };
}
// colour: blue below zero, amber above, dark at zero; the strength grows with the square root of the size
function klPaint(cv, p, vals, geo) {
  cv.width = geo.w; cv.height = geo.h;
  const g = cv.getContext("2d"), img = g.createImageData(geo.w, geo.h), px = img.data;
  const m = Math.max(Math.abs(p.min), Math.abs(p.max)) || 1;
  for (let i = 0; i < px.length; i += 4) { px[i] = 12; px[i + 1] = 25; px[i + 2] = 36; px[i + 3] = 255; }
  for (let k = 0; k < vals.length; k++) {
    const v = vals[k], [x, y] = geo.xy(k), o = (y * geo.w + x) * 4;
    if (!Number.isFinite(v)) { px[o] = 255; px[o + 1] = 0; px[o + 2] = 255; continue; }
    const t = Math.sqrt(Math.min(1, Math.abs(v) / m));
    if (v >= 0) { px[o] = 12 + t * 230; px[o + 1] = 25 + t * 145; px[o + 2] = 36 + t * 20; }
    else { px[o] = 12 + t * 60; px[o + 1] = 25 + t * 150; px[o + 2] = 36 + t * 215; }
  }
  g.putImageData(img, 0, 0);
}

// read the notepad from the running model, with its check (after each Live answer, by itself: kvTick)
async function klRead() {
  if (KL.busy) return;
  KL.busy = true; KL.err = "";
  kvRefresh();
  try {
    const res = await API.post("/api/live/kv", { check: true });
    klTake(res);
    if (KVP.bc) KVP.bc.postMessage({ t: "read", path: res.model && res.model.path });
  } catch (e) { KL.err = e.message || String(e); }
  KL.busy = false;
  kvRefresh(true);
}
// the last notepad read, kept by the helper: for a page opened later, or this notepad in its own window
async function klLast() {
  KL.lastTried = true;
  try {
    const res = await API.get("/api/live/kv");
    if (!KL.res || res.read_at !== KL.res.read_at) klTake(res);
  } catch (e) { /* none read yet: nothing to show */ }
  kvRefresh(true);
}
function klTake(res) {
  KL.res = res; KL.err = "";
  KL.bytes.clear(); KL.img.clear(); KL.by = KL.byFor = null;
  KP.follow = true;
  if (KV.drawer && KV.el) kvDrawer(KV.drawer);   // an open drawer shows the new read
}

// the check the probe ran, in plain words
function klCheckOk(c) {
  const sw = c.second_way, plants = c.planted || [], lay = c.planted_layout || [];
  return sw.layers_checked > 0 && sw.layers_equal === sw.layers_checked && sw.old_rows_unchanged && c.reload.scores_identical &&
    plants.filter(x => x.scores_changed).length === plants.length && lay.filter(x => x.refused).length === lay.length && c.memory_restored;
}
function klCheck(kv) {
  const c = kv.check;
  if (!c) return `<p class="dim kv-small">Not checked this time.</p>`;
  const sw = c.second_way, how = "icecore-probe's check, run just now on this PC (probe/README.md, Look inside the notepad)";
  const plants = c.planted || [], lay = c.planted_layout || [];
  const refused = lay.filter(x => x.refused).length;
  const ok = klCheckOk(c);
  return `<div class="kl-check ${ok ? "ok" : "bad"}"><b>${ok ? "Checked: these are the real notes" : "The check found a problem"}</b>
    <ul>
      <li>${sw.layers_checked ? `llama.cpp worked out one more word; its keys and values, rounded the way they are stored, equal the stored notes exactly in
        ${ms(fmt(sw.layers_equal), how)} of ${ms(fmt(sw.layers_checked), how)} layer parts (${ms(fmt(sw.numbers_checked), how)} numbers)${sw.old_rows_unchanged ? ", and the older notes did not change" : ", <b>but older notes changed</b>"}.`
        : c.callback ? "No attention layer could be checked a second way on this model." : "Live runs without its watcher here, so the notes could not be checked a second way."}
        ${sw.first_difference ? `<br><span class="kl-err" data-nonum="label">${esc(sw.first_difference)}</span>` : ""}</li>
      <li>Wiping the memory and loading these bytes back gives ${c.reload.scores_identical ? "exactly the same next-word scores" : `<b>different scores</b> (at most ${ms(String(c.reload.max_diff), how)} apart)`}.</li>
      ${plants.map(x => `<li>With ${x.zeroed === "notes key" ? "one layer's keys" : "one running summary"}${x.il >= 0 ? ` (layer ${nm(String(x.il))})` : ""} set to zero, the scores ${x.scores_changed ? "change" : "<b>do not change</b>"}.</li>`).join("")}
      <li>${ms(fmt(refused), how)} of ${ms(fmt(lay.length), how)} wrong ways of reading the bytes were refused.${c.memory_restored ? " Then the memory was put back exactly as it was." : ""}</li>
    </ul></div>`;
}

function kvStop() {
  kvFillStop();
  if (KV.ro) { KV.ro.disconnect(); KV.ro = null; }
  KV.el = null; KV.seen = null; KC.el = null;
}
if (typeof registerFloor === "function") {
  registerFloor(6, { room: el => kvRoom(el), stop: kvStop, info: kcInfo, state: "shown" });
}
