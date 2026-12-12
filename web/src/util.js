"use strict";
// Small helpers shared by every page.
const SVGNS = "http://www.w3.org/2000/svg";
let M = null;                   // the open model (buildModel result, see arch.js)
const VIEWS = {};               // page name -> function(route) that draws it
const STOPPERS = [];            // pages with timers register a stop function here (called on every page change)
const STATE = { models: null, machine: null, modelId: null };
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));

// create an SVG element: S("rect", {x:1, ...}, parent)
function S(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) {
    if (attrs[k] === undefined || attrs[k] === null) continue;
    if (k === "text") e.textContent = attrs[k];
    else e.setAttribute(k, attrs[k]);
  }
  if (parent) parent.appendChild(e);
  return e;
}
function H(html) {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}
function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const fmt = n => Number(n).toLocaleString("en-US");
function fmtBytes(b) {
  if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
  if (b >= 1e6) return (b / 1e6).toFixed(1) + " MB";
  if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
  return b + " bytes";
}
function fmtBig(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " billion";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " million";
  return fmt(n);
}
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
function go(hash) { if (location.hash !== hash) location.hash = hash; else window.dispatchEvent(new HashChangeEvent("hashchange")); }
function isoTop(x, y, w, d) { return `${x},${y} ${x + d},${y - d * 0.5} ${x + w + d},${y - d * 0.5} ${x + w},${y}`; }

// ---- The REAL rule: every number on screen says which of three kinds it is ----
// read: from the model file;  measured: on this machine;  worked: worked out from read/measured numbers (sum shown).
// num() wraps the shown text in a span carrying its kind and a tooltip with the source or the sum.
const KIND_LABEL = { read: "Read from the model file", measured: "Measured on this machine", worked: "Worked out" };
// label: what it was read from, when not the model file (the tapes read the board's files: "Read from the run's files")
function num(text, kind, how, label) {
  if (!KIND_LABEL[kind]) throw new Error("unknown number kind " + kind);
  return `<span class="num k-${kind}" data-kind="${kind}" data-tip="<b>${esc(label || KIND_LABEL[kind])}</b><br>${esc(how)}">${text}</span>`;
}
// shorthands: rd(value, "where in the file"), ms(value, "how it was measured"), wk(value, "the sum")
const rd = (text, how) => num(text, "read", how);
const ms = (text, how) => num(text, "measured", how);
const wk = (text, sum) => num(text, "worked", sum);
// names that contain digits (model names, format names) are names, not numbers: mark them so
const nm = (text, how) => `<span data-nonum="name"${how ? ` data-tip="${esc(how)}"` : ""}>${text}</span>`;
const mname = () => nm(esc(M.name), "the model's name, read from general.name in its file");
// a number the machine can't give: say so, never guess
const NA_TEXT = "not available on this machine";
const na = why => `<span class="na" data-kind="na" data-tip="${esc(why || NA_TEXT)}">${NA_TEXT}</span>`;
// SVG text with a kind: T(parent, attrs, kind, how)
function T(parent, attrs, kind, how) {
  const e = S("text", Object.assign({ "data-kind": kind, "data-tip": `<b>${KIND_LABEL[kind]}</b><br>${esc(how)}` }, attrs), parent);
  return e;
}
// SVG text that holds no numbers, or numbers that are only labels (step numbers): mark it so the audit skips it
function TL(parent, attrs) { return S("text", Object.assign({ "data-nonum": "label" }, attrs), parent); }

// a fresh SVG view that fills the stage
function newView(w, h, cls = "view") {
  const stage = $("#stage");
  stage.innerHTML = "";
  return S("svg", { class: cls, viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "xMidYMid meet" }, stage);
}
function newPane() {
  const stage = $("#stage");
  stage.innerHTML = "";
  const div = document.createElement("div");
  div.className = "pane";
  stage.appendChild(div);
  return div;
}

// ---- talking to the helper (127.0.0.1 only). Without it the page shows the built-in demo file. ----
const API = {
  online: false,
  async get(path) {
    const r = await fetch(path, { cache: "no-store" });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  },
  // while the page loads: one lost answer must not leave it on the built-in example, so ask up to three times
  async getSure(path) {
    for (const wait of [300, 1000]) {
      try { return await API.get(path); } catch (e) { await new Promise(r => setTimeout(r, wait)); }
    }
    return API.get(path).catch(e => { throw e instanceof TypeError ? new Error("no answer") : e; });
  },
  async post(path, body) {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  },
};
function needsHelper(what) {
  return `<div class="card"><h2>Start icecore to see ${what}</h2><p>This page reads your own machine and models, so it needs the
    icecore helper running on this PC. Double-click <code>icecore-windows.bat</code> (Windows) or run
    <code>bash icecore-linux.sh</code> (Linux), and this page opens by itself.</p></div>`;
}
