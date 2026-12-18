"use strict";
// The shell: which model is open, routing (#/...), breadcrumbs, info panel, tooltips, one-screen fitting.


// ---- the right-hand panel ----
function tensorTable(list, title = "Real tables in the file") {
  const rows = list.filter(Boolean).map(t => {
    const short = tensorShort(t.name);
    const shape = t.shape.map(fmt).join(" × ");
    const bits = t.bytes * 8 / t.n;
    return `<tr data-kind="read" data-tip="<b>${esc(t.name)}</b><br>${shape} = ${fmt(t.n)} numbers<br>stored as ${t.type}
      (${bits.toFixed(2)} bits each: ${fmt(t.bytes)} bytes × 8 ÷ ${fmt(t.n)} numbers) = ${fmtBytes(t.bytes)}<br>All read from the file's tensor table.">
      <td><code>${esc(short)}</code></td><td class="n">${shape}</td><td class="n">${t.type}</td><td class="n">${fmtBytes(t.bytes)}</td></tr>`;
  }).join("");
  if (!rows) return "";
  return `<h3>${title}</h3><table class="facts"><tr><th>name</th><th class="n">shape</th><th class="n">type</th><th class="n">size</th></tr>${rows}</table>`;
}
function showInfo({ key, L = null, title, chip, plain, why, extra = "", buttons = [], tensors = [] }) {
  const b = BLOCKS[key] || BLOCKS.other;
  const call = f => typeof f === "function" ? f(M, L) : f;
  title = title || call(b.title) || key;
  chip = chip || b.chip || "";
  plain = plain || call(b.plain) || "";
  why = why !== undefined ? why : call(b.why) || "";
  $("#info").innerHTML = `
    <div>${chip ? `<span class="chip" style="color:${b.color || "var(--dim)"};border-color:${b.color || "var(--line)"}">${chip}</span>` : ""}
      ${L ? `<span class="chip">layer ${rd(L.il, "tensor names blk." + L.il + ".*")}</span>` : ""}</div>
    <h2>${title}</h2>
    <h3>In plain English</h3><p>${T_(plain)}</p>
    ${why ? `<div class="why"><b>Why this matters.</b> ${T_(why)}</div>` : ""}
    ${extra}
    ${tensorTable(tensors)}
    ${buttons.length ? `<h3>Go</h3><div class="btns">${buttons.map(([t, h]) => `<a class="btn" href="${h}" data-kind="read" data-tip="Numbers on buttons are positions in the file's tables.">${t}</a>`).join("")}</div>` : ""}`;
  $("#info").scrollTop = 0;
}

let ZOOM_ORIGIN = null;
function zoomFrom(ev) {
  const r = $("#stage").getBoundingClientRect();
  ZOOM_ORIGIN = [((ev.clientX - r.left) / r.width * 100).toFixed(1) + "%", ((ev.clientY - r.top) / r.height * 100).toFixed(1) + "%"];
}

// ---- routing ----
function parseRoute() {
  const [path, query] = location.hash.replace(/^#\/?/, "").split("?");   // #/tapes?at=end: the part after ? is options
  const p = path.split("/").filter(Boolean);
  const r = { view: p[0] || "start", parts: p, query: new URLSearchParams(query || "") };
  if (r.view === "model") r.sel = p[1];
  if (r.view === "layer" && M) {
    r.il = clamp(parseInt(p[1] || "0", 10) || 0, 0, Math.max(0, M.layers.length - 1));
    if (p[2] === "part") { r.view = "part"; r.part = p[3]; }
    else if (p[2] === "expert") { r.view = p[4] === "neuron" ? "neuron" : "expert"; r.expert = parseInt(p[3], 10) || 0; r.neuron = parseInt(p[5], 10) || 0; r.kind = "experts"; }
    else if (p[2] === "neuron") { r.view = "neuron"; r.kind = p[3] || "ffn"; r.neuron = parseInt(p[4], 10) || 0; }
  }
  return r;
}
function crumbs(r) {
  const c = [["Whole model", "#/model"]];
  if (["layer", "part", "expert", "neuron"].includes(r.view)) {
    const L = M.layers[r.il];
    c.push([`Layer ${r.il} (${layerName(L)})`, `#/layer/${r.il}`]);
    if (r.view === "part") c.push([PART_LABEL[r.part] || r.part, `#/layer/${r.il}/part/${r.part}`]);
    if (r.view === "expert" || (r.view === "neuron" && r.kind === "experts")) {
      c.push(["experts", `#/layer/${r.il}/part/experts`]);
      c.push([`Expert ${r.expert}`, `#/layer/${r.il}/expert/${r.expert}`]);
    }
    if (r.view === "neuron" && r.kind !== "experts") c.push([PART_LABEL[r.kind] || r.kind, `#/layer/${r.il}/part/${r.kind}`]);
    if (r.view === "neuron") c.push([`Neuron ${r.neuron}`, location.hash]);
  }
  if (r.view === "floor") {
    const f = FLOORS[clamp(parseInt(r.parts[1] || "0", 10) || 0, 0, 11)];
    c.splice(0, 1, ["The building", "#/building"], [`<span data-nonum="label">Floor ${f.n}</span>: ${esc(f.name)}`, location.hash]);
  }
  const top = { building: "The building", start: "Start: your machine", follow: "Follow one word", storage: "How it's stored", project: "Your project", live: "Live", quiz: "Quiz", help: "Start here", dice: "The dice tray", tapes: "The tapes" }[r.view];
  if (top) c.splice(0, 1, [top, "#/" + r.view]);
  // positions in the crumbs (layer 3, expert 12) are read from the file's tensor names
  $("#crumbs").innerHTML = `<span class="dim">You are here:</span> <span data-kind="read" data-tip="<b>Read from the model file</b><br>layer, expert and neuron numbers are positions in the file's tables">` +
    c.map(([t, h], i) => i === c.length - 1 ? `<span class="here">${t}</span>` : `<a href="${h}">${t}</a>`).join(`<span class="sep">›</span>`) +
    `</span>` + (["layer", "part", "expert", "neuron"].includes(r.view) ? `<span style="margin-left:auto" class="dim">zoom out: click a crumb or press Esc</span>` : "");
  const mode = { building: "building", floor: "building", start: "start", follow: "follow", storage: "storage", quiz: "quiz", project: "project", live: "live", help: "help" }[r.view] || "explore";
  $$("#modes a").forEach(a => a.classList.toggle("on", a.dataset.mode === mode));
}
let CURRENT_ROUTE = null;
function render() {
  const r = parseRoute();
  const sameView = CURRENT_ROUTE && CURRENT_ROUTE.view === r.view && CURRENT_ROUTE.il === r.il;
  CURRENT_ROUTE = r;
  STOPPERS.forEach(f => f(r.view));
  crumbs(r);
  const fn = VIEWS[r.view];
  if (!fn) { newPane().innerHTML = `<h1>Not built yet</h1><p class="lead">This page is still being built.</p><a class="btn" href="#/model">Explore the model</a>`; return; }
  $("#info").innerHTML = "";
  fn(r);
  layoutPane();
  FIT.zoom = 1; $("#dock").classList.remove("compact"); fitSoon();
  const st = $("#stage").firstElementChild;
  if (st && ZOOM_ORIGIN && !sameView) {
    st.style.setProperty("--ox", ZOOM_ORIGIN[0]); st.style.setProperty("--oy", ZOOM_ORIGIN[1]);
    st.classList.add("zoom-in");
  }
  ZOOM_ORIGIN = null;
}
window.addEventListener("hashchange", render);

// ---- one screen, no scrolling ----
function layoutPane() {
  const pane = $("#stage").firstElementChild;
  if (!pane || !pane.classList.contains("pane") || pane.dataset.cols === "none") return;
  const cards = [...pane.children].filter(c => c.classList.contains("card"));
  if (cards.length < 2) return;
  const cols = (pane.dataset.cols || "0" + ",1".repeat(cards.length - 1)).split(",").map(Number);
  const grid = document.createElement("div");
  grid.className = "pane-cols";
  const colEls = [0, 1].map(() => grid.appendChild(document.createElement("div")));
  pane.insertBefore(grid, cards[0]);
  cards.forEach((c, i) => colEls[cols[i] ? 1 : 0].appendChild(c));
  pane.classList.add("split");
}
const FIT = { zoom: 1, timer: null, min: 0.7 };
function fitPane() {
  const stage = $("#stage"), pane = stage.firstElementChild;
  if (!pane || !pane.classList.contains("pane") || pane.classList.contains("no-fit")) return;
  pane.style.zoom = FIT.zoom;
  for (let k = 0; k < 5 && FIT.zoom > FIT.min; k++) {
    const need = stage.scrollHeight, avail = stage.clientHeight;
    if (need <= avail + 1) break;
    FIT.zoom = Math.max(FIT.min, FIT.zoom * avail / need - 0.005);
    pane.style.zoom = FIT.zoom;
  }
  // still too tall at the smallest zoom, with Live's dock open: the dock gives up its words row for this page
  const dock = $("#dock");
  if (stage.scrollHeight > stage.clientHeight + 1 && !dock.hidden && !dock.classList.contains("compact")) {
    dock.classList.add("compact");
    FIT.zoom = 1;
    fitPane();
  }
}
// the top bar with a font wider than Windows' own: if "Start here" fell to a second line, use less space (.tight)
function fitBar(bar = $("#topbar")) {
  const first = $(".brand", bar), last = $("#help-link", bar);
  bar.classList.remove("tight");
  bar.classList.toggle("tight", last.offsetTop > first.offsetTop + first.offsetHeight);
}
function fitSoon() {
  clearTimeout(FIT.timer);
  FIT.timer = setTimeout(() => { fitBar(); fitPane(); fitInfo(); }, 60);
}
window.addEventListener("resize", () => { FIT.zoom = 1; $("#dock").classList.remove("compact"); fitSoon(); });
new MutationObserver(() => fitSoon()).observe($("#stage"), { childList: true, subtree: true });

const INFO_TAB_NAMES = [[/^in plain english/i, "Plain English"], [/^real tables/i, "Tables"], [/^real numbers/i, "In the file"],
  [/^this neuron in the file/i, "In the file"], [/^where the .* go/i, "Where the bytes go"], [/^storage types/i, "Storage"],
  [/^how to read/i, "How to read it"], [/^watch for/i, "Watch for"]];
let INFO_BUSY = false;
function organizeInfo() {
  const info = $("#info");
  if (INFO_BUSY || info.querySelector(":scope > .info-body") || !info.querySelector(":scope > h3")) return;
  INFO_BUSY = true;
  const head = [], secs = [];
  let cur = null;
  for (const n of [...info.childNodes]) {
    if (n.nodeType === 1 && n.tagName === "H3") { cur = { title: n.textContent.trim(), nodes: [] }; secs.push(cur); continue; }
    if (n.nodeType === 3 && !n.textContent.trim()) continue;
    (cur ? cur.nodes : head).push(n);
  }
  const goSec = secs.find(s => s.title === "Go");
  const tabs = secs.filter(s => s !== goSec);
  info.innerHTML = "";
  const h = info.appendChild(document.createElement("div")); h.className = "info-head"; head.forEach(n => h.appendChild(n));
  const bar = info.appendChild(document.createElement("div")); bar.className = "info-tabs";
  const body = info.appendChild(document.createElement("div")); body.className = "info-body";
  tabs.forEach((s, i) => {
    const name = (INFO_TAB_NAMES.find(([re]) => re.test(s.title)) || [0, s.title.length > 24 ? s.title.slice(0, 22) + "…" : s.title])[1];
    const b = bar.appendChild(document.createElement("button")); b.textContent = name; b.dataset.tip = esc(s.title); b.dataset.nonum = "label";
    const p = body.appendChild(document.createElement("div")); p.className = "info-tab";
    if (name !== s.title) { const t = p.appendChild(document.createElement("h3")); t.textContent = s.title; t.dataset.nonum = "label"; }
    s.nodes.forEach(n => p.appendChild(n));
    b.onclick = () => { [...bar.children].forEach((x, k) => x.classList.toggle("on", k === i)); [...body.children].forEach((x, k) => x.hidden = k !== i); fitInfo(); };
    b.classList.toggle("on", i === 0); p.hidden = i !== 0;
  });
  if (tabs.length < 2) bar.remove();
  if (goSec) { const f = info.appendChild(document.createElement("div")); f.className = "info-go"; goSec.nodes.forEach(n => f.appendChild(n)); }
  INFO_BUSY = false;
  fitInfo();
}
function fitInfo() {
  const body = $("#info .info-body"), tab = body && body.querySelector(":scope > .info-tab:not([hidden])");
  if (!tab) return;
  let z = 1;
  tab.style.zoom = z;
  for (let k = 0; k < 4 && z > 0.75; k++) {
    const need = body.scrollHeight, avail = body.clientHeight;
    if (need <= avail + 1) break;
    z = Math.max(0.75, z * avail / need - 0.005);
    tab.style.zoom = z;
  }
}
new MutationObserver(() => organizeInfo()).observe($("#info"), { childList: true });
document.addEventListener("keydown", e => {
  if (e.target.matches("input, textarea, select")) return;
  if (e.key === "Escape") {
    const c = $$("#crumbs a");
    if (c.length) location.hash = c[c.length - 1].getAttribute("href");
  }
});

// ---- tooltips: any element with data-tip ----
(function tooltips() {
  const tip = $("#tip");
  let cur = null;
  const place = e => {
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let x = e.clientX + 16, y = e.clientY + 18;
    if (x + w > innerWidth - 8) x = e.clientX - w - 12;
    if (y + h > innerHeight - 8) y = e.clientY - h - 12;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  };
  document.addEventListener("mouseover", e => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (el === cur) return;
    cur = el;
    if (!el) { tip.classList.remove("show"); return; }
    tip.innerHTML = el.getAttribute("data-tip");
    tip.classList.add("show");
    place(e);       // also here: a page change can slide an element under a mouse that isn't moving
  });
  document.addEventListener("mousemove", e => { if (cur) place(e); });
  document.addEventListener("mouseleave", () => { cur = null; tip.classList.remove("show"); });
})();

// ---- the model switcher (top bar) ----
function modelLabel(m) { return `${m.name || m.file_name}${m.quant ? " · " + m.quant : ""}`; }
function fillSwitcher() {
  const sel = $("#model-switch");
  if (!API.online) {
    sel.innerHTML = `<option>${esc(M.name)} (built-in example)</option>`;
    sel.disabled = true;
    sel.dataset.tip = "The built-in example: Qwen4 35B A3B, read from its file's header. Start icecore to open your own models.";
    return;
  }
  const ms = (STATE.models && STATE.models.models) || [];
  // none of them is open (it could not be read, or the list never came): say what the page really shows
  const example = !STATE.modelId && (ms.length || !STATE.models) ? `<option value="" selected disabled>${esc(M.name)} (built-in example)</option>` : "";
  sel.innerHTML = example + ms.map(m => `<option value="${esc(m.id)}"${m.id === STATE.modelId ? " selected" : ""}>${esc(modelLabel(m))}</option>`).join("") ||
    `<option>no models found yet</option>`;
  sel.disabled = !ms.length;
  // a long name is cut off in the narrow picker (1366x768): the tip says it in full
  const cur = ms.find(m => m.id === STATE.modelId);
  sel.dataset.tip = `<b>${esc(cur ? modelLabel(cur) : M.name + " (built-in example)")}</b><br>Switch to any model icecore found on this PC (Start page lists them all).`;
}
async function openModel(id, get = API.get) {
  const h = await get("/api/model?id=" + encodeURIComponent(id));
  M = buildModel(h, h.icecore || {});
  STATE.modelId = id;       // only now: a file the page can't draw is not open
  loadNote("");
  localStorage.setItem("icecore-model", id);
  fillSwitcher();
}
$("#model-switch").addEventListener("change", async e => {
  await openModel(e.target.value);
  render();
});

// the page came from the helper, but something it needs did not: say so, and what the page shows instead
function loadNote(text) {
  $("#load-note span").textContent = text;
  $("#load-note").hidden = !text;
}
$("#load-again").addEventListener("click", async e => {
  e.target.disabled = true;
  await boot();
  e.target.disabled = false;
});

async function boot() {
  const file = location.protocol === "file:";     // opened without the helper: the example is what it is for
  let what = "icecore did not answer";
  try {
    const h = await (file ? API.get : API.getSure)("/api/health");
    API.online = !!h.ok;
  } catch (e) { API.online = false; }
  if (API.online) {
    try {
      what = "The list of your models could not be read";
      STATE.models = await API.getSure("/api/models");
      const ms = STATE.models.models || [];
      const want = new URLSearchParams(location.search).get("model") || localStorage.getItem("icecore-model");
      const m = ms.find(x => x.id === want) || ms[0];
      what = m && modelLabel(m) + " could not be opened";
      if (m) await openModel(m.id, API.getSure);
      what = "";
      await lxBoot();
    } catch (e) { console.error(e); if (what) what += ` (${e.message})`; }
  }
  if (!STATE.modelId) loadNote(what && !file ? what + ". This is the built-in example, not your own model." : "");
  if (!M) M = buildModel(JSON.parse($("#demo-data").textContent), { demo: true });
  fillSwitcher();
  document.body.classList.toggle("demo", !API.online);
  if (!location.hash) history.replaceState(null, "", "#/building");   // the building is the home screen
  render();
  lxBar();
}
boot();
