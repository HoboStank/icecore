"use strict";
// The REAL-rule audit (M7-1): with ?audit=1 in the address, the page visits every view and lists any number on screen
// that doesn't say which kind it is (read / measured / worked out) or isn't marked as a plain label. tools/check_real.py
// runs this in a headless browser on every build and fails the build if anything is listed.

const AUDIT_SKIP = "[data-kind],[data-nonum],code,kbd,input,textarea,select,option,#tip,script,style,#audit-result";
function auditView(name) {
  const bad = [];
  const kinds = new Set(["read", "measured", "worked", "na"]);
  $$("[data-kind]").forEach(el => { if (!kinds.has(el.dataset.kind)) bad.push({ view: name, problem: "unknown kind " + el.dataset.kind }); });
  for (const root of [$("#stage"), $("#info"), $("#crumbs"), $("#topbar")]) {
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = w.nextNode())) {
      if (!/\d/.test(n.textContent)) continue;
      const el = n.parentElement;
      if (el.closest(AUDIT_SKIP)) continue;
      bad.push({ view: name, text: n.textContent.trim().slice(0, 80), in: el.tagName.toLowerCase() + (el.className && typeof el.className === "string" ? "." + el.className : "") });
    }
  }
  return bad;
}
// the top bar at every width from 981 to 1920: a copy of it in a frame that gets one pixel wider at a time, with and
// without the replays button, with a short and a very long model name. Lists the widths where an item is pushed past the
// bar's edge or onto another item (cut), and where the bar takes more than one line (it may, with a wide font).
async function auditBar() {
  const fr = document.createElement("iframe");
  fr.style.cssText = "position:fixed;left:0;top:0;height:200px;border:0;visibility:hidden";
  fr.srcdoc = `<!DOCTYPE html><style>${$("style").textContent}</style>${$("#topbar").outerHTML}`;
  const ready = new Promise(res => fr.onload = res);
  document.body.appendChild(fr);
  await ready;
  const d = fr.contentDocument, bar = d.querySelector("#topbar"), sel = d.querySelector("#model-switch"), rb = d.querySelector("#live-replays");
  await Promise.all([...d.fonts].map(f => f.load()));
  const bad = [];
  for (const name of ["A model", "A model with a very long name that fills the whole box · Q4_K_M"]) for (const replays of [true, false]) {
    sel.innerHTML = `<option>${name}</option>`;
    rb.hidden = !replays;
    fr.style.width = "1920px";
    const line = bar.offsetHeight;
    for (let w = 981; w <= 1920; w++) {
      fr.style.width = w + "px";
      fitBar(bar);
      const b = bar.getBoundingClientRect(), pad = parseFloat(fr.contentWindow.getComputedStyle(bar).paddingRight);
      const k = [...bar.children].map(e => e.getBoundingClientRect()).filter(r => r.width);
      const past = Math.max(...k.map(r => r.right)) - (b.right - pad);
      const cut = past > 0.5 || k.some((r, i) => i && r.top < k[i - 1].bottom && r.left < k[i - 1].right - 0.5);
      if (cut || b.height > line + 1) bad.push({ width: w, cut, past: Math.round(past), replays, name });
    }
  }
  fr.remove();
  return bad;
}
// ?wide=1: the same checks with Verdana, as wide as some Linux fonts. ?wide=115: 15% wider still (DejaVu Sans where there is no Verdana)
(function wideFont() {
  const w = +new URLSearchParams(location.search).get("wide");
  if (!w) return;
  $("style").textContent = (w > 1 ? `@font-face { font-family: Wider; src: local("Verdana"), local("DejaVu Sans"); size-adjust: ${w}%; }\n` : "") +
    $("style").textContent.replaceAll('"Segoe UI"', w > 1 ? "Wider, Verdana" : "Verdana");
})();
async function runAudit() {
  const L0 = M.layers[0];
  const exL = M.layers.findIndex(L => L.ffn === "experts");
  const P = new URLSearchParams(location.search), wait = +(P.get("wait") || 120);
  const only = P.get("only");   // ?only=dice,help: just these pages, without the top bar
  const bar = !only && (P.has("fit") || P.has("bar")) ? await auditBar() : [];
  const routes = P.has("bar") ? [] : only ? only.split(",").map(r => "#/" + r) : ["#/building", ...FLOORS.map(f => `#/building/${f.n}`), ...FLOORS.map(f => `#/floor/${f.n}`), "#/floor/2/shelf", "#/model", "#/model/tokenizer", "#/model/embed", "#/model/output", "#/model/output_norm", "#/model/next", "#/model/global_other",
    ...M.layers.slice(0, 4).map(L => `#/layer/${L.il}`),
    ...[...new Set(M.layers.flatMap(L => L.partKeys.map(k => `#/layer/${L.il}/part/${k}`)))].slice(0, 40),
    ...(exL >= 0 ? [`#/layer/${exL}/expert/3`, `#/layer/${exL}/expert/3/neuron/0`] : [`#/layer/0/neuron/ffn/0`]),
    "#/start", "#/follow", "#/storage", "#/project", "#/dice", "#/tapes", "#/tapes?at=end", ...(API.online ? [] : ["#/live"]), "#/quiz", "#/help"];   // #/live online switches Live on
  const bad = [], fit = [];
  for (const r of routes) {
    location.hash = r;
    await new Promise(res => setTimeout(res, wait));
    bad.push(...auditView(r));
    if (P.has("fit")) {   // M3-4: after the page has shrunk itself to fit, is anything still scrollable?
      await new Promise(res => setTimeout(res, 150));
      const d = document.documentElement, st = $("#stage"), ib = $("#info .info-body");
      const over = [];
      if (d.scrollHeight > innerHeight + 1 || d.scrollWidth > innerWidth + 1) over.push(`page ${d.scrollWidth}x${d.scrollHeight}`);
      if (st && st.scrollHeight > st.clientHeight + 1) over.push(`main pane ${st.scrollHeight} > ${st.clientHeight}`);
      if (ib && ib.scrollHeight > ib.clientHeight + 1) over.push(`info panel ${ib.scrollHeight} > ${ib.clientHeight}`);
      // the tapes' rows have a fixed height and hide what doesn't fit, so the sizes above can't tell
      const low = e => e.getBoundingClientRect().bottom;
      if ($$(".tape-row").some(row => $$(".tape-left > *, .tape-right > *", row).some(e => low(e) > low(row) + 1))) over.push("a tape's row is cut off");
      fit.push({ route: r, zoom: +FIT.zoom.toFixed(3), over });
    }
  }
  // page code must never make numbers up
  const src = [...document.scripts].map(s => s.textContent).join("\n");
  const rngWords = ["Math.rand" + "om", "getRandom" + "Values", "PRET" + "END"];
  for (const w of rngWords) if (src.includes(w)) bad.push({ view: "source", problem: "found " + w });
  const out = document.createElement("pre");
  out.id = "audit-result";
  out.textContent = JSON.stringify({ routes: routes.length, model: M.name, problems: bad, fit, bar, size: [innerWidth, innerHeight] });
  document.body.appendChild(out);
  document.title = "AUDIT DONE";
}
if (new URLSearchParams(location.search).has("audit")) window.addEventListener("load", () => setTimeout(runAudit, 300));
