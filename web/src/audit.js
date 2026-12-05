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
async function runAudit() {
  const L0 = M.layers[0];
  const exL = M.layers.findIndex(L => L.ffn === "experts");
  const routes = ["#/model", "#/model/tokenizer", "#/model/embed", "#/model/output", "#/model/output_norm", "#/model/next", "#/model/global_other",
    ...M.layers.slice(0, 4).map(L => `#/layer/${L.il}`),
    ...[...new Set(M.layers.flatMap(L => L.partKeys.map(k => `#/layer/${L.il}/part/${k}`)))].slice(0, 40),
    ...(exL >= 0 ? [`#/layer/${exL}/expert/3`, `#/layer/${exL}/expert/3/neuron/0`] : [`#/layer/0/neuron/ffn/0`]),
    "#/start", "#/follow", "#/storage", "#/project", "#/live", "#/quiz", "#/help"];
  const bad = [];
  for (const r of routes) {
    location.hash = r;
    await new Promise(res => setTimeout(res, 120));
    bad.push(...auditView(r));
  }
  // page code must never make numbers up
  const src = [...document.scripts].map(s => s.textContent).join("\n");
  const rngWords = ["Math.rand" + "om", "getRandom" + "Values", "PRET" + "END"];
  for (const w of rngWords) if (src.includes(w)) bad.push({ view: "source", problem: "found " + w });
  const out = document.createElement("pre");
  out.id = "audit-result";
  out.textContent = JSON.stringify({ routes: routes.length, model: M.name, problems: bad });
  document.body.appendChild(out);
  document.title = "AUDIT DONE";
}
if (new URLSearchParams(location.search).has("audit")) window.addEventListener("load", () => setTimeout(runAudit, 300));
