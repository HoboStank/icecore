"use strict";
// Your project: your fine-tuned file (or LoRA adapter) against its starting model: every changed table, measured
// byte for byte on the two files, plus notes and a log kept on this PC only.

VIEWS.project = function () {
  const pane = newPane();
  pane.dataset.cols = "0,1";
  if (!API.online) { pane.innerHTML = `<h1>Your project</h1>${needsHelper("your project")}`; showInfo({ key: "model", title: "Your project", chip: "project",
    plain: "Compare your fine-tune or LoRA adapter with the model it started from, and keep notes as you go." }); return; }
  const all = [...((STATE.models && STATE.models.models) || [])];
  for (const m of [...all]) for (const h of (m.helpers || [])) if (h.kind === "lora") all.push(h);
  for (const h of ((STATE.models && STATE.models.unmatched_helpers) || [])) if (h.kind === "lora") all.push(h);
  const opt = sel => all.map(m => `<option value="${esc(m.id)}"${m.id === sel ? " selected" : ""}>${esc(m.name || m.file_name)}${m.kind === "lora" ? " (LoRA)" : ""} · ${esc(m.file_name || "")}</option>`).join("");
  pane.innerHTML = `<h1>Your project</h1>
    <p class="lead">Pick the model you started from and your own file (a fine-tuned GGUF or a LoRA adapter). icecore compares them
      table by table, byte for byte, and shows exactly what changed.</p>
    <div class="card"><div class="row" style="align-items:end">
      <label style="flex:1">Starting model<br><select id="pj-a" style="width:100%">${opt(STATE.modelId)}</select></label>
      <label style="flex:1">Your file<br><select id="pj-b" style="width:100%">${opt(all[1] ? all[1].id : STATE.modelId)}</select></label>
      <button class="primary" id="pj-go">Compare</button></div>
      <div id="pj-out" style="margin-top:10px"><p class="dim">Big files take a while: both files are read in full.</p></div></div>
    <div class="card"><h3>Notes <span class="dim" style="text-transform:none;letter-spacing:0">(saved on this PC only)</span></h3>
      <textarea id="pj-notes" rows="5" placeholder="What you are training, on what data, what you hope changes…"></textarea>
      <div class="row" style="margin-top:6px"><input type="text" id="pj-log" placeholder="Add a line to the log (e.g. 'run 3: lower learning rate')" style="flex:1"><button id="pj-add">Add</button></div>
      <div id="pj-loglist" style="font-size:12.5px;margin-top:6px;max-height:22vh;overflow:auto"></div></div>`;
  showInfo({ key: "model", title: "Tracking your project", chip: "project",
    plain: `Fine-tuning changes some of the model's tables. A file compared with itself shows no changes; your fine-tune shows every
      table it touched, how many rows changed, and how far its numbers moved. A LoRA adapter is listed by the tables it targets.`,
    why: `Seeing <i>where</i> a fine-tune landed (which layers, which parts) tells you what it can and can't have changed.`,
    extra: `<h3>How to read it</h3><p><b>rows changed</b>: rows of the table whose bytes differ (measured). <b>moved</b>: how far the
      numbers moved, |new − old| ÷ |old|, worked out from the first changed rows (named in the tooltip).</p>` });
  $("#pj-go").onclick = runCompare;
  API.get("/api/project/notes").then(showNotes);
  $("#pj-notes").onchange = e => API.post("/api/project/notes", { notes: e.target.value }).then(showNotes);
  $("#pj-add").onclick = () => { const v = $("#pj-log").value.trim(); if (v) API.post("/api/project/notes", { log: v }).then(n => { $("#pj-log").value = ""; showNotes(n); }); };
};
function showNotes(n) {
  if (!$("#pj-notes")) return;
  if (document.activeElement !== $("#pj-notes")) $("#pj-notes").value = n.notes || "";
  $("#pj-loglist").innerHTML = (n.log || []).slice().reverse().map(l => `<div><span class="dim" data-kind="measured" data-tip="the time you added it, from this PC's clock">${esc(l.time)}</span> ${esc(l.text)}</div>`).join("");
}
function runCompare() {
  const a = $("#pj-a").value, b = $("#pj-b").value;
  $("#pj-out").innerHTML = `<p class="dim">Comparing…</p>`;
  API.post("/api/project/compare", { a, b }).then(j => pollJob(j, job => {
    const p = job.progress;
    if (p && p[1] && $("#pj-out")) $("#pj-out").innerHTML = `<p class="dim">Comparing… ${ms(Math.round(p[0] / p[1] * 100) + "%", "bytes read so far ÷ bytes to read")}</p>`;
  })).then(showCompare).catch(e => { $("#pj-out").innerHTML = `<p class="err">${esc(e.message)}</p>`; });
}
function layerOf(name) { const m = /^blk\.(\d+)\./.exec(name); return m ? +m[1] : null; }
function showCompare(r) {
  if (r.kind === "lora") {
    $("#pj-out").innerHTML = `<p><b>LoRA adapter</b> <code>${esc(r.adapter)}</code> targets ${ms(fmt(r.n_targets), "tables with lora_a / lora_b pairs in the adapter, counted")}
      tables${r.alpha !== null && r.alpha !== undefined ? `, alpha ${rd(String(r.alpha), "adapter.lora.alpha in the adapter's header")}` : ""}.</p>
      <div style="max-height:40vh;overflow:auto"><table class="facts"><tr><th>table it changes</th><th class="n">rank</th><th class="n">A</th><th class="n">B</th><th>in the starting model?</th></tr>
      ${r.targets.map(t => `<tr><td><code>${esc(t.table)}</code></td><td class="n">${t.rank !== null ? rd(fmt(t.rank), "lora_a's shape") : ""}</td>
        <td class="n">${t.lora_a ? rd(t.lora_a.map(fmt).join("×"), "lora_a's shape") : ""}</td><td class="n">${t.lora_b ? rd(t.lora_b.map(fmt).join("×"), "lora_b's shape") : ""}</td>
        <td>${t.in_base === true ? `<span class="badge ok">yes</span>` : t.in_base === false ? `<span class="badge no">no</span>` : ""}</td></tr>`).join("")}</table></div>`;
    return fitSoon();
  }
  const per = {};
  r.changed.forEach(c => { const l = layerOf(c.table); const k = l === null ? "outside the layers" : "layer " + l; per[k] = (per[k] || 0) + 1; });
  $("#pj-out").innerHTML = `<p>${r.same_file ? "Same file on both sides. " : ""}${ms(fmt(r.n_changed), "tables whose bytes differ between the two files, counted")} of
    ${ms(fmt(r.n_compared), "tables present in both files")} tables changed${r.only_in_b.length ? `, ${ms(fmt(r.only_in_b.length), "tables only in your file")} new` : ""}${r.only_in_a.length ? `,
    ${ms(fmt(r.only_in_a.length), "tables only in the starting model")} gone` : ""}.</p>
    ${r.changed.length ? `<div style="max-height:40vh;overflow:auto"><table class="facts"><tr><th>table</th><th class="n">rows changed</th><th class="n">bytes changed</th><th class="n">moved</th></tr>
    ${r.changed.map(c => `<tr><td><code>${esc(c.table)}</code></td>
      <td class="n">${c.status === "reshaped" ? "new shape or type" : ms(`${fmt(c.rows_changed)} / ${fmt(c.n_rows)}`, "rows whose bytes differ, counted")}</td>
      <td class="n">${c.bytes_changed !== undefined ? ms(fmt(c.bytes_changed), "bytes that differ, counted") : ""}</td>
      <td class="n">${c.rel_change !== null && c.rel_change !== undefined ? wk((c.rel_change * 100).toPrecision(3) + "%", `|new − old| ÷ |old| over rows ${c.rel_change_rows.join(", ")}, decoded from both files`) : ""}</td></tr>`).join("")}</table></div>` : ""}`;
  fitSoon();
}
