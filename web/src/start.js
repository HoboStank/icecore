"use strict";
// Start / Your machine: what this PC has (measured), the models found on it (read), and what fits (llama.cpp's fit
// calculator). Nothing here is estimated by icecore itself.

const PRETTY = { os: "System", cpu: "Processor", ram: "Memory (RAM)", disk: "Free disk", gpus: "Graphics cards", gpu: "Graphics card",
  total_mib: "total", free_mib: "free", used_mib: "in use", busy_pct: "busy", temp_c: "temperature", name: "name", cores: "cores",
  threads: "threads", total_bytes: "total", free_bytes: "free", version: "version", gpus_note: "Graphics cards" };
const pretty = k => PRETTY[k] || k.replace(/_/g, " ");
function unitFmt(k, v) {
  if (typeof v !== "number") return esc(String(v));
  if (/_bytes$/.test(k)) return fmtBytes(v);
  if (/_mib$/.test(k)) return fmt(Math.round(v)) + " MiB";
  if (/pct$/.test(k)) return fmt(v) + "%";
  if (/_c$/.test(k)) return fmt(v) + " °C"; if (k === "container_cores") return fmt(v) + (v === 1 ? " core" : " cores");
  return fmt(v);
}
// one measured value from the helper: {value, kind: "measured", how} or {value: null, kind: "not-available", why}
function mval(k, x) {
  if (x && typeof x === "object" && "kind" in x) {
    if (x.kind === "not-available" || x.value === null || x.value === undefined) return na(x.why);
    if (typeof x.value === "number" || /\d/.test(String(x.value))) return (x.kind === "worked" ? wk : ms)(unitFmt(k, x.value), x.how || "read from this machine");
    return esc(String(x.value));
  }
  return null;
}
function machineRows(obj, depth = 0) {
  let out = "";
  for (const [k, x] of Object.entries(obj || {})) {
    if (["llama_dir_found", "ok", "errors"].includes(k) || k.startsWith("container_")) continue;
    const own = mval(k, x), leaf = own === null ? null : own + inContainer(obj, k);
    if (leaf !== null) { out += `<div>${esc(pretty(k))}</div><div>${leaf}</div>`; continue; }
    if (Array.isArray(x)) {
      x.forEach((g, i) => { out += `<div style="grid-column:1/-1;margin-top:4px;color:var(--ink);font-weight:600" data-nonum="label">${esc(pretty(k))} ${x.length > 1 ? "#" + (i + 1) : ""}</div>` + machineRows(g, depth + 1); });
    } else if (x && typeof x === "object") {
      out += `<div style="grid-column:1/-1;margin-top:4px;color:var(--ink);font-weight:600">${esc(pretty(k))}</div>` + machineRows(x, depth + 1);
    }
  }
  return out;
}

VIEWS.start = function () {
  const pane = newPane();
  pane.dataset.cols = "0,1";
  if (!API.online) {
    pane.innerHTML = `<h1>Start</h1><p class="lead">icecore reads your own machine and your own model files.</p>${needsHelper("your machine and models")}
      <div class="card"><h3>Meanwhile</h3><p>The Explore pages show a built-in example (${mname()}, read from its file's header).</p>
      <a class="btn" href="#/model">Explore the example</a> <a class="btn" href="#/help">Start here: what icecore is</a></div>`;
    showInfo({ key: "model", title: "Welcome to icecore", chip: "start", plain: `icecore shows what is inside an AI model file, using only real numbers:
      read from the file, measured on your PC, or worked out with the sum shown.`, why: `Nothing leaves your PC: the helper only listens on <code>127.0.0.1</code>.` });
    return;
  }
  pane.innerHTML = `<h1>Start: your machine and your models</h1>
    <p class="lead">Everything on this page was measured on this PC or read from the files on it. Pick a model to explore it.</p>
    <div class="card" id="st-machine"><h3>This machine</h3><p class="dim">Reading…</p></div>
    <div class="card" id="st-models"><h3>Models found on this PC</h3><p class="dim">Looking in Ollama, LM Studio, the Hugging Face cache and Downloads…</p></div>`;
  showInfo({ key: "model", title: "Start here", chip: "start",
    plain: `Pick a model on the left (or in the switch at the top). icecore found these by looking in the usual places: Ollama's
      store, LM Studio's folders, the Hugging Face cache and your Downloads folder. Helper files (image helpers, draft models, importance
      files) are shown under the model they belong to.`,
    why: `"Fits?" asks llama.cpp's own fit calculator how to load the model on this machine. It answers with real settings and a
      memory breakdown; icecore doesn't guess.`,
    extra: `<h3>Nothing leaves your PC</h3><p id="st-net" class="dim">Checking the connection log…</p>`,
    buttons: [["Start here: how icecore works", "#/help"]] });
  API.get("/api/machine").then(m => {
    STATE.machine = m;
    $("#st-machine").innerHTML = `<h3>This machine</h3><div class="kv">${machineRows(m)}</div>
      ${m.llama_dir_found === false ? `<p class="err">llama.cpp isn't installed yet: run the start script again.</p>` : ""}`;
    fitSoon();
  }).catch(e => { $("#st-machine").innerHTML = `<h3>This machine</h3><p class="err">${esc(e.message)}</p>`; });
  loadModelList();
  API.get("/api/netlog").then(n => {
    $("#st-net").innerHTML = `Connections this helper made since it started: ${ms(fmt(n.count), "every outgoing connection of the helper is logged (" + (n.log || "connections.log") + ")")},
      of which outside this PC: ${ms(fmt(n.outside_this_pc), "connections to any address other than 127.0.0.1 / localhost")}.`;
  }).catch(() => {});
};

function modelRow(m, isHelper) {
  const cur = m.id === STATE.modelId;
  const kind = m.kind || "model";
  return `<tr class="${cur ? "cur" : ""} ${isHelper ? "helper" : ""}">
    <td>${isHelper ? "↳ " : ""}<b>${nm(esc(m.name || m.file_name || "?"), "the model's name, read from general.name in its file")}</b><br><code class="dim mono">${esc(m.file_name || "")}</code></td>
    <td>${nm(esc(m.arch || ""), "the design, read from general.architecture in the file")}${kind !== "model" ? ` <span class="badge">${esc(kind)}</span>` : ""}</td>
    <td class="n">${m.size ? rd(fmtBytes(m.size), "the file's size on disk") : ""}</td>
    <td>${nm(esc(m.source || ""))}</td>
    <td>${isHelper ? "" : `<button data-open="${esc(m.id)}">${cur ? "Open ✓" : "Open"}</button> <button data-fit="${esc(m.id)}">Fits?</button>`}</td></tr>
    ${isHelper ? "" : `<tr class="fitrow" id="fit-${esc(m.id)}" hidden><td colspan="5"></td></tr>`}`;
}
function loadModelList(refresh) {
  API.get("/api/models" + (refresh ? "?refresh=1" : "")).then(res => {
    STATE.models = res;
    const ms_ = res.models || [];
    const rows = ms_.map(m => modelRow(m, false) + (m.helpers || []).map(h => modelRow(h, true)).join("")).join("");
    const lone = (res.unmatched_helpers || []).map(h => modelRow(h, true)).join("");
    $("#st-models").innerHTML = `<h3>Models found on this PC</h3>
      <div style="max-height:52vh;overflow:auto"><table class="model-list"><tr><th>model</th><th>design</th><th class="n">size</th><th>found in</th><th></th></tr>${rows || `<tr><td colspan="5" class="dim">No GGUF model files found yet.</td></tr>`}
      ${lone ? `<tr><td colspan="5" class="dim" style="padding-top:8px">Helper files with no matching model:</td></tr>${lone}` : ""}</table></div>
      <div class="row" style="margin-top:8px;align-items:center"><input type="text" id="st-add" placeholder="Add a model file or folder: paste its full path" style="flex:1">
      <button id="st-add-btn">Add</button> <button id="st-refresh">Look again</button></div>`;
    $$("#st-models [data-open]").forEach(b => b.onclick = async () => { await openModel(b.dataset.open); go("#/model"); });
    $$("#st-models [data-fit]").forEach(b => b.onclick = () => runFit(b.dataset.fit));
    $("#st-add-btn").onclick = () => API.post("/api/models/add", { path: $("#st-add").value.trim() }).then(() => { loadModelList(); fillSwitcher(); })
      .catch(e => alert(e.message));
    $("#st-refresh").onclick = () => loadModelList(true);
    fillSwitcher();
    fitSoon();
  }).catch(e => { $("#st-models").innerHTML = `<h3>Models found on this PC</h3><p class="err">${esc(e.message)}</p>`; });
}
async function pollJob(job, onTick) {
  while (job.state === "running") {
    await new Promise(r => setTimeout(r, 700));
    job = await API.get("/api/job?id=" + job.id);
    if (onTick) onTick(job);
  }
  if (job.state === "failed") throw new Error(job.error);
  return job.result;
}
function fitText(f) {
  const how = "llama.cpp's own fit calculator (llama-fit-params) on this machine";
  const rows = (f.breakdown || []).map(r => `<tr><td>${nm(esc(r.device), "the device name llama.cpp's fit calculator printed")}</td>
    <td class="n">${r.model_mib !== undefined ? wk(fmt(r.model_mib) + " MiB", how + ": the model's tables on this device") : ""}</td>
    <td class="n">${r.context_mib !== undefined ? wk(fmt(r.context_mib) + " MiB", how + ": the chat memory (context)") : ""}</td>
    <td class="n">${r.compute_mib !== undefined ? wk(fmt(r.compute_mib) + " MiB", how + ": working space") : ""}</td>
    <td class="n">${r.free_mib !== undefined ? ms(fmt(r.free_mib) + " MiB", "free memory on the device, measured by llama.cpp just now") : ""}</td></tr>`).join("");
  return `<div style="padding:4px 0 8px">${f.ok ? `<span class="badge ok">fits</span> with these settings:
    <code>${esc(f.args)}</code>` : f.why ? `<span class="badge no">no answer</span> ${esc(f.why)}` : `<span class="badge no">no fit found</span>`}
    <span class="dim" style="font-size:12px">${f.why ? "" : (f.notes || []).slice(-2).map(esc).join(" · ")}</span>
    ${rows ? `<table class="facts" style="margin-top:4px"><tr><th>device</th><th class="n">model</th><th class="n">context</th><th class="n">working</th><th class="n">free now</th></tr>${rows}</table>` : ""}</div>`;
}
function runFit(id) {
  const row = $("#fit-" + id);
  row.hidden = false;
  row.firstElementChild.innerHTML = `<span class="dim">Asking llama.cpp's fit calculator…</span>`;
  API.post("/api/fit", { id }).then(j => pollJob(j)).then(f => { row.firstElementChild.innerHTML = fitText(f); fitSoon(); })
    .catch(e => { row.firstElementChild.innerHTML = `<span class="err">${esc(e.message)}</span>`; });
}
// In a container (Docker) that may use less than the whole PC, the helper adds what it may use. It goes beside the PC's own
// number, on the same line, so the page stays as tall as it was.
const IN_CONTAINER = { logical_cores: ["container_cores", "limit for this container"],
  total_bytes: ["container_limit_bytes", "limit for this container"], free_bytes: ["container_free_bytes", "free in this container"] };
function inContainer(part, k) {
  const [key, words] = IN_CONTAINER[k] || [];
  return part[key] ? ` · ${words}: ${mval(key, part[key])}` : "";
}
