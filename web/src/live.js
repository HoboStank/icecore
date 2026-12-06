"use strict";
// Live: chat with the open model through llama.cpp's own server. Speeds come from the server's per-reply timings,
// memory and card busy from the card itself (NVIDIA only); anything not reported says so.

const LIVE = { timer: null, msgs: [], replies: [] };
STOPPERS.push(view => { if (view !== "live" && LIVE.timer) { clearInterval(LIVE.timer); LIVE.timer = null; } });

VIEWS.live = function () {
  const pane = newPane();
  pane.dataset.cols = "0,1,1";
  if (!API.online) { pane.innerHTML = `<h1>Live</h1>${needsHelper("the model working live")}`; showInfo({ key: "model", title: "Live", chip: "live",
    plain: "Chat with the model and watch it work, measured on your PC." }); return; }
  pane.innerHTML = `<h1>Live <span class="dim" style="font-size:15px">${mname()}</span></h1>
    <div class="card"><div id="lv-chat" style="height:48vh;overflow:auto;font-size:14px"></div>
      <div class="row" style="margin-top:8px"><input type="text" id="lv-in" placeholder="Say something to the model…" style="flex:1" disabled>
      <label class="dim" style="font-size:12.5px;white-space:nowrap" data-tip="Some models (Qwen3, for example) can think out loud before they answer. Ticked, they do, and the thinking is folded under the reply. Unticked, they answer straight away. Models that don't think ignore this."><input type="checkbox" id="lv-think"> let it think first</label>
      <button class="primary" id="lv-send" disabled>Send</button></div></div>
    <div class="card"><h3>Engine</h3><div id="lv-eng"><p class="dim">Checking…</p></div></div>
    <div class="card"><h3>Card and memory, right now</h3><div id="lv-gpu" class="kv"></div></div>`;
  showInfo({ key: "model", title: "Watching the model work", chip: "live",
    plain: `"Load" asks llama.cpp's fit calculator for settings that fit this machine, then starts llama.cpp's own server with them
      (on <code>127.0.0.1</code> only). Every reply shows how fast the model wrote, from the server's own timings.`,
    why: `Reading speed (the prompt) and writing speed (the reply) differ a lot: reading is done in big batches, writing one token at a time.`,
    extra: `<h3>Watch for</h3><p>How memory on the card changes when the model loads, and how writing speed changes as the chat gets longer.</p>` });
  $("#lv-send").onclick = send;
  $("#lv-in").onkeydown = e => { if (e.key === "Enter") send(); };
  drawChat();
  refreshEngine();
  LIVE.timer = setInterval(pollMetrics, 1000);
  pollMetrics();
};
function refreshEngine() {
  API.get("/api/live/status").then(s => {
    const mine = s.running && STATE.modelId && s.model && STATE.models && (STATE.models.models || []).some(m => m.id === STATE.modelId && m.path === s.model);
    $("#lv-eng").innerHTML = s.running ? `<p><span class="badge ok">loaded</span> <code>${esc((s.model || "").split(/[\\/]/).pop())}</code><br>
      <span class="dim" style="font-size:12.5px">settings: <code>${esc((s.args || []).join(" "))}</code></span></p>
      <button id="lv-stop">Unload</button>${mine ? "" : ` <button class="primary" id="lv-load">Load ${mname()} instead</button>`}` :
      `<p class="dim">No model loaded.</p><button class="primary" id="lv-load">Load ${mname()}</button>`;
    const ready = s.running && s.ready;
    $("#lv-in").disabled = $("#lv-send").disabled = !ready;
    if ($("#lv-stop")) $("#lv-stop").onclick = () => API.post("/api/live/stop").then(refreshEngine);
    if ($("#lv-load")) $("#lv-load").onclick = load;
    fitSoon();
  });
}
function load() {
  $("#lv-eng").innerHTML = `<p class="dim">Asking llama.cpp's fit calculator, then loading… (big models take a minute)</p>`;
  API.post("/api/live/start", { id: STATE.modelId }).then(j => pollJob(j)).then(() => { LIVE.msgs = []; LIVE.replies = []; drawChat(); refreshEngine(); })
    .catch(e => { $("#lv-eng").innerHTML = `<p class="err">${esc(e.message)}</p><button class="primary" id="lv-load">Try again</button>`; $("#lv-load").onclick = load; });
}
function drawChat() {
  const c = $("#lv-chat");
  if (!c) return;
  c.innerHTML = LIVE.msgs.map((m, i) => {
    if (m.role === "user") return `<div style="margin:6px 0"><b style="color:var(--s1)">You</b> ${esc(m.content)}</div>`;
    const r = LIVE.replies[i] || {};
    const t = r.timings || {};
    const how = "llama-server's own timings for this reply";
    const note = m.cut ? (m.content ? `<span class="dim"> (cut off: it reached icecore's reply length limit)</span>` :
      `<span class="dim">(no answer yet: it was still thinking when it reached icecore's reply length limit. Untick "let it think first", or ask something shorter.)</span>`) : "";
    const think = m.thinking ? `<details class="think" data-nonum><summary>Its thinking</summary><div>${esc(m.thinking)}</div></details>` : "";
    return `<div style="margin:6px 0 10px"><b style="color:var(--exp)">Model</b> <span style="white-space:pre-wrap" data-nonum>${esc(m.content)}</span>${note}${think}
      <div class="dim" style="font-size:12px">${t.predicted_per_second !== undefined ? `writing ${ms(t.predicted_per_second.toFixed(1) + " tokens/s", how + ": predicted_per_second (" + t.predicted_n + " tokens in " + (t.predicted_ms / 1000).toFixed(2) + " s)")} ·
        reading ${ms(t.prompt_per_second.toFixed(1) + " tokens/s", how + ": prompt_per_second (" + t.prompt_n + " tokens)")} ·
        ${ms(fmt(t.predicted_n) + " tokens", how + ": predicted_n")}` : ""}</div></div>`;
  }).join("") || `<p class="dim">Load the model, then say hello.</p>`;
  c.scrollTop = c.scrollHeight;
}
function send() {
  const v = $("#lv-in").value.trim();
  if (!v) return;
  $("#lv-in").value = "";
  LIVE.msgs.push({ role: "user", content: v });
  drawChat();
  $("#lv-send").disabled = true;
  const think = !!($("#lv-think") && $("#lv-think").checked);
  API.post("/api/live/chat", { messages: LIVE.msgs.map(m => ({ role: m.role, content: m.content })), think }).then(r => {
    const ch = r.choices[0], msg = ch.message;
    // llama-server puts a thinking model's thinking in reasoning_content and the answer in content
    LIVE.msgs.push({ role: "assistant", content: (msg.content || "").trim(), thinking: (msg.reasoning_content || "").trim(),
      cut: ch.finish_reason === "length" });
    LIVE.replies[LIVE.msgs.length - 1] = r;
    drawChat();
  }).catch(e => { LIVE.msgs.push({ role: "assistant", content: "(error: " + e.message + ")" }); drawChat(); })
    .finally(() => { if ($("#lv-send")) $("#lv-send").disabled = false; });
}
function pollMetrics() {
  if (CURRENT_ROUTE.view !== "live") return;
  API.get("/api/live/metrics").then(m => {
    const g = m.gpu;
    const el = $("#lv-gpu");
    if (!el) return;
    if (!g || !g.length) { el.innerHTML = `<div>Card</div><div>${na("this machine reports no live card readings (they come from NVIDIA's driver only)")}</div>`; return; }
    el.innerHTML = g.map(c => `<div style="grid-column:1/-1;font-weight:600">${nm(esc(c.name && c.name.value !== undefined ? c.name.value : c.name || "card"), "the card's name, from NVIDIA's driver (NVML)")}</div>
      <div>memory in use</div><div>${mval("used_mib", c.used_mib)}</div>
      <div>memory total</div><div>${mval("total_mib", c.total_mib)}</div>
      <div>busy</div><div>${mval("busy_pct", c.busy_pct)}</div>
      <div>temperature</div><div>${mval("temp_c", c.temp_c)}</div>`).join("") +
      `<div>read at</div><div>${ms(esc(m.time), "this PC's clock when the reading was taken")}</div>`;
  }).catch(() => {});
}
