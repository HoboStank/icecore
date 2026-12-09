"use strict";
// Floor 9, helpers in the shop: retrieval, tool calls and agents. None of them changes the model. All a helper does is
// put more words in the envelope: notes pasted in, a call the model writes, a result sent back. This room runs one
// question four ways through Live (POST /api/live/ask, each answer streamed and its "done" event read):
//   1. alone: the question by itself;
//   2. the filing cabinet (retrieval): the page scores every note against the question by shared words and pastes the
//      best three into the envelope, before the model sees anything;
//   3. the calculator (a tool call): the model is told it may write "CALC: <sum>"; the page works the sum out and sends
//      back "RESULT: <answer>", and the model goes on;
//   4. the agent: a loop with both helpers (LOOKUP and CALC), for at most HL_STEPS steps.
// Every number is Live's own: the envelope's length (prompt_tokens), how much of it the notepad already held
// (reused_tokens), the new words read and written, and the bytes llama.cpp holds for the notepad (state_bytes).
// The notes are made up for this room (a small ice shop), so the model cannot know them from its training.
// Self-contained: registerFloor(9, ...) lets the cutaway building open it as a room at #/floor/9.

const HL = { el: null, q: 0, own: "", busy: false, err: "", runs: {}, cur: "", sel: null };
const HL_STEPS = 5, HL_MAX = 320, HL_TOP = 3;
const HL_SRC = {
  ask: "helper/icecore/live.py:264-300 (ask: the messages go to the probe as they are)",
  done: "probe/icecore-probe.cpp:2451-2467 (the done event: prompt_tokens, reused_tokens, the notepad's state_bytes, read and write timing)",
  greedy: "probe/icecore-probe.cpp:2292 and 2405 (no temp sent: temperature 0, the greedy sampler)",
  kv: "web/src/floor_kv.js:31-64 (kvShape and kvBytes: the notepad's size worked out from the file's own key and value tables)",
};
const HL_NOTES = [
  "The Fjord Street ice shop sells 487 blocks of ice on an average winter day.",
  "Winter at the Fjord Street shop lasts 113 days, from the first frost to the thaw.",
  "Each block of ice at the Fjord Street shop costs 3.75 kroner.",
  "The harbour ice shop sells 212 blocks a day, but only in summer.",
  "Blocks are cut from the lake when the ice is at least 40 centimetres thick.",
  "The Fjord Street shop opens at seven in the morning and closes at four in the afternoon.",
  "A block of lake ice weighs about 25 kilograms.",
  "The shop's ice house keeps blocks frozen for up to five months under sawdust.",
];
// each question's true answer is worked out here from the notes, so the grade is not a guess
const HL_QS = [
  { ask: "How many blocks of ice does the Fjord Street shop sell in one whole winter?", truth: 487 * 113,
    how: "487 blocks a day (note 1) × 113 days (note 2)" },
  { ask: "How much money does the Fjord Street shop take in from ice blocks on one winter day?", truth: 487 * 3.75,
    how: "487 blocks a day (note 1) × 3.75 kroner a block (note 3)" },
  { ask: "What is 48,213 × 7,951?", truth: 48213 * 7951, how: "48,213 × 7,951, worked out by the page" },
];
const HL_MODES = [
  { id: "alone", name: "Alone", an: "just the question", c: "hl-c0" },
  { id: "cabinet", name: "The filing cabinet", an: "retrieval: the best notes pasted in first", c: "hl-c1" },
  { id: "calc", name: "The calculator", an: "a tool call: CALC, then the result sent back", c: "hl-c2" },
  { id: "agent", name: "The agent", an: "a loop with both: LOOKUP and CALC, step by step", c: "hl-c3" },
];
const HL_RULES = {
  calc: "You have a calculator. To work out any arithmetic, write one line of the form\nCALC: <expression>\n" +
    "and stop. The result comes back in a message that starts with RESULT. When you know the answer, write it as\nANSWER: <answer>",
  agent: "You have two helpers. To look something up in the shop's notes, write one line of the form\nLOOKUP: <a few words>\n" +
    "To work out arithmetic, write one line of the form\nCALC: <expression>\nAfter either one, stop: the result comes back in a " +
    "message that starts with RESULT. Use one helper at a time. When you know the answer, write it as\nANSWER: <answer>",
};
const hlWord = s => `<span data-nonum="word">${esc(s)}</span>`;
const hlQ = () => HL.q < 0 ? { ask: HL.own, truth: null, how: "" } : HL_QS[HL.q];

// ---- the filing cabinet: notes scored by the words they share with the question ----
const HL_STOP = new Set("a an the of in on at to for from by is are was be it its this that and or but with how what which who many much does do one whole each about up".split(" "));
const hlWords = t => new Set(t.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").split(/\s+/)
  .filter(w => w && !HL_STOP.has(w)).map(w => w.length > 3 && w.endsWith("s") ? w.slice(0, -1) : w));
function hlScore(query) {
  const q = hlWords(query);
  return HL_NOTES.map((n, i) => { const s = [...hlWords(n)].filter(w => q.has(w)); return { i, n, score: s.length, shared: s }; })
    .sort((a, b) => b.score - a.score || a.i - b.i);
}
const hlNotesText = picks => picks.map(p => `Note ${p.i + 1}: ${p.n}`).join("\n");

// ---- the calculator: + - × ÷ and brackets, nothing else (no eval) ----
function hlCalc(expr) {
  const s = expr.replace(/(\d),(?=\d{3}\b)/g, "$1").replace(/[×x]/g, "*").replace(/÷/g, "/").replace(/\s+/g, "");
  let i = 0;
  const num = () => { const m = /^\d+(\.\d+)?/.exec(s.slice(i)); if (!m) throw new Error("not a number at “" + s.slice(i, i + 8) + "”"); i += m[0].length; return parseFloat(m[0]); };
  const atom = () => { if (s[i] === "(") { i++; const v = sum(); if (s[i++] !== ")") throw new Error("a bracket is not closed"); return v; }
    if (s[i] === "-") { i++; return -atom(); } return num(); };
  const prod = () => { let v = atom(); while (s[i] === "*" || s[i] === "/") { const o = s[i++]; const w = atom(); v = o === "*" ? v * w : v / w; } return v; };
  const sum = () => { let v = prod(); while (s[i] === "+" || s[i] === "-") { const o = s[i++]; const w = prod(); v = o === "+" ? v + w : v - w; } return v; };
  const v = sum();
  if (i !== s.length) throw new Error("the calculator only knows numbers, + − × ÷ and brackets");
  return Math.round(v * 1e6) / 1e6;
}
const hlNum = v => v.toLocaleString("en-US", { maximumFractionDigits: 6 });
function hlGrade(text, truth) {
  if (truth == null) return null;
  const flat = (text || "").replace(/(\d)[,\s](?=\d{3}\b)/g, "$1");
  const want = String(Math.round(truth * 100) / 100);
  return new RegExp("(^|[^\\d.])" + want.replace(".", "\\.") + "(?![\\d])").test(flat) ||
    (want.includes(".") ? false : new RegExp("(^|[^\\d.])" + want + "\\.0+(?!\\d)").test(flat));
}

// ---- one Live answer: resolves with the done event and the words written ----
function hlAsk(messages) {
  return new Promise((resolve, reject) => {
    API.post("/api/live/ask", { messages, think: false, max: HL_MAX }).then(r => {
      const es = new EventSource("/api/live/stream?answer=" + encodeURIComponent(r.answer));
      let done = null;
      es.onmessage = m => { const ev = JSON.parse(m.data); if (ev.event === "done") done = ev; else if (ev.event === "error") { es.close(); reject(new Error(ev.error)); } };
      es.addEventListener("end", () => { es.close(); done ? resolve(done) : reject(new Error("the answer ended without a done event")); });
      es.addEventListener("failed", m => { es.close(); reject(new Error(JSON.parse(m.data).error)); });
    }).catch(reject);
  });
}

// ---- a run: one mode, as many steps as it takes ----
async function hlRunMode(mode) {
  const q = hlQ(), run = HL.runs[mode] = { mode, steps: [], final: "", reason: "", error: "", picks: null };
  const msgs = [];
  if (HL_RULES[mode]) msgs.push({ role: "system", content: HL_RULES[mode] });
  let user = q.ask;
  if (mode === "cabinet") {
    run.picks = hlScore(q.ask).slice(0, HL_TOP).filter(p => p.score > 0);   // a note that shares no word is not pasted
    if (run.picks.length) user = "Use these notes from the shop:\n" + hlNotesText(run.picks) + "\n\nQuestion: " + q.ask;
  }
  msgs.push({ role: "user", content: user });
  hlDraw();
  for (let k = 0; k < (mode === "calc" || mode === "agent" ? HL_STEPS : 1); k++) {
    const d = await hlAsk(msgs.slice());
    const text = d.text || "";
    const st = { d, text, call: null, arg: "", result: "", kept: text, cut: 0, sent: msgs.map(m => m.role).join(" ") };
    run.steps.push(st);
    const m = mode === "calc" || mode === "agent" ? /^[ \t>*`]*(LOOKUP|CALC|ANSWER)[ \t*`]*:[ \t]*(.+)$/im.exec(text) : null;
    if (!m || m[1].toUpperCase() === "ANSWER" || (m[1].toUpperCase() === "LOOKUP" && mode !== "agent")) {
      run.final = m && m[1].toUpperCase() === "ANSWER" ? m[2].trim() : text.trim();
      run.reason = m && m[1].toUpperCase() === "ANSWER" ? "it wrote ANSWER" : d.reason === "max" ? `it stopped at the word limit (${rd(fmt(HL_MAX) + " tokens", "the max this room sends with each Live answer")})`
        : mode === "alone" || mode === "cabinet" ? "it finished its answer" : "it answered without a helper";
      hlDraw(); return;
    }
    st.call = m[1].toUpperCase(); st.arg = m[2].trim();
    // a tool runner keeps the model's words up to the end of the call line, and drops what it wrote after it
    const end = m.index + m[0].length;
    st.kept = text.slice(0, end); st.cut = text.length - end;
    if (st.call === "CALC") {
      try { st.result = hlNum(hlCalc(st.arg)); } catch (e) { st.result = "error: " + e.message; }
    } else {
      st.picks = hlScore(st.arg).slice(0, HL_TOP).filter(p => p.score > 0);   // as many notes as the cabinet pastes
      st.result = st.picks.length ? hlNotesText(st.picks) : "no note matches those words";
    }
    msgs.push({ role: "assistant", content: st.kept }, { role: "user", content: "RESULT: " + st.result });
    hlDraw();
  }
  run.reason = `the step limit (${rd(fmt(HL_STEPS), "the most Live answers one run may take")}) was reached`;
  run.final = run.steps.length ? run.steps[run.steps.length - 1].text.trim() : "";
  hlDraw();
}

async function hlRunAll() {
  if (HL.busy) return;
  if (HL.q < 0) HL.own = ($("#hl-own", HL.el) || {}).value || HL.own;
  if (!hlQ().ask.trim()) return;
  HL.busy = true; HL.err = ""; HL.runs = {}; HL.sel = null;
  hlStatus();
  try {
    for (const m of HL_MODES) { HL.cur = m.id; hlStatus(); await hlRunMode(m.id); }
  } catch (e) { HL.err = e.message; }
  HL.busy = false; HL.cur = "";
  hlStatus(); hlDraw();
}

function helpersRoom(el) {
  HL.el = el;
  el.classList.add("hl-room");
  const intro = `<h1>Helpers in the shop</h1><p class="lead">Retrieval, tools and agents don't change the model. A helper can only do
    one thing: put more words in the envelope. One fetches notes from a filing cabinet, one works a calculator, and an agent
    is a loop that lets the model call them in turn. Run one question four ways and see what each helper adds, and what it
    costs on the notepad.</p>`;
  const live = typeof lxOn === "function" && lxOn();
  el.innerHTML = intro + `
    <div class="hl-top">
      <div class="card hl-cab"><div class="hl-h">The filing cabinet <span class="dim">made-up notes about a small ice shop, so the model can't already know them</span></div>
        <ol id="hl-notes" class="hl-notes"></ol></div>
      <div class="card hl-ask">
        <div class="hl-h">The question</div>
        <div class="hl-qs">${HL_QS.map((q, i) => `<label><input type="radio" name="hl-q" value="${i}"${HL.q === i ? " checked" : ""}> <span data-nonum="word">${esc(q.ask)}</span></label>`).join("")}
          <label><input type="radio" name="hl-q" value="-1"${HL.q < 0 ? " checked" : ""}> your own: <input id="hl-own" type="text" value="${esc(HL.own)}" placeholder="ask anything"></label></div>
        <div class="hl-go">${!API.online || !STATE.modelId ? needsHelper("the helpers") :
          live ? `<button class="primary" id="hl-run">Run it four ways</button>` :
          `<button class="primary" id="hl-on">Turn Live on</button> <span class="dim">the helpers run on the model Live has loaded</span>`}
          <span id="hl-st" class="hl-st"></span></div>
        <p class="hl-small" id="hl-truth"></p>
      </div>
    </div>
    <div id="hl-out"></div>`;
  for (const r of el.querySelectorAll("input[name=hl-q]")) r.onchange = () => { HL.q = +r.value; hlNotes(); hlTruth(); };
  const own = $("#hl-own", el); own.oninput = () => { HL.own = own.value; HL.q = -1; el.querySelector("input[name=hl-q][value='-1']").checked = true; hlNotes(); hlTruth(); };
  const run = $("#hl-run", el); if (run) run.onclick = hlRunAll;
  const on = $("#hl-on", el); if (on) on.onclick = async () => { await lxSwitch(true); if (HL.el) helpersRoom(HL.el); };
  hlNotes(); hlTruth(); hlStatus(); hlDraw();
}
function hlNotes() {
  const box = HL.el && $("#hl-notes", HL.el); if (!box) return;
  const sc = hlScore(hlQ().ask), top = new Set(sc.slice(0, HL_TOP).filter(s => s.score).map(s => s.i));
  const by = {}; for (const s of sc) by[s.i] = s;
  box.innerHTML = HL_NOTES.map((n, i) => `<li class="${top.has(i) ? "on" : ""}"><span data-nonum="word">${esc(n)}</span>
    <b data-tip="${esc(by[i].shared.length ? "words shared with the question: " + by[i].shared.join(", ") : "no words shared with the question")}">${wk(fmt(by[i].score), "words this note shares with the question (small words like “the” left out, a plural s dropped)")}</b></li>`).join("");
}
function hlTruth() {
  const p = HL.el && $("#hl-truth", HL.el), q = hlQ(); if (!p) return;
  p.innerHTML = q.truth == null ? "Your own question has no answer worked out, so it isn't graded."
    : `The right answer: ${wk(hlNum(q.truth), q.how)}. An answer passes if it contains that number.`;
}
function hlStatus() {
  const s = HL.el && $("#hl-st", HL.el); if (!s) return;
  const m = HL_MODES.find(x => x.id === HL.cur), r = HL.runs[HL.cur];
  s.innerHTML = HL.busy ? `<span class="pulse">${m ? esc(m.name) : ""}: step ${r ? r.steps.length + 1 : 1}…</span>` : HL.err ? `<span class="warn">${esc(HL.err)}</span>` : "";
}

// ---- the four lanes, step by step, and the bill ----
function hlDraw() {
  const out = HL.el && $("#hl-out", HL.el); if (!out) return;
  const runs = HL_MODES.map(m => HL.runs[m.id]).filter(Boolean);
  if (!runs.length) { out.innerHTML = ""; return; }
  let maxEnv = 1;
  for (const r of runs) for (const s of r.steps) maxEnv = Math.max(maxEnv, s.d.prompt_tokens + s.d.write.tokens);
  const sh = typeof kvShape === "function" ? kvShape(M) : null;
  out.innerHTML = `<div class="hl-lanes">${HL_MODES.map(m => hlLane(m, HL.runs[m.id], maxEnv)).join("")}</div>
    ${hlBill(runs, sh)}
    <div class="hl-key" data-nonum="label"><span><i class="hl-reused"></i>already on the notepad</span><span><i class="hl-read"></i>read new</span><span><i class="hl-wrote"></i>written</span></div>
    <p class="hl-small">Found in the code: ${Object.values(HL_SRC).map(s => `<code data-nonum="code">${esc(s)}</code>`).join("; ")}. Every step is written greedily (no temperature is sent,
      so Live takes the top word every time), so a run comes out the same each time.</p>`;
  for (const b of out.querySelectorAll(".hl-step")) b.onclick = () => { HL.sel = HL.sel === b.dataset.k ? null : b.dataset.k; hlDraw(); };
}
function hlLane(m, run, maxEnv) {
  if (!run) return `<div class="card hl-lane ${m.c} wait"><div class="hl-ln"><b>${esc(m.name)}</b><span>${esc(m.an)}</span></div><p class="hl-small">waiting</p></div>`;
  const q = hlQ(), ok = run.reason ? hlGrade(run.final, q.truth) : null;
  return `<div class="card hl-lane ${m.c}"><div class="hl-ln"><b>${esc(m.name)}</b><span>${esc(m.an)}</span></div>
    ${run.picks && !run.picks.length ? `<div class="hl-pasted">no note shares a word with the question: nothing was pasted</div>` : ""}
    ${run.picks && run.picks.length ? `<div class="hl-pasted">pasted in first: ${run.picks.map(p => `note ${rd(fmt(p.i + 1), "the note's number in the cabinet")}`).join(", ")}</div>` : ""}
    ${run.steps.map((s, k) => {
      const d = s.d, key = m.id + ":" + k, open = HL.sel === key;
      const w = x => (x / maxEnv * 100).toFixed(2) + "%";
      return `<div class="hl-step${open ? " open" : ""}" data-k="${esc(key)}">
        <div class="hl-sh"><span data-nonum="label">step ${k + 1}</span>
          <span>envelope ${ms(fmt(d.prompt_tokens), "prompt_tokens in Live's done event: the whole envelope this step, in tokens")}</span></div>
        <div class="hl-bar"><i class="hl-reused" style="width:${w(d.reused_tokens)}"></i><i class="hl-read" style="width:${w(d.prompt_tokens - d.reused_tokens)}"></i><i class="hl-wrote" style="width:${w(d.write.tokens)}"></i></div>
        ${s.call ? `<div class="hl-call"><code data-nonum="code">${esc(s.call)}: ${esc(s.arg)}</code> <span class="hl-res">→ ${s.call === "CALC" && !s.result.startsWith("error") ? wk(s.result, "worked out by the page's own calculator: numbers, + − × ÷ and brackets") : `<span data-nonum="word">${esc(s.result.split("\n").join(" · "))}</span>`}</span></div>` : ""}
        ${open ? `<div class="hl-det">
          <div>${ms(fmt(d.reused_tokens), "reused_tokens: tokens of this envelope the notepad already held from the step before")} already on the notepad,
            ${ms(fmt(d.read.tokens), "read.tokens: the new tokens llama.cpp read this step")} read new in ${ms(fmt(Math.round(d.read.decode_ms)) + " ms", "read.decode_ms")},
            ${ms(fmt(d.write.tokens), "write.tokens")} written in ${ms(fmt(Math.round(d.write.decode_ms)) + " ms", "write.decode_ms")}.</div>
          <pre class="hl-text" data-nonum="word">${esc(s.text)}</pre>
          ${s.cut ? `<div class="hl-small">${ms(fmt(s.cut), "characters after the call line, dropped before the result went back")} characters written after the call were thrown away: a tool runner keeps only up to the call.</div>` : ""}</div>` : ""}
      </div>`;
    }).join("")}
    ${run.reason ? `<div class="hl-final ${ok === true ? "pass" : ok === false ? "fail" : ""}"><span data-nonum="label">${ok === true ? "✓ right" : ok === false ? "✗ wrong" : "answer"}</span>
      <span data-nonum="word">${esc(run.final.slice(0, 220))}</span><small>${run.reason}</small></div>` : ""}
  </div>`;
}
function hlBill(runs, sh) {
  const rows = runs.filter(r => r.steps.length).map(r => {
    const m = HL_MODES.find(x => x.id === r.mode), last = r.steps[r.steps.length - 1].d;
    const read = r.steps.reduce((a, s) => a + s.d.read.tokens, 0), wrote = r.steps.reduce((a, s) => a + s.d.write.tokens, 0);
    const ms_ = r.steps.reduce((a, s) => a + s.d.read.decode_ms + s.d.write.decode_ms, 0);
    const cells = last.memory.pos_max + 1;
    const wkB = sh && sh.known ? kvBytes(sh, cells) : null;
    return `<tr><td><b>${esc(m.name)}</b></td><td>${ms(fmt(r.steps.length), "Live answers this run took")}</td>
      <td>${ms(fmt(last.prompt_tokens), "prompt_tokens at the last step")}</td><td>${ms(fmt(read), "read.tokens, added over the steps")}</td>
      <td>${ms(fmt(wrote), "write.tokens, added over the steps")}</td>
      <td>${ms(kvB(last.memory.state_bytes), "state_bytes in the last done event: what llama.cpp holds for the notepad (llama_state_seq_get_size)")}${wkB != null ? ` <span class="dim">(${wk(kvB(wkB), kvBytesSum(sh, cells))} worked out)</span>` : ""}</td>
      <td>${ms(fmt(Math.round(ms_)) + " ms", "read.decode_ms + write.decode_ms, added over the steps")}</td></tr>`;
  });
  return `<div class="card hl-bill"><div class="hl-h">The bill <span class="dim">what each helper cost, all from Live's own reports</span></div>
    <table class="hl-tab"><thead><tr><th>helper</th><th>steps</th><th>envelope at the end</th><th>read</th><th>written</th><th>notepad</th><th>model time</th></tr></thead>
    <tbody>${rows.join("")}</tbody></table>
    <p class="hl-small">Click a step to see what the model wrote. Each step sends the whole conversation again, but the notepad keeps what it already
      read, so only the new part is read: the light part of each bar.</p></div>`;
}

function hlStop() { HL.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(9, { room: el => helpersRoom(el), stop: hlStop, state: "shown" });
}
