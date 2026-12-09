"use strict";
// Floor 11, the inspector: not "does it look nice" but "measured against a fixed list, does it pass". Two tests, both
// run by icecore-probe's `eval` command on this PC (POST /api/eval, a helper job):
//   1. surprise on a fixed text: at every word, the model's chance for the word that really comes next (its full
//      softmax, temperature 1). Surprise = -ln(chance); perplexity = e^(mean surprise). Lower: the text surprised it less.
//   2. a small question set with known answers: each question in the model's own chat template, thinking off, answered
//      greedily (the top word every time, so runs and files compare), graded by the helper (the answer contains the
//      known answer), and the known answer also scored word by word as if the model had written it.
// The same set can run on two files side by side: a quant against its bigger sibling.
// Self-contained: registerFloor(11, ...) lets the cutaway building open it as a room at #/floor/11.

const EV = { el: null, id2: "", busy: false, err: "", res: null, tok: -1, prog: "" };
const EV_SRC = {
  cmd: "probe/icecore-probe.cpp:2243-2476 (cmd_eval: perplexity on the text, greedy answers, the known answers scored)",
  grade: "helper/icecore/probe.py:186-193 (grade: the answer contains the known answer as whole words, ignoring case and punctuation)",
  route: "helper/icecore/api.py:304-327 (eval_job, POST /api/eval: the same job on each file, one after the other, placed like a trace)",
};
// the fixed list: one short text written for icecore, and questions whose answers are single, well-known words
const EV_SET = {
  text: "Water is one of the few things that grows lighter when it freezes. As it cools, its molecules slow down and " +
    "hold on to each other in a loose, open pattern of rings. That pattern takes up more room than liquid water, so ice " +
    "is less dense and floats. A lake freezes from the top down, and the layer of ice on the surface keeps the water " +
    "below from losing its heat too quickly. Fish and plants can live through the winter in the dark, cold water under it.",
  questions: [
    { id: "q1", ask: "What is the capital of France? Answer with one word.", answer: "Paris" },
    { id: "q2", ask: "What is the opposite of hot? Answer with one word.", answer: "cold" },
    { id: "q3", ask: "Frozen water is called what? Answer with one word.", answer: "ice" },
    { id: "q4", ask: "Which planet do people live on? Answer with one word.", answer: "Earth" },
    { id: "q5", ask: "Who wrote the play Hamlet? Answer with the surname only.", answer: "Shakespeare" },
    { id: "q6", ask: "What is the largest ocean on Earth? Answer with one word.", answer: "Pacific" },
    { id: "q7", ask: "What language is mostly spoken in Brazil? Answer with one word.", answer: "Portuguese" },
    { id: "q8", ask: "What gas do plants take in from the air to make food? Answer in a few words.", answer: "carbon dioxide" },
  ],
};
const evWord = s => `<span data-nonum="word">${esc(s)}</span>`;
const evVis = t => !t ? "" : t.piece_hex ? "◦" : esc(t.piece).replace(/\n/g, "↵");
const evName = id => { const m = ((STATE.models && STATE.models.models) || []).find(x => x.id === id); return m ? (m.name || m.file || id) : id; };
const evHow = "icecore-probe's eval on this PC (" + EV_SRC.cmd + ")";

function evalsRoom(el) {
  EV.el = el;
  el.classList.add("ev-room");
  const intro = `<h1>The inspector</h1><p class="lead">Looks aren't the test. The inspector holds a fixed list, and the model either
    passes or it doesn't. Two checks: how <b>surprised</b> the model is by a plain paragraph, word by word, and a short
    <b>question set</b> with known answers. Run the same list on two files and you see what a smaller quant really costs.</p>`;
  if (!API.online || !STATE.modelId) { el.innerHTML = intro + needsHelper("the inspector's checks") + evSetCard(); return; }
  const others = ((STATE.models && STATE.models.models) || []).filter(m => m.id !== STATE.modelId);
  el.innerHTML = intro + `
    <div class="ev-ask">
      <span class="ev-file a">${mname()}</span>
      <label for="ev-b" class="ev-lab">against</label>
      <select id="ev-b" aria-label="A second file to compare"><option value="">nothing (one file)</option>${others.map(m => `<option value="${esc(m.id)}"${m.id === EV.id2 ? " selected" : ""}>${nm(esc(m.name || m.file || m.id))}</option>`).join("")}</select>
      <button class="primary" id="ev-go">Run the inspection</button>
      <span id="ev-st" class="ev-st"></span>
    </div>
    <div id="ev-out"></div>`;
  $("#ev-b", el).onchange = e => { EV.id2 = e.target.value; };
  $("#ev-go", el).onclick = evRun;
  evStatus();
  if (EV.res) evDraw(); else $("#ev-out", el).innerHTML = evSetCard();
}

async function evRun() {
  if (EV.busy) return;
  EV.busy = true; EV.err = ""; evStatus();
  try {
    const job = await API.post("/api/eval", { id: STATE.modelId, id2: EV.id2 || null, text: EV_SET.text, questions: EV_SET.questions, max: 32 });
    EV.res = await pollJob(job);
  } catch (e) { EV.err = e.message; }
  EV.busy = false;
  if (EV.el) { evStatus(); if (EV.res) evDraw(); }
}
function evStatus() {
  const s = EV.el && $("#ev-st", EV.el); if (!s) return;
  s.innerHTML = EV.busy ? `<span class="pulse">llama.cpp is loading ${EV.id2 ? "each file in turn" : "the file"}, reading the text and answering the questions…</span>`
    : EV.err ? `<span class="err">${esc(EV.err)}</span>` : "";
}

// what the inspector checks, before any run
function evSetCard() {
  return `<div class="card"><div class="ev-h">The list</div>
    <p class="ev-text" data-nonum="word">${esc(EV_SET.text)}</p>
    <ol class="ev-qs">${EV_SET.questions.map(q => `<li>${evWord(q.ask)} <span class="dim">known answer:</span> <b>${evWord(q.answer)}</b></li>`).join("")}</ol>
    <p class="dim ev-small">The text and the questions were written for icecore, so they can't have been learnt word for word. Every file gets exactly the same list.</p></div>`;
}

function evDraw() {
  const el = EV.el, R = EV.res; if (!el || !R) return;
  const runs = R.runs, two = runs.length > 1;
  const name = i => i === 0 ? mname() : nm(esc(evName(R.ids[1])));
  const ppl = r => r.perplexity;
  const score = r => (r.questions || []).filter(q => q.passed).length;
  $("#ev-out", el).innerHTML = `
    <div class="ev-cards">${runs.map((r, i) => `<div class="card ev-score ${i ? "b" : "a"}">
      <div class="ev-who">${name(i)}</div>
      <div class="ev-nums">
        <div><span class="ev-big">${ppl(r) ? ms(ppl(r).ppl.toFixed(2), `perplexity: e^(${ppl(r).nll_mean.toFixed(4)} mean surprise over ${ppl(r).scored} words), ${evHow}`) : na("no text was scored")}</span><small>perplexity on the text</small></div>
        <div><span class="ev-big">${wk(`${score(r)} / ${r.questions.length}`, `questions whose greedy answer contains the known answer (${EV_SRC.grade})`)}</span><small>questions passed</small></div>
      </div></div>`).join("")}</div>
    <div class="card"><div class="ev-h">Surprise, word by word <span class="dim">brighter is more surprised · hover a word${two ? " · top row the first file, bottom row the second" : ""}</span></div>
      ${runs.map((r, i) => r.perplexity ? `<div class="ev-strip ${i ? "b" : "a"}">${r.perplexity.tokens.map((t, k) => t.nll == null ? `<span class="ev-t start" data-nonum="word">${evVis(t)}</span>`
        : `<span class="ev-t" data-k="${k}" data-nonum="word" style="--s:${Math.min(1, t.nll / 8).toFixed(3)}"
          data-tip="${esc(`<b>${evVis(t)}</b><br>chance ${(t.p * 100).toFixed(2)}% · surprise ${t.nll.toFixed(2)} · rank ${t.rank + 1}<br>it expected: ${t.top.map(x => evVis(x) + " " + (x.p * 100).toFixed(1) + "%").join(", ")}<br>${evHow}`)}">${evVis(t)}</span>`).join("")}</div>` : "").join("")}
    </div>
    <div class="card"><div class="ev-h">The question set <span class="dim">thinking off, greedy, at most ${runs[0].settings ? ms(String(runs[0].settings.max), "the most words each answer may write, " + evHow) : ""} words</span></div>
      <table class="ev-table"><tr><th>Question</th><th>Known</th>${runs.map((r, i) => `<th>${name(i)}</th>`).join("")}</tr>
      ${EV_SET.questions.map(q => `<tr><td>${evWord(q.ask)}</td><td><b>${evWord(q.answer)}</b></td>${runs.map(r => { const x = (r.questions || []).find(y => y.id === q.id);
        if (!x) return `<td>${na("this file gave no answer")}</td>`;
        const k = x.known;
        return `<td><span class="ev-pass ${x.passed ? "ok" : "no"}" data-tip="${esc(x.grade_how)}">${x.passed ? "pass" : "fail"}</span> ${evWord((x.answer || "").trim().slice(0, 80) || "∅")}
          ${k ? `<div class="dim ev-small">the known answer's chance: ${ms((k.p_all * 100).toFixed(k.p_all > 0.01 ? 1 : 4) + "%", "the chances of its words multiplied, read as if the model had written it (" + esc(k.split_how) + "), " + evHow)}</div>` : ""}</td>`; }).join("")}</tr>`).join("")}
      </table>
      <p class="dim ev-small">Grading: <code>${esc(EV_SRC.grade)}</code>. Found in the code: <code>${esc(EV_SRC.cmd)}</code>; <code>${esc(EV_SRC.route)}</code>.</p></div>`;
  // hovering a word lights the same word in the other row
  $$(".ev-t[data-k]", el).forEach(t => { t.onmouseenter = () => $$(`.ev-t[data-k="${t.dataset.k}"]`, el).forEach(x => x.classList.add("hl")); t.onmouseleave = () => $$(".ev-t.hl", el).forEach(x => x.classList.remove("hl")); });
}

function evStop() { EV.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(11, { room: el => evalsRoom(el), stop: evStop, state: "shown" });
}
