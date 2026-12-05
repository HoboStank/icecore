"use strict";
// Quiz: questions built from the open model's own file. Every right answer is read or worked out from the header;
// the wrong options are simple, stated changes of the right one (half, double, ...), never random numbers.

function quizBank() {
  const Q = [];
  const near = (v, f = fmt) => [v, v * 2, Math.max(1, Math.round(v / 2)), v + (v >= 8 ? Math.round(v / 4) : 1)].map(f);
  const add = (q, right, wrong, why, show, how) => {
    const opts = [right, ...wrong.filter(w => w !== right)].slice(0, 4);
    if (new Set(opts).size === opts.length && opts.length >= 3) Q.push({ q, opts, right, why, show, how });
  };
  const nL = M.layers.length;
  add(`How many layers does ${mname()} have?`, fmt(nL), near(nL).slice(1), `The header says ${M.KN("block_count")} = ${nL}.`, "#/model", "header key " + M.KN("block_count"));
  if (M.embd) add("How many numbers describe each word inside the model?", fmt(M.embd), near(M.embd).slice(1),
    `${M.KN("embedding_length")} = ${M.embd}: every word is a list of that many numbers.`, "#/model/embed", "header key " + M.KN("embedding_length"));
  if (M.vocab) add("How many different tokens can it read and write?", fmt(M.vocab), near(M.vocab).slice(1),
    `The tokenizer's list holds ${fmt(M.vocab)} tokens.`, "#/model/tokenizer", M.vocabHow);
  const big = M.tensors.reduce((a, t) => t.bytes > a.bytes ? t : a, M.tensors[0]);
  const others = M.tensors.filter(t => t !== big).sort((a, b) => b.bytes - a.bytes).slice(0, 3).map(t => t.name);
  add("Which table is the biggest in the file?", big.name, others, `${big.name} holds ${fmtBytes(big.bytes)}, more than any other table.`,
    /^blk\.(\d+)/.test(big.name) ? `#/layer/${/^blk\.(\d+)/.exec(big.name)[1]}` : "#/model", "the tensor table's sizes, compared");
  const types = Object.entries(M.typeStats).sort((a, b) => b[1].bytes - a[1].bytes);
  if (types.length >= 3) add("Which storage type holds most of the file's bytes?", types[0][0], types.slice(1, 4).map(t => t[0]),
    `${types[0][0]} tables hold ${fmtBytes(types[0][1].bytes)} of ${fmtBytes(M.totalBytes)}.`, "#/storage", "the tensor table's sizes, added up per type");
  const bt = types[0];
  if (bt) {
    const bits = (bt[1].bytes * 8 / bt[1].n);
    add(`About how many bits does one ${bt[0]} number take?`, bits.toFixed(2), [bits * 2, bits / 2, bits + 2].map(x => x.toFixed(2)),
      `${fmt(bt[1].bytes)} bytes × 8 ÷ ${fmt(bt[1].n)} numbers = ${bits.toFixed(2)} bits.`, "#/storage", "worked out from the tensor table");
  }
  if (M.moe) {
    add("How many experts does each mixture-of-experts layer have?", fmt(M.moe.nExpert), near(M.moe.nExpert).slice(1),
      `${M.KN("expert_count")} = ${M.moe.nExpert}.`, `#/layer/${M.layers.findIndex(L => L.ffn === "experts")}/part/experts`, "header key " + M.KN("expert_count"));
    if (M.moe.nUsed) add("How many experts wake up for each word?", fmt(M.moe.nUsed), near(M.moe.nUsed).slice(1),
      `${M.KN("expert_used_count")} = ${M.moe.nUsed}: the router picks that many.`, `#/layer/${M.layers.findIndex(L => L.ffn === "experts")}/part/router`, "header key " + M.KN("expert_used_count"));
  } else {
    add("Does every word use every number in this model?", "Yes: it is a dense model", ["No: it has experts", "No: only the last layer", "Only for long texts"],
      "No layer has expert tables (ffn_*_exps), so every word goes through every table.", "#/layer/0", "the tensor names: no ffn_*_exps tables");
  }
  if (M.nHead && M.nHeadKV && M.nHead !== M.nHeadKV) add("How many question (query) heads share one key/value head?", fmt(M.nHead / M.nHeadKV),
    near(M.nHead / M.nHeadKV).slice(1), `${M.nHead} query heads ÷ ${M.nHeadKV} key/value heads.`, `#/layer/${M.layers.findIndex(L => L.mixer === "attention")}/part/attention`, "worked out from the header");
  if (M.ctx) add("What is the longest text (in tokens) the model was built for?", fmt(M.ctx), near(M.ctx).slice(1), `${M.KN("context_length")} = ${fmt(M.ctx)}.`, "#/model", "header key " + M.KN("context_length"));
  add("Does it have its own output table, or reuse the input table?", M.byName["output.weight"] ? "Its own output table" : "It reuses the input table",
    [M.byName["output.weight"] ? "It reuses the input table" : "Its own output table", "It has no output step", "One per layer"],
    M.byName["output.weight"] ? "The file has an output.weight table." : "There is no output.weight table: the token embedding is reused.", "#/model/output", "the tensor names");
  const lin = M.layers.filter(L => L.mixer === "linear").length;
  if (lin) add("How many layers use fast memory instead of looking back at every word?", fmt(lin), near(lin).slice(1),
    `${lin} layers hold ssm_* tables and no attn_q/attn_k.`, `#/layer/${M.layers.findIndex(L => L.mixer === "linear")}`, "counted from each layer's tables");
  add("How many tables (tensors) does the file hold?", fmt(M.tensors.length), near(M.tensors.length).slice(1), `The tensor table lists ${M.tensors.length}.`, "#/model", "the tensor table, counted");
  return Q;
}

const QUIZ = { round: 0, i: 0, score: 0, list: [] };
VIEWS.quiz = function () {
  const bank = quizBank();
  // a round = up to 8 questions; each round starts further along the bank, and options rotate by position (no randomness)
  QUIZ.list = bank.slice(0, 8).map((_, k) => bank[(k + QUIZ.round * 3) % bank.length]).filter((q, k, a) => a.indexOf(q) === k);
  QUIZ.i = 0; QUIZ.score = 0;
  showQuestion();
};
function showQuestion() {
  const pane = newPane();
  pane.dataset.cols = "none";
  const q = QUIZ.list[QUIZ.i];
  if (!q) {
    pane.innerHTML = `<h1>Done!</h1><p class="lead">You got <span data-nonum="score">${QUIZ.score} of ${QUIZ.list.length}</span>, all about ${mname()}.</p>
      <button class="primary" id="qz-again">Another round</button>`;
    $("#qz-again").onclick = () => { QUIZ.round++; VIEWS.quiz(); };
    showInfo({ key: "model", title: "Quiz", chip: "quiz", plain: "Every answer was worked out from the open model's own file.", why: "Switch models at the top for a new set of answers." });
    return;
  }
  const rot = (QUIZ.i + QUIZ.round) % q.opts.length;
  const opts = q.opts.slice(rot).concat(q.opts.slice(0, rot));
  pane.innerHTML = `<h1>Quiz <span class="dim" data-nonum="progress" style="font-size:15px">question ${QUIZ.i + 1} of ${QUIZ.list.length} · score ${QUIZ.score}</span></h1>
    <div class="qz-bar"><i style="width:${(QUIZ.i / QUIZ.list.length * 100).toFixed(0)}%"></i></div>
    <div class="quiz-q">${q.q}</div>
    <div class="qz-opts">${opts.map((o, k) => `<button class="qz-opt" data-o="${esc(o)}" data-kind="worked" data-tip="A quiz option: one is the real value from the file; the others are made from it (half, double, a bit more, or another name from the file)."><span class="qz-key" data-nonum="key">${"ABCD"[k]}</span>${esc(o)}</button>`).join("")}</div>
    <div id="qz-after"></div>`;
  $$(".qz-opt").forEach(b => b.onclick = () => {
    const ok = b.dataset.o === q.right;
    if (ok) QUIZ.score++;
    $$(".qz-opt").forEach(x => { x.disabled = true; x.classList.add(x.dataset.o === q.right ? "right" : x === b ? "wrong" : "fade"); });
    $("#qz-after").innerHTML = `<div class="why" style="max-width:760px">${ok ? "<b>Right.</b>" : "<b>Not quite.</b>"} <span data-kind="worked" data-tip="${esc(q.how)}">${esc(q.why)}</span></div>
      <div class="btns"><a class="btn" href="${q.show}">Show me</a><button class="primary" id="qz-next">Next</button></div>`;
    $("#qz-next").onclick = () => { QUIZ.i++; showQuestion(); };
  });
  showInfo({ key: "model", title: "Quiz", chip: "quiz", plain: `Questions about ${mname()}, built from its file. "Show me" jumps to the part.`,
    why: "Every right answer is read from the file or worked out from it. Hover an answer after you pick to see where it came from." });
}
