"use strict";
// Floor 9, the tapes: real coding-agent runs from the Harness Leaderboard (huggingface.co/spaces/harness-hub/
// harness-leaderboard), played back call by call. Two harnesses (the program around the model: its prompt, its tools,
// its rules) ran the same open model on the same task. Nothing runs here: the helper downloads the board's public files
// on a click (helper/icecore/replay.py) and reads them; this page draws them.
// Each row: one harness. On the left, one bar per model call, as tall as the prompt the model was sent (the board's
// meter); under it, a tick per tool call, coloured by kind. On the right, what the model wrote at the current call, the
// tool it called and what came back. The task's own tests show at the end of each run.
// Numbers from the board's files are "read" (from the run's files, the file and field in the tip); sums and times this
// page works out are "worked". Text quoted from a run is the run's, shown as plain text, never as HTML.
// Self-contained: VIEWS.tapes draws it at #/tapes; floor 9's page links to it.

const TAPE = { el: null, packs: null, pack: "moment", attempt: 1, lanes: ["pi", "mistral-vibe"], runs: {}, step: -1, timer: null,
  err: "", job: null, busy: false, want: null };
const TAPE_PACE = 1400;                          // ms a call while playing
const TAPE_KC = { shell: "var(--s0)", write: "var(--s2)", edit: "var(--full)", read: "var(--emb)", plan: "var(--s1)",
  process: "var(--out)", finish: "var(--gold)", other: "var(--dim)" };
const TAPE_KN = { shell: "shell command", write: "write a file", edit: "edit a file", read: "read or look", plan: "plan / to-do list",
  process: "start or watch a process", finish: "say it is finished", other: "other" };
const TAPE_LC = ["var(--exp)", "var(--s3)"];
const rr = (text, how) => num(text, "read", how, "Read from the run's files");
const tapeTxt = s => `<span data-nonum="text">${esc(s)}</span>`;
const tapeMore = c => c && c.chars > c.text.length ? ` <span class="dim">(${wk(fmt(c.chars - c.text.length), "characters of this text the helper did not send (it sends the first " + fmt(c.text.length) + ")")} more characters)</span>` : "";

function tapeTrial(h) {
  const p = TAPE.packs && TAPE.packs.find(x => x.name === TAPE.pack);
  return p ? p.trials.find(t => t.harness === h && t.attempt === TAPE.attempt) : null;
}
const tapeRun = h => { const t = tapeTrial(h); return t ? TAPE.runs[t.trial_id] : null; };

async function tapesRoom(el) {
  TAPE.el = el;
  el.classList.add("tape-room");
  if (!API.online) {
    el.innerHTML = `<h1>The tapes: real coding agents, replayed</h1>${needsHelper("the tapes")}`;
    return;
  }
  el.innerHTML = `<h1>The tapes</h1><p class="dim">Reading the list of runs…</p>`;
  try {
    TAPE.packs = (await API.get("/api/replay/packs")).packs;
  } catch (e) { TAPE.err = e.message; }
  if (TAPE.el !== el) return;
  const p = TAPE.packs && TAPE.packs.find(x => x.name === TAPE.pack);
  if (!p) { el.innerHTML = `<h1>The tapes</h1><div class="card">${esc(TAPE.err || "no runs offered")}</div>`; return; }
  if (!p.downloaded) return tapeIntro(el, p);
  await tapeLoad();
  tapeGoTo(TAPE.want);
  TAPE.want = null;
  if (TAPE.el === el) tapeDraw();
}

// #/tapes?at=end opens the room at the last call, where the task's tests give their verdict; ?at=7 at call 7 (counted from 1).
// Anything else, or nothing, leaves the room where it was.
function tapeGoTo(at) {
  if (at === "end") TAPE.step = tapeMax() - 1;
  else if (at === "cut") { TAPE.step = -1; TAPE.step = tapeNextCut(); }
  else if (/^\d+$/.test(at || "")) TAPE.step = Math.min(tapeMax(), Math.max(0, +at)) - 1;
}

function tapeIntro(el, p) {
  const how = "the sizes in the board's bucket listing of the " + fmt(p.files) + " files, added up (checked again on download)";
  el.innerHTML = `<h1>The tapes: real coding agents, replayed</h1>
    <p class="lead">A coding agent is a model inside a program, the harness, that gives it a prompt, tools (a shell, a file
      editor) and rules. The Harness Leaderboard ran twenty harnesses around the same open models on real coding tasks and
      made every run public. This room plays two of them back, call by call: same model, same task, two harnesses.</p>
    <div class="card tape-get">
      <h2>The first tape: ${tapeTxt(p.title)}</h2>
      <p>Task ${nm(esc(p.task))} from ${nm(esc(p.benchmark))}, model ${nm(esc(p.model))},
        ${wk(fmt(p.trials.length), "runs in this tape: " + p.trials.map(t => t.harness + " try " + t.attempt).join(", "))} runs.
        The download is ${wk(fmtBytes(p.bytes), how)}, from the board's public bucket
        (<a href="${esc(p.board)}" target="_blank" rel="noopener">Harness Leaderboard</a>, <span data-nonum="name">Apache-2.0</span> licence).</p>
      <p class="dim">icecore goes online only for this download, and the connection log on the Start page lists it. The files
        stay on this PC; nothing is sent anywhere.</p>
      <div class="btns"><button class="btn primary" id="tape-get">Download the tape</button><span id="tape-prog" class="dim"></span></div>
      <div id="tape-err" class="tape-warn">${esc(TAPE.err)}</div>
    </div>`;
  $("#tape-get", el).onclick = tapeFetch;
}

async function tapeFetch() {
  if (TAPE.busy) return;
  TAPE.busy = true; TAPE.err = "";
  const btn = $("#tape-get"), prog = $("#tape-prog");
  if (btn) btn.disabled = true;
  try {
    const job = await API.post("/api/replay/fetch", { pack: TAPE.pack });
    await pollJob(job, j => {
      if (prog && j.progress && j.progress[1]) prog.innerHTML = `${wk(Math.round(100 * j.progress[0] / j.progress[1]) + "%", "bytes downloaded of the bytes still missing")} downloaded`;
    });
  } catch (e) { TAPE.err = e.message; }
  TAPE.busy = false;
  if (TAPE.el) tapesRoom(TAPE.el);
}

async function tapeLoad() {
  for (const h of TAPE.lanes) {
    const t = tapeTrial(h);
    if (!t || TAPE.runs[t.trial_id]) continue;
    try { TAPE.runs[t.trial_id] = await API.get(`/api/replay/run?pack=${encodeURIComponent(TAPE.pack)}&trial=${encodeURIComponent(t.trial_id)}`); }
    catch (e) { TAPE.err = e.message; }
  }
}

const tapeMax = () => Math.max(1, ...TAPE.lanes.map(h => (tapeRun(h) || { calls: [] }).calls.length));
const tapeMaxIn = () => Math.max(1, ...TAPE.lanes.map(h => Math.max(0, ...(tapeRun(h) || { calls: [] }).calls.map(c => c.input || 0))));

function tapeDraw() {
  const el = TAPE.el;
  if (!el) return;
  const r0 = tapeRun(TAPE.lanes[0]) || tapeRun(TAPE.lanes[1]);
  if (!r0) { el.innerHTML = `<h1>The tapes</h1><div class="card tape-warn">${esc(TAPE.err || "the runs could not be read")}</div>`; return; }
  const task = (r0.task_text.text || "").split("\n").filter(s => s.trim());
  el.innerHTML = `
    <div class="tape-head">
      <div><h1>Same model. Same task. Press play.</h1>
        <div class="tape-sub">Two coding agents around the same open model, ${nm(esc(r0.model))} (run on Hugging Face's servers by the
          <a href="${esc(r0.board)}" target="_blank" rel="noopener">Harness Leaderboard</a>, not on this PC), on the task
          ${nm(esc(r0.task))} from ${nm(esc(r0.benchmark))}. Only the harness differs: its prompt, its tools, its rules.</div></div>
      <div class="tape-pick"><span class="dim">Try</span>${[1, 2, 3].map(a => `<button class="btn${a === TAPE.attempt ? " primary" : ""}" data-a="${a}" data-nonum="label">${a}</button>`).join("")}
        <button class="btn" id="tape-swap" title="swap the two rows">⇅</button></div>
    </div>
    <div class="tape-task"><b>The task, as both were given it:</b> ${tapeTxt(task.slice(0, 3).join(" "))}${task.length > 3 ? ` <span class="dim">…</span>` : ""}</div>
    <div class="tape-rows">${TAPE.lanes.map((h, i) => tapeRow(h, i)).join("")}</div>
    <div class="tape-dock">
      <div class="tape-ctl"><button class="btn" id="tape-first" title="back to the start">⏮</button><button class="btn" id="tape-back" title="one call back">◀</button>
        <button class="btn primary" id="tape-play">${TAPE.timer ? "❚❚ pause" : "▶ play"}</button><button class="btn" id="tape-on" title="one call on">▶|</button>
        <button class="btn" id="tape-end" title="to the end: the last call, and the verdict of the task's own tests">⏭</button>
        ${tapeHasCuts() ? `<button class="btn" id="tape-cut" title="to the next call where a harness cut its history">❄ next cut</button>` : ""}
        <span class="tape-pos">${TAPE.step < 0 ? `<span class="dim">before the first call</span>` : `<span data-nonum="label">call ${TAPE.step + 1}</span>`}</span></div>
      <div class="tape-legend">${Object.keys(TAPE_KN).filter(k => k !== "other").map(k => `<span><i style="background:${TAPE_KC[k]}"></i>${TAPE_KN[k]}</span>`).join("")}<span><i class="tape-flag"></i>looks like a failure</span>${tapeHasCuts() ? `<span><b class="tape-cutk">❄</b>the harness cut its history</span>` : ""}</div>
      <div class="tape-src dim">Files: the board's meter, record and trajectory, release ${nm(esc(r0.release))}.
        ${r0.window ? `The model's window was ${rr(fmt(r0.window) + " tokens", "agent/hlb-meter.jsonl, the start line: reply_limits.context_window (what the harness was told)")}; these runs used at most ${wk((100 * tapeMaxIn() / r0.window).toFixed(1) + "%", "the biggest prompt of the two runs (" + fmt(tapeMaxIn()) + " tokens) / the window")} of it.` : ""}</div>
    </div>`;
  $$(".tape-pick [data-a]", el).forEach(b => b.onclick = async () => { TAPE.attempt = +b.dataset.a; tapeStop(); TAPE.step = -1; await tapeLoad(); tapeDraw(); });
  $("#tape-swap", el).onclick = () => { TAPE.lanes.reverse(); tapeDraw(); };
  $("#tape-first", el).onclick = () => { tapeStop(); TAPE.step = -1; tapeDraw(); };
  $("#tape-back", el).onclick = () => { tapeStop(); TAPE.step = Math.max(-1, TAPE.step - 1); tapeDraw(); };
  $("#tape-on", el).onclick = () => { tapeStop(); TAPE.step = Math.min(tapeMax() - 1, TAPE.step + 1); tapeDraw(); };
  $("#tape-end", el).onclick = () => { tapeStop(); tapeGoTo("end"); tapeDraw(); };
  if ($("#tape-cut", el)) $("#tape-cut", el).onclick = () => { tapeStop(); TAPE.step = tapeNextCut(); tapeDraw(); };
  $("#tape-play", el).onclick = () => TAPE.timer ? (tapeStop(), tapeDraw()) : tapePlay();
  $$(".tape-bar", el).forEach(b => b.onclick = () => { tapeStop(); TAPE.step = +b.dataset.i; tapeDraw(); });
  fitSoon();
}

function tapeRow(h, li) {
  const r = tapeRun(h);
  if (!r) return `<div class="tape-row card"><div class="tape-warn">${esc(TAPE.err || "this run is not on this PC")}</div></div>`;
  const n = r.calls.length, at = Math.min(TAPE.step, n - 1), c = at >= 0 ? r.calls[at] : null, done = TAPE.step >= n - 1;
  // a run can be hundreds of calls long: the gap and the bars shrink so every call fits the row (past 160 calls, no gap
  // and bars under 1 px past 640); under 6 px a bar gets one mark. A cut (❄) gets a dashed line down to its bar.
  const N = tapeMax(), W = 640, H = 150, gap = N > 160 ? 0 : N > 80 ? 1 : N > 40 ? 2 : 4, bw = Math.min(44, (W - gap * N) / N), maxIn = tapeMaxIn();
  const cutAt = new Set((r.cuts || []).map(k => k.call));
  const meter = i => `agent/hlb-meter.jsonl, call ${i + 1}: input (the tokens the provider reported for the whole prompt)`;
  const bars = r.calls.map((k, i) => {
    const bh = Math.max(2, (H - 30) * (k.input || 0) / maxIn), x = i * (bw + gap), y = H - 26 - bh, seen = i <= TAPE.step;
    const all = k.tools.length ? k.tools : k.repeat ? [{ kind: "other", name: "a repeat" }] : [];
    const snow = cutAt.has(k.call) ? `<line class="tape-cutl" x1="${x + bw / 2}" x2="${x + bw / 2}" y1="15" y2="${y - 2}"/><text class="tape-cut" x="${x + bw / 2}" y="13" text-anchor="middle">❄</text>` : "";
    if (bw < 6) {                                 // one mark: the first tool's kind, red outline if any result looks failed
      const bad = all.some((t, j) => t.flag || (k.back_flags || [])[j]) && seen;
      const tick = all.length ? `<rect x="${x}" y="${H - 20}" width="${bw}" height="12" fill="${TAPE_KC[all[0].kind] || TAPE_KC.other}" opacity="${seen ? 1 : .25}"${bad ? ` stroke="var(--warn)" stroke-width="1.5"` : ""}/>` : "";
      return `<g class="tape-bar${i === at ? " on" : ""}" data-i="${i}"><rect x="${x}" y="${y}" width="${bw}" height="${bh}" fill="${TAPE_LC[li]}" opacity="${seen ? (i === at ? 1 : .6) : .15}"/>
        <rect x="${x}" y="0" width="${bw + gap}" height="${H}" fill="transparent"/>${tick}${snow}</g>`;
    }
    const ticks = all.map((t, j) =>
      `<rect x="${x + j * Math.min(10, bw / Math.max(1, k.tools.length))}" y="${H - 20}" width="${Math.max(3, Math.min(9, bw / Math.max(1, k.tools.length) - 1))}" height="12" rx="2"
        fill="${TAPE_KC[t.kind] || TAPE_KC.other}" opacity="${seen ? 1 : .25}"/>` +
      ((t.flag || (k.back_flags || [])[j]) && seen ? `<rect x="${x + j * Math.min(10, bw / Math.max(1, k.tools.length)) - 1}" y="${H - 21}" width="${Math.max(3, Math.min(9, bw / Math.max(1, k.tools.length) - 1)) + 2}" height="14" rx="2" class="tape-flagr"/>` : "")).join("");
    return `<g class="tape-bar${i === at ? " on" : ""}" data-i="${i}"><rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="2" fill="${TAPE_LC[li]}" opacity="${seen ? (i === at ? 1 : .6) : .15}"/>
      <rect x="${x}" y="0" width="${bw}" height="${H}" fill="transparent"/>${ticks}${snow}</g>`;
  }).join("");
  const first = r.calls[0] || {}, total = r.calls.reduce((s, k) => s + (k.input || 0), 0);
  const ts = r.tests_summary, bad = tapeBroken(r);
  const verdict = !done ? `<span class="tape-res wait">the task's tests run when the agent stops</span>`
    : ts ? `<span class="tape-res ${ts.failed ? "bad" : "good"}">${ts.failed ? "✗ failed" : "✓ passed"}: ${rr(fmt(ts.passed) + " of " + fmt(ts.tests), "verifier/ctrf.json: results.summary (passed of tests)")} tests</span>` : "";
  return `<div class="tape-row card${bad ? " unverified" : ""}" style="--lc:${TAPE_LC[li]}">
    <div class="tape-left">
      <div class="tape-rh"><b>${nm(esc(r.harness))}</b> ${nm(esc(r.version), "the harness version the board ran")}
        <span class="dim">· before its first word, the model was sent</span> ${rr(fmt(first.input || 0) + " tokens", meter(0))}
        <span class="dim">· the harness's own instructions:</span> ${rr(fmt(r.system.chars) + " characters", "hlb-record.jsonl: the first request's system message")}</div>
      ${bad ? `<div class="tape-warn tape-chain">${bad}</div>` : ""}
      <svg class="tape-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMid meet">${bars}</svg>
      <div class="tape-rf"><span>${wk(fmt(n), "model calls in agent/hlb-meter.jsonl (its lines with a call number)")} calls,
        ${wk(fmtBig(total), "the input tokens of every call added up: " + r.calls.map(k => fmt(k.input || 0)).join(" + "))} tokens read in all,
        ${wk(Math.round((r.calls[n - 1] || {}).t || 0) + " s", "the last call's time from the meter, from the first call (ts)")} from first to last call</span>${verdict}</div>
    </div>
    <div class="tape-right">${bad ? `<div class="tape-warn">Unverified: everything below comes from this run's record, which failed its check.</div>` : ""}${c ? tapeCall(r, c, at) : tapeBefore(r)}</div>
  </div>`;
}

// The board's record is hash-chained (replay.check_chain). If the chain breaks, a line was changed after it was
// written: the row says where, and what it shows from the record (what the model wrote, its tool calls, what came back,
// the message counts) is marked unverified. The bars (the meter) and the verdict (the tests) are other files.
function tapeBroken(r) {
  const ch = r.chain;
  if (!ch || ch.ok) return "";
  const how = "icecore's check of hlb-record.jsonl: each line's prev must be the first 16 hex of the sha256 of the line before, and its seq must count up";
  const where = ch.at > 0
    ? `breaks between lines ${wk(fmt(ch.at), how)} and ${wk(fmt(ch.at + 1), how)}`
    : `breaks at line ${wk(fmt(1), how)}`;
  return `⚠ This run's record failed its check: its hash chain ${where} of ${wk(fmt(ch.lines), "the lines in hlb-record.jsonl, counted")}, so a line was changed after it was written. What it shows from the record is unverified.`;
}

function tapeBefore(r) {
  return `<div class="tape-ch">Before the first call</div>
    <div class="tape-lbl">The harness's instructions to the model begin:</div>
    <pre class="tape-pre tall" data-nonum="text">${esc((r.system.text || "").slice(0, 900))}</pre>${tapeMore({ text: (r.system.text || "").slice(0, 900), chars: r.system.chars })}`;
}

function tapeCall(r, c, i) {
  const tools = c.tools.map((t, j) => {
    const back = t.result || c.back[j];
    const flag = t.flag || (c.back_flags || [])[j];
    return `<div class="tape-tool"><i style="background:${TAPE_KC[t.kind]}"></i><code>${esc(t.name)}</code> <span class="dim">${TAPE_KN[t.kind]}</span></div>
      <pre class="tape-pre" data-nonum="text">${esc(t.args.text)}</pre>
      ${back ? `<div class="tape-lbl">What came back${t.result ? "" : ` <span class="dim">(as the board's record has it: lines it had seen before are left out)</span>`}:</div>
      <pre class="tape-pre back${flag ? " flagged" : ""}" data-nonum="text">${esc(back.text)}</pre>${flag ? `<div class="tape-warn">${esc(flag)}</div>` : ""}` : ""}`;
  }).join("");
  const rep = c.repeat ? `<div class="tape-lbl">It called a tool with exactly the same command as an earlier call (the board's record keeps it once).</div>
      ${c.back[0] ? `<div class="tape-lbl">What came back:</div><pre class="tape-pre back" data-nonum="text">${esc(c.back[0].text)}</pre>` : ""}` : "";
  return `<div class="tape-ch"><span data-nonum="label">Call ${i + 1}</span> <span class="dim">· at ${wk((c.t || 0).toFixed(1) + " s", "this call's time in the meter, from the first call")}
      · sent ${rr(fmt(c.input || 0) + " tokens", "agent/hlb-meter.jsonl, call " + (i + 1) + ": input")}${c.n != null ? ` in ${rr(fmt(c.n) + " messages", "hlb-record.jsonl: n, the messages this request carried")}` : ""}</span></div>
    ${(r.cuts || []).filter(k => k.call === c.call).map(k => tapeCutBox(r, k, i)).join("")}
    ${c.wrote.text ? `<div class="tape-lbl">The model wrote:</div><div class="tape-said" data-nonum="text">${esc(c.wrote.text)}</div>${tapeMore(c.wrote)}` : ""}
    ${tools || rep || (c.wrote.text ? "" : `<div class="dim">(no text and no tool call in the board's record for this call)</div>`)}`;
}

// A cut, by icecore's rule (replay.find_cuts): the prompt falls by more than 40% from the call before, and the number of
// messages it carries falls too (a small side call alone doesn't count). What the harness sent instead is the request's
// messages the record had not seen before (replay.cuts_kept): a summary, the task again, a note.
const TAPE_CUT_RULE = "icecore's rule: the prompt falls by more than 40% from the call before, and the record's message count (n) falls too";
function tapeCutBox(r, k, i) {
  const kept = (k.kept || []).filter(m => m.text);
  const more = kept.reduce((s, m) => s + m.chars - m.text.length, 0);
  return `<div class="tape-cutbox"><b>❄ The harness cut its history here: it forgot on purpose.</b> The prompt fell from
      ${rr(fmt(k.from) + " tokens", "agent/hlb-meter.jsonl, call " + i + ": input")} to ${rr(fmt(k.to) + " tokens", "agent/hlb-meter.jsonl, call " + (i + 1) + ": input")}
      (${wk(Math.round(100 * (1 - k.to / k.from)) + "% less", "1 - " + fmt(k.to) + " / " + fmt(k.from) + "; a cut by " + TAPE_CUT_RULE)}), and the
      messages it carries from ${rr(fmt(k.n_from), "hlb-record.jsonl: n of the request before")} to ${rr(fmt(k.n_to), "hlb-record.jsonl: n of this request")}.
      ${kept.length ? "" : `<span class="dim">The record has no new message in this request: what was kept had been sent before.</span>`}</div>
    ${kept.length ? `<div class="tape-lbl">What it sent the model instead (new in this request, as the board's record has it):</div>
      <pre class="tape-pre kept" data-nonum="text">${esc(kept.map(m => "[" + m.role + "] " + m.text).join("\n\n"))}</pre>${more > 0 ? tapeMore({ text: "", chars: more }) : ""}` : ""}`;
}
// the next cut in either row after where the tape stands; after the last one, the first again
function tapeNextCut() {
  const at = TAPE.lanes.flatMap(h => { const r = tapeRun(h); return r ? (r.cuts || []).map(k => r.calls.findIndex(c => c.call === k.call)) : []; })
    .filter(i => i >= 0).sort((a, b) => a - b);
  return at.find(i => i > TAPE.step) ?? at[0] ?? TAPE.step;
}
const tapeHasCuts = () => TAPE.lanes.some(h => ((tapeRun(h) || {}).cuts || []).length);

function tapePlay() {
  if (TAPE.step >= tapeMax() - 1) TAPE.step = -1;
  const tick = () => {
    if (!TAPE.el || !document.body.contains(TAPE.el)) return tapeStop();
    TAPE.step++;
    if (TAPE.step >= tapeMax() - 1) { TAPE.step = tapeMax() - 1; tapeStop(); }
    tapeDraw();
  };
  TAPE.timer = setInterval(tick, TAPE_PACE);
  tick();
}
function tapeStop() { if (TAPE.timer) clearInterval(TAPE.timer); TAPE.timer = null; }

function tapeInfo() {
  $("#info").innerHTML = `<div class="info-head"><h2>The tapes</h2><div class="dim"><span data-nonum="label">Floor 9</span>: helpers in the shop, for real</div></div>
    <div class="info-body">
      <p>A model on its own only writes text. A <b>harness</b> turns it into a coding agent: it wraps your task in its own
        instructions, offers the model tools (run a command, write a file), runs the tool calls the model writes, sends the
        results back, and decides when to stop. Every call, the model is sent the whole conversation again.</p>
      <p>The <a href="https://huggingface.co/spaces/harness-hub/harness-leaderboard" target="_blank" rel="noopener">Harness Leaderboard</a>
        ran twenty harnesses around the same open models on real coding tasks, with the same time limit and the same tests,
        and published every run. These two runs are theirs: icecore only plays them back.</p>
      <details class="tape-spoil"><summary>How to read a row</summary>
      <p>Each bar is one call to the model, as tall as the prompt it was sent (the board's meter). The small marks under it are
        the tools the model called, coloured by kind; a red outline means the result looks like a failure. On the right: what
        the model wrote, the tool call, and what came back, as the board recorded them.</p>
      <p>⏭ jumps to the end, where the task's own tests say pass or fail. The address <a href="#/tapes?at=end">#/tapes?at=end</a>
        opens the room there; a number instead of <code>end</code> opens it at that call, and <code>cut</code> at the first cut.</p>
      <p>❄ marks a call where the harness cut its history: agents forget on purpose. When the conversation gets long, some
        harnesses throw most of it away and send the model a summary instead. icecore calls it a cut when the prompt falls by
        more than <span data-nonum="label">40%</span> and the number of messages falls too, so a small side call doesn't count. ❄ next cut jumps there, and
        the call shows what the harness sent instead.</p>
      <p class="dim">Numbers from the board's files say so when you hover them (the file and the field). Sums and times this page
        worked out show the sum. Text from a run is shown as plain text, exactly as recorded.</p></details>
      <details class="tape-spoil"><summary>Why did one of them fail? (play it first)</summary>
        <p>Read from the files of all three tries each: both harnesses' model wrote nearly the same server code, and in every
          try it checked that the server answered. The task says to leave the server running for the tests. Pi's shell lets a
          program started in the background (<code>nohup … &amp;</code>) keep running. Mistral Vibe's shell stops a command after
          its time limit along with what it started, and its message points the model to Vibe's own <code>start</code> tool;
          the process that tool starts was gone by the time the tests ran ("Connection refused"). Same model, same code:
          the harness decided the result.</p></details>
    </div>`;
}

VIEWS.tapes = r => {
  TAPE.want = r && r.query ? r.query.get("at") : null;
  const pane = newPane();
  pane.dataset.cols = "none";
  tapeInfo();
  tapesRoom(pane);
};
STOPPERS.push(view => { if (view !== "tapes") { tapeStop(); TAPE.el = null; } });
document.addEventListener("keydown", e => {
  if (!TAPE.el || !CURRENT_ROUTE || CURRENT_ROUTE.view !== "tapes" || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
  const b = { " ": "#tape-play", ArrowLeft: "#tape-back", ArrowRight: "#tape-on", Home: "#tape-first", End: "#tape-end" }[e.key];
  if (b && $(b)) { e.preventDefault(); $(b).click(); }
});
// floor 9's page links here (floor 9's room is the helpers' own, floor_helpers.js)
if (typeof FLOORS !== "undefined" && FLOORS[9] && !FLOORS[9].links.some(l => l[1] === "#/tapes")) {
  FLOORS[9].links.push(["The tapes: two real coding agents, same model, same task", "#/tapes"]);
}
