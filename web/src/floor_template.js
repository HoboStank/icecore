"use strict";
// Floor 3, the envelope: the chat template. Your words never reach the model bare: they are sealed in an envelope that
// says who is talking (and, for a thinking model, whether to think first). The model only ever reads the envelope.
// Everything here comes from icecore-probe's `chat` command (POST /api/chat), which renders the messages exactly as a
// Live request does: llama_chat_apply_template with the file's template, then the empty think block when thinking is
// off (probe/icecore-probe.cpp cmd_live and cmd_chat), and cuts each render into tokens as Live does.
// Note what llama.cpp really does with the file's template: llama_chat_apply_template recognises it and runs its own
// built-in copy of that template (C++), it does not run the file's Jinja text. So the page shows both: the file's own
// text, and the built-in template(s) that give exactly the same envelope.
// Self-contained: registerFloor(3, ...) lets the cutaway building open it as a room at #/floor/3.

const TP = { el: null, q: null, res: null, busy: false, err: "", think: false, showFile: false };
const TP_SRC = {
  live: "probe/icecore-probe.cpp:2035-2055 (cmd_live: llama_chat_apply_template, then the empty think block for thinking off)",
  chat: "probe/icecore-probe.cpp:2862-2932 (cmd_chat: the same render, thinking on and off, cut into tokens, and the built-in templates that match)",
  builtin: "probe/icecore-probe.cpp:2893-2898 (llama_chat_builtin_templates: each one tried on the same messages)",
  route: "helper/icecore/api.py:285-293 (POST /api/chat; the file's own template text is read from the file by the helper)",
};

// a piece of text with every character visible: spaces as dots, new lines as ↵ and a real line break
const tpVis = s => esc(s).replace(/ /g, `<span class="tp-sp">·</span>`).replace(/\n/g, `<span class="tp-nl">↵</span>\n`).replace(/\t/g, "⇥");

function templateRoom(el) {
  TP.el = el;
  el.classList.add("tp-room");
  const intro = `<h1>The envelope</h1><p class="lead">Your message never reaches the model bare. It goes in an envelope, the
    <b>chat template</b>, with markers that say who is talking and where the answer should start. The model was trained on
    envelopes, so this is the only shape it understands. Below: what you typed, and what the model really reads.</p>`;
  if (!API.online || !STATE.modelId) { el.innerHTML = intro + needsHelper("the envelope your words go in") + tpFileFacts(); return; }
  if (TP.q == null) TP.q = typeof BD !== "undefined" ? BD.prompt : "Why does ice float?";
  el.innerHTML = intro + `
    <div class="tp-ask"><label for="tp-q" class="tp-lab">You type</label>
      <input type="text" id="tp-q" value="${esc(TP.q)}" aria-label="Your message">
      <button class="primary" id="tp-go">Seal it</button><span id="tp-st" class="tp-st"></span></div>
    <div class="tp-grid">
      <div class="card"><div class="tp-h">What the model reads <span class="dim">your words in gold, the template's in blue</span>
        <span class="tp-tog"><button data-t="0" class="${TP.think ? "" : "on"}">thinking off</button><button data-t="1" class="${TP.think ? "on" : ""}">thinking on</button></span></div>
        <pre id="tp-env" class="tp-env" data-nonum="word"></pre><div id="tp-toks" class="tp-toks"></div></div>
      <div><div class="card" id="tp-count"></div><div class="card" id="tp-tmpl"></div></div>
    </div>`;
  const go = () => { TP.q = $("#tp-q", el).value; tpFetch(); };
  $("#tp-go", el).onclick = go;
  $("#tp-q", el).onkeydown = e => { if (e.key === "Enter") go(); };
  $$(".tp-tog button", el).forEach(b => b.onclick = () => { TP.think = b.dataset.t === "1"; $$(".tp-tog button", el).forEach(x => x.classList.toggle("on", x === b)); tpDraw(); });
  if (TP.res && TP.res.q === TP.q) tpDraw(); else tpFetch();
}

async function tpFetch() {
  if (TP.busy || !TP.el) return;
  TP.busy = true; TP.err = ""; tpSt();
  try { const r = await API.post("/api/chat", { id: STATE.modelId, messages: [{ role: "user", content: TP.q }] }); r.q = TP.q; TP.res = r; }
  catch (e) { TP.err = e.message; }
  TP.busy = false; if (TP.el) { tpSt(); if (TP.res) tpDraw(); }
}
function tpSt() {
  const s = TP.el && $("#tp-st", TP.el); if (!s) return;
  s.innerHTML = TP.busy ? `<span class="pulse">llama.cpp is reading the file's vocabulary and template…</span>` : TP.err ? `<span class="err">${esc(TP.err)}</span>` : "";
}

// split the render into the template's text and your words (your message appears once, verbatim, inside it)
function tpParts(text, mine) {
  const i = mine ? text.indexOf(mine) : -1;
  if (i < 0) return [{ t: text, mine: false }];
  return [{ t: text.slice(0, i), mine: false }, { t: mine, mine: true }, { t: text.slice(i + mine.length), mine: false }].filter(p => p.t);
}

function tpDraw() {
  const el = TP.el, r = TP.res; if (!el || !r) return;
  const R = r.renders.find(x => x.think === TP.think) || r.renders[0], other = r.renders.find(x => x !== R);
  $("#tp-env", el).innerHTML = tpParts(R.text, r.q).map(p => `<span class="${p.mine ? "tp-mine" : "tp-tmpl"}">${tpVis(p.t)}</span>`).join("");
  // the same envelope as bricks: special (control) tokens stand out
  $("#tp-toks", el).innerHTML = R.tokens.map(t => `<span class="tp-tok a-${esc(t.attr)}" data-nonum="word" data-tip="${esc(`token ${t.id}: ${t.attr === "control" ? "a control token: one brick the model reads as a marker, never as letters" : t.attr}`)}">${t.piece_hex ? "◦" : tpVis(t.piece) || "∅"}</span>`).join("");
  const how = "llama.cpp's tokenizer on this PC, through icecore-probe's chat command (" + TP_SRC.chat + ")";
  const ctl = R.tokens.filter(t => t.attr === "control").length;
  $("#tp-count", el).innerHTML = `<div class="tp-h">What the envelope costs</div>
    <table class="tp-table">
      <tr><th>You typed</th><td>${wk(fmt([...r.q].length), "characters in your message, counted on this page")} characters</td></tr>
      <tr><th>The model reads</th><td>${ms(fmt([...R.text].length), "characters of the render, " + how)} characters, ${ms(fmt(R.n_tokens), "tokens of the render, " + how)} tokens</td></tr>
      <tr><th>Marker tokens</th><td>${ms(fmt(ctl), "control tokens in the render, " + how)} of them</td></tr>
      ${other ? `<tr><th>Thinking ${TP.think ? "off" : "on"} instead</th><td>${ms(fmt(other.n_tokens), "tokens of the other render, " + how)} tokens
        (${wk((other.n_tokens - R.n_tokens >= 0 ? "+" : "") + fmt(other.n_tokens - R.n_tokens), `${other.n_tokens} − ${R.n_tokens}`)})</td></tr>` : ""}
    </table>
    <p class="dim tp-small">${r.think_token ? `This model has a one-token <code>&lt;think&gt;</code>. With thinking off, Live adds an empty think block, so the model
      starts its answer straight away (<code>${esc(TP_SRC.live)}</code>).` : `This model has no one-token <code>&lt;think&gt;</code>, so thinking on and off give the same envelope.`}
      Every word of the envelope costs notepad space (<a href="#/floor/6" data-nonum="label">floor 6</a>), like your own words do.</p>`;
  const fileT = r.file_template;
  $("#tp-tmpl", el).innerHTML = `<div class="tp-h">Whose template?</div>
    <p>The file carries its own template: ${rd(fmt(r.template_chars), "length of tokenizer.chat_template, as llama.cpp read it from the file")} characters of Jinja.
      llama.cpp doesn't run that text. It recognises it and writes the envelope with its own built-in copy.</p>
    <p>${r.builtin_same && r.builtin_same.length ? `The built-in template${r.builtin_same.length > 1 ? "s" : ""} that give${r.builtin_same.length > 1 ? "" : "s"} exactly this envelope:
      ${r.builtin_same.map(n => `<code>${esc(n)}</code>`).join(" ")}.` : `None of llama.cpp's built-in templates, given by name, gives exactly this envelope.`}</p>
    ${fileT ? `<button id="tp-file">${TP.showFile ? "Hide" : "Show"} the file's own template text</button>${TP.showFile ? `<pre class="tp-file">${esc(fileT)}</pre>` : ""}` : ""}
    <p class="dim tp-small">So if the file's template is newer than llama.cpp's copy, the model can get an envelope its makers didn't write.
      Found in the code: <code>${esc(TP_SRC.builtin)}</code>; <code>${esc(TP_SRC.route)}</code>.</p>`;
  const fb = $("#tp-file", el); if (fb) fb.onclick = () => { TP.showFile = !TP.showFile; tpDraw(); };
}

function tpFileFacts() {
  if (!M) return "";
  const n = typeof templateLen === "function" ? templateLen(M) : null;
  return `<div class="card"><div class="tp-h">From the file</div><p>${n ? `The file carries a chat template of ${rd(fmt(n), "length of tokenizer.chat_template in the file")} characters.`
    : na("this file has no tokenizer.chat_template")}</p></div>`;
}

function tpStop() { TP.el = null; }
if (typeof registerFloor === "function") {
  registerFloor(3, { room: el => templateRoom(el), stop: tpStop, state: "shown" });
}
