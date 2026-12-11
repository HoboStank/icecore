"use strict";
// The building: icecore's home screen. Local AI drawn as twelve floors with the front wall off (floors.js holds the
// table). An ice core runs up through every floor carrying one prompt; "Follow the prompt up" walks it floor by floor.
// #/building          the whole building (the home screen)
// #/building/N       the same, with floor N picked (a deep link: the walk and the strip set it without a page change)
// #/floor/N          inside floor N: its own room if a module registered one (floors.js), else what exists today

const BD = {
  mode: localStorage.getItem("icecore-building-mode") === "finished" ? "finished" : "today",
  focus: null,       // the floor picked (strip, walk, keys) or null
  hover: null,       // the floor under the mouse
  walking: false, timer: null,
  prompt: localStorage.getItem("icecore-prompt") || "Why does ice float?",
  ro: null,          // the tower's ResizeObserver
  floor: null,       // the floor whose page is open
};
const WALK_MS = 4200;
// the prompt is the user's own words: digits in it are text, not numbers
const bdP = () => `<span data-nonum="name">${esc(BD.prompt)}</span>`;
const bdCur = () => BD.hover ?? BD.focus;
const fcol = n => `var(--f${n})`;
let BD_COL = null;
function bdColor(n) {   // SVG gradients need real colours
  if (!BD_COL) { const cs = getComputedStyle(document.documentElement); BD_COL = FLOORS.map(f => cs.getPropertyValue("--f" + f.n).trim() || "#82c8e8"); }
  return BD_COL[n];
}
const codeRef = p => {
  const [file, lines] = p.split("#");
  const repo = ENGINE_FILES.includes(file) ? "icecore-engine" : "icecore";
  return `<code data-tip="${esc(`${repo}: ${file}${lines ? ", lines " + lines.replace(/L/g, "").replace("-", " to ") : ""}`)}">${esc(file.split("/").pop())}${lines ? ":" + lines.replace(/L/g, "").replace("-", "–") : ""}</code>`;
};
const realOf = (n, what, ...args) => { try { return FLOOR_REAL[n][what](M, ...args); } catch (e) { console.error(e); return what === "facts" ? [] : ""; } };

// ---- one floor's icon, drawn in a 48 × 36 box ----
function floorIcon(n, c) {
  const k = `stroke="${c}" stroke-width="1.6" fill="none" stroke-linejoin="round"`, f = `fill="${c}"`;
  switch (n) {
    case 0: return `<rect x="2" y="9" width="44" height="20" rx="3" ${k}/><circle cx="15" cy="19" r="6" ${k}/><circle cx="33" cy="19" r="6" ${k}/><path d="M15 13v12M9 19h12M33 13v12M27 19h12" stroke="${c}" stroke-width=".8" opacity=".6"/><path d="M6 29v4M12 29v4M18 29v4M24 29v4" stroke="${c}" stroke-width="1.6"/>`;
    case 1: return `<path d="M4 18l10-5 10 5-10 5z M4 18v11l10 5V23 M24 18v11l-10 5" ${k}/><path d="M24 12l10-5 10 5-10 5z M24 12v11l10 5V17 M44 12v11l-10 5" ${k}/><path d="M24 29l10-5 10 5-10 5z" ${f} opacity=".35"/>`;
    case 2: return `<path d="M3 12h42M8 12v10M40 12v10" ${k}/><rect x="12" y="5" width="9" height="7" ${f} opacity=".7"/><rect x="24" y="7" width="7" height="5" ${f} opacity=".45"/><rect x="6" y="26" width="36" height="9" rx="1" ${k} opacity=".7"/><path d="M27 16v8m-3-3l3 3 3-3" ${k}/>`;
    case 3: return `<rect x="4" y="7" width="40" height="26" rx="2" ${k}/><path d="M4 9l20 14L44 9" ${k}/><rect x="9" y="25" width="12" height="3" ${f} opacity=".55"/>`;
    case 4: return `<rect x="2" y="20" width="14" height="12" rx="1.5" ${k}/><rect x="17" y="20" width="14" height="12" rx="1.5" ${k}/><rect x="32" y="20" width="14" height="12" rx="1.5" ${f} opacity=".55"/><rect x="9" y="7" width="14" height="12" rx="1.5" ${k}/><rect x="24" y="7" width="14" height="12" rx="1.5" ${k}/><path d="M6 26h6M21 26h6M13 13h6M28 13h6" stroke="${c}" stroke-width="1.2"/>`;
    case 5: return [0, 1, 2, 3, 4].map(i => `<path d="M6 ${30 - i * 5}l18-6 18 6-18 6z" ${i === 2 ? f + ' opacity=".7"' : k}/>`).join("");
    case 6: return `<rect x="8" y="3" width="30" height="32" rx="2" ${k}/><path d="M8 3h30v5H8z" ${f} opacity=".55"/>${[13, 18, 23, 28].map((y, i) => `<path d="M13 ${y}h${i < 3 ? 20 : 10}" stroke="${c}" stroke-width="1.6"/>`).join("")}`;
    case 7: return `<path d="M24 3l17 8v17l-17 8-17-8V11z" ${k}/><path d="M7 11l17 8 17-8M24 19v17" ${k}/><circle cx="24" cy="11" r="2" ${f}/><circle cx="14" cy="22" r="1.8" ${f}/><circle cx="18" cy="28" r="1.8" ${f}/><circle cx="31" cy="22" r="1.8" ${f}/><circle cx="35" cy="27" r="1.8" ${f}/><circle cx="31" cy="30" r="1.8" ${f}/>`;
    case 8: return `<path d="M2 22h44v11H2z" ${k}/><path d="M14 22a10 10 0 0 1 20 0" ${k}/><path d="M24 9v3" ${k}/><path d="M30 6h14M33 11h11M36 16h8" stroke="${c}" stroke-width="1.6" opacity=".7"/>`;
    case 9: return `<rect x="3" y="5" width="20" height="30" rx="1.5" ${k}/><path d="M3 15h20M3 25h20M10 10h6M10 20h6M10 30h6" ${k}/><circle cx="36" cy="13" r="6" ${k}/><path d="M28 35c0-7 3-11 8-11s8 4 8 11" ${k}/>`;
    case 10: return `<rect x="6" y="5" width="28" height="11" rx="2" ${k}/><path d="M34 10h6v9H22v6" ${k}/><rect x="19" y="25" width="6" height="11" rx="1" ${f}/><path d="M6 5h28v4H6z" ${f} opacity=".45"/>`;
    case 11: return `<rect x="8" y="5" width="30" height="31" rx="2" ${k}/><rect x="16" y="2" width="14" height="6" rx="1.5" ${f} opacity=".7"/><path d="M13 16l3 3 5-6M13 27l3 3 5-6" ${k}/><path d="M25 17h9M25 28h9" stroke="${c}" stroke-width="1.6"/>`;
  }
  return "";
}

// ---- the tower: an isometric cutaway, drawn to the size of its box ----
const TOWER = { yOf: null, FH: 0, coreX: 0, gy: 0, roofY: 0 };
function drawTower(host, compact) {
  const W = host.clientWidth, H = host.clientHeight;
  if (!W || !H) return;
  const dx = compact ? 18 : clamp(W * .08, 26, 54), dy = -dx * .5;
  const left = compact ? 10 : 18, bw = W - left - dx - (compact ? 8 : 14);
  const roofH = compact ? 30 : 42, groundH = compact ? 26 : 40, top = 10 - dy + roofH;
  const FH = (H - top - groundH) / 12;
  const yOf = n => top + (11 - n) * FH;
  const coreX = left + bw - (compact ? 16 : 30);
  const tight = compact || FH < 48;
  const gy = yOf(0) + FH, ry = yOf(11);
  Object.assign(TOWER, { yOf, FH, coreX, gy, roofY: ry, compact });
  let s = `<svg class="bd-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="The building of local AI: twelve floors, the machine at the bottom, evals on the roof">
   <defs>
    <linearGradient id="bd-gcore" x1="0" x2="1"><stop offset="0" stop-color="#a8ecf7" stop-opacity=".10"/><stop offset=".45" stop-color="#e8fbff" stop-opacity=".5"/><stop offset="1" stop-color="#82c8e8" stop-opacity=".08"/></linearGradient>
    <linearGradient id="bd-gside" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#1b3a50"/><stop offset="1" stop-color="#0d1f2c"/></linearGradient>
    <linearGradient id="bd-gsoil" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#173041"/><stop offset="1" stop-color="#0c1924" stop-opacity="0"/></linearGradient>
    <radialGradient id="bd-halo"><stop offset="0" stop-color="#e8fbff" stop-opacity=".9"/><stop offset=".35" stop-color="#a8ecf7" stop-opacity=".35"/><stop offset="1" stop-color="#a8ecf7" stop-opacity="0"/></radialGradient>
    <pattern id="bd-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0v7" stroke="#f2c27a" stroke-width="1.3" opacity=".22"/></pattern>
    <pattern id="bd-scaf" width="16" height="16" patternUnits="userSpaceOnUse"><path d="M0 0L16 16M16 0L0 16" stroke="#93b1c3" stroke-width=".7" opacity=".22"/><path d="M0 0h16M0 0v16" stroke="#93b1c3" stroke-width=".9" opacity=".3"/></pattern>
    ${FLOORS.map(f => `<linearGradient id="bd-gr${f.n}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${bdColor(f.n)}" stop-opacity=".04"/><stop offset="1" stop-color="${bdColor(f.n)}" stop-opacity=".30"/></linearGradient>`).join("")}
   </defs>`;
  // the ground: soil strata under the building
  s += `<rect x="0" y="${gy}" width="${W}" height="${H - gy}" fill="url(#bd-gsoil)"/>`;
  for (let i = 0; i < 4; i++) s += `<path d="M0 ${gy + 7 + i * 8} Q ${W * .3} ${gy + 3 + i * 8} ${W * .6} ${gy + 8 + i * 8} T ${W} ${gy + 6 + i * 8}" stroke="#24445a" fill="none" opacity="${.7 - i * .15}"/>`;
  // the right side wall of the whole building
  s += `<path d="M${left + bw} ${ry} l${dx} ${dy} V${gy + dy} l${-dx} ${-dy}z" fill="url(#bd-gside)" stroke="#24445a"/>`;
  for (const f of FLOORS) {
    const y = yOf(f.n), x = left, h = FH, slab = Math.max(3, FH * .09);
    const ix = dx * .55, iy = dy * .55, inner = h - slab;
    const icoS = clamp((inner - 8) / 36, .42, compact ? .62 : 1.1);
    const tx = x + ix + 10 + 48 * icoS;
    const one = tight || compact;
    const nameY = y + (one ? inner / 2 + 5 : inner / 2 - 2);
    // windows on the back wall: one lit window per page this floor opens today, one dark per piece still to build
    let win = "";
    if (!compact) {
      const ww = clamp(FH * .2, 7, 11), wh = clamp(inner * .42, 9, 18), wy = y + iy + (inner + iy) / 2 - wh / 2 + 2;
      const items = [...f.links.map(l => ({ lit: true, t: l[0], h: l[1] })), ...f.next.map(t => ({ lit: false, t }))];
      items.forEach((it, i) => {
        const wx = coreX - 22 - (items.length - i) * (ww + 5);
        win += `<rect class="bd-win ${it.lit ? "lit" : "dark"}" x="${wx}" y="${wy}" width="${ww}" height="${wh}" rx="1.5"
          ${it.lit ? `data-go="${it.h}" style="--wc:${bdColor(f.n)}"` : ""} data-nonum="label"
          data-tip="${esc(it.lit ? `<b>Open: ${esc(it.t)}</b><br>a page in icecore today` : `<b>Not built yet</b><br>${it.t}`)}"/>`;
      });
    }
    s += `<g class="bd-fl st-${f.state}${floorHasRoom(f.n) ? " has-room" : ""}" data-n="${f.n}" tabindex="0" role="link" aria-label="Floor ${f.n}: ${esc(f.name)}" style="--fc:${fcol(f.n)}">
      <g class="lift">
      <g class="room">
       <path d="M${x} ${y} h${bw} v${inner} h${-bw}z" fill="#0a1824"/>
       <path d="M${x + ix} ${y + iy} h${bw - ix} v${inner} h${-(bw - ix)}z" fill="url(#bd-gr${f.n})"/>
       <path d="M${x} ${y + inner} l${ix} ${iy} h${bw - ix} l0 ${-iy}z" fill="${bdColor(f.n)}" opacity=".14"/>
       <path d="M${x} ${y} l${ix} ${iy} v${inner} l${-ix} ${-iy}z" fill="#000" opacity=".25"/>
       <rect class="hatch" x="${x}" y="${y}" width="${bw}" height="${inner}" fill="url(#bd-hatch)"/>
       <rect class="scaf" x="${x}" y="${y}" width="${bw}" height="${inner}" fill="url(#bd-scaf)"/>
      </g>
      <path class="rim" d="M${x} ${y} h${bw} v${h} h${-bw}z" fill="none" stroke="#2c5068"/>
      <path d="M${x} ${y + inner} h${bw} l${dx} ${dy} v${slab} l${-dx} ${-dy}z" fill="#1d3a4f"/>
      <rect x="${x}" y="${y + inner}" width="${bw}" height="${slab}" fill="#2a4c63"/>
      <g class="ico" transform="translate(${x + ix + 4} ${y + inner / 2 - 18 * icoS}) scale(${icoS})">${floorIcon(f.n, bdColor(f.n))}</g>
      <text class="fnum" data-nonum="label" x="${tx}" y="${nameY}">${f.n}</text>
      <text class="fname" data-nonum="label" x="${tx + (f.n > 9 ? 19 : 12) + (compact ? 0 : 4)}" y="${nameY}">${esc(compact || (one && W < 470) ? f.short : f.name)}</text>
      ${one ? "" : `<text class="fan" x="${tx}" y="${y + inner / 2 + 14}">${esc(f.an)}</text>`}
      ${compact ? "" : `<text class="stchip st-${f.state}" data-nonum="label" x="${coreX - 22}" y="${y + inner - 5}" text-anchor="end">${FLOOR_STATE[f.state].short}</text>`}
      ${win}
    </g></g>`;
  }
  // the roof, and the inspector's flag
  s += `<path d="M${left - 6} ${ry} L${left + bw * .5} ${ry - roofH + 6} L${left + bw + 6} ${ry}z" fill="#13283a" stroke="#2c5068"/>
    <path d="M${left + bw * .5} ${ry - roofH + 6} l${dx} ${dy} L${left + bw + 6 + dx} ${ry + dy} L${left + bw + 6} ${ry}z" fill="#0f2231" stroke="#24445a"/>`;
  if (!compact) s += `<text x="${left + bw * .5}" y="${ry - 8}" text-anchor="middle" class="bd-roof">is the answer any good?</text>`;
  // the ice core: a glassy shaft, a ring at every floor, a light that climbs it
  const cTop = ry - 4, cBot = gy + groundH * .55, cw = compact ? 11 : 17;
  s += `<g class="bd-core-shaft" aria-hidden="true">
    <rect x="${coreX - cw / 2}" y="${cTop}" width="${cw}" height="${cBot - cTop}" rx="${cw / 2}" fill="url(#bd-gcore)" stroke="#a8ecf7" stroke-opacity=".35"/>
    <path class="bd-flow" d="M${coreX} ${cBot - 4} V${cTop + 6}" stroke="#a8ecf7" stroke-width="1.2" stroke-opacity=".45"/>
    ${FLOORS.map(f => `<ellipse class="bd-ring" data-n="${f.n}" cx="${coreX}" cy="${yOf(f.n) + FH - Math.max(3, FH * .09)}" rx="${cw / 2}" ry="${cw * .2}" fill="none" stroke="${bdColor(f.n)}" stroke-opacity=".8"/>`).join("")}
    <rect id="bd-trail" x="${coreX - (compact ? 1 : 1.5)}" y="${cTop}" width="${compact ? 2 : 3}" height="${cBot - cTop}" rx="1.5" fill="#e8fbff"/>
    <g id="bd-bead"><circle r="${compact ? 11 : 18}" fill="url(#bd-halo)"/><circle r="${compact ? 4 : 6}" fill="#e8fbff"/></g>
   </g>`;
  s += `</svg>`;
  host.innerHTML = s;
  TOWER.cTop = cTop; TOWER.cBot = cBot;
  $$(".bd-fl", host).forEach(g => {
    const n = +g.dataset.n;
    g.addEventListener("click", ev => {
      const w = ev.target.closest(".bd-win.lit");
      zoomFrom(ev);
      if (w) { bdStopWalk(); go(w.dataset.go); return; }
      bdStopWalk(); go("#/floor/" + n);
    });
    g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); bdStopWalk(); go("#/floor/" + n); } });
    g.addEventListener("mouseenter", () => { BD.hover = n; bdFocusChanged(); });
    g.addEventListener("mouseleave", () => { if (BD.hover === n) { BD.hover = null; bdFocusChanged(); } });
  });
  bdLight();
}
// light the tower for the floor in focus: the climbing light, the floor, the rings below it
function bdLight() {
  const host = $("#bd-tower");
  if (!host || !TOWER.yOf) return;
  const n = BD.floor ?? bdCur();
  $$(".bd-fl", host).forEach(g => {
    const k = +g.dataset.n;
    g.classList.toggle("on", k === n);
    g.classList.toggle("below", n !== null && k < n);
  });
  $$(".bd-ring", host).forEach(r => r.classList.toggle("passed", n !== null && +r.dataset.n <= n));
  const y = n === null || n === undefined ? TOWER.cBot - 6 : TOWER.yOf(n) + TOWER.FH * .45;
  const bead = $("#bd-bead", host), trail = $("#bd-trail", host);
  if (bead) bead.style.transform = `translate(${TOWER.coreX}px, ${y}px)`;
  if (trail) trail.style.transform = `scaleY(${clamp((TOWER.cBot - y) / (TOWER.cBot - TOWER.cTop), 0, 1)})`;
}

// ---- the ice core strip along the bottom: one segment per floor, the open model's real number on each ----
function bdStripHtml() {
  return `<div class="bd-core">
    <div class="bd-core-ctl">
      <button class="primary" id="bd-walk" data-tip="Walk the prompt up the building, one floor every few seconds. Space starts and stops it; the up and down arrow keys step.">Follow the prompt up</button>
      <small>the ice core: one prompt, every floor</small>
    </div>
    <div class="bd-strip" role="tablist" aria-label="The prompt at each floor">${FLOORS.map(f => `<button role="tab" data-n="${f.n}" style="--c:${fcol(f.n)}" class="st-${f.state}">
      <span class="cn" data-nonum="label">${f.n} ${esc(f.short)}</span><span class="ct">${realOf(f.n, "trace")}</span></button>`).join("")}</div>
    <div class="bd-caption" id="bd-caption"></div>
  </div>`;
}
function bdStripWire() {
  $$(".bd-strip button").forEach(b => {
    const n = +b.dataset.n;
    b.onclick = () => {
      bdStopWalk();
      if (BD.floor !== null) { go("#/floor/" + n); return; }
      BD.focus = BD.focus === n ? null : n; bdFocusChanged(true);
    };
    b.ondblclick = () => { bdStopWalk(); go("#/floor/" + n); };
    b.onmouseenter = () => { if (BD.floor === null && !BD.walking) { BD.hover = n; bdFocusChanged(); } };
    b.onmouseleave = () => { if (BD.hover === n) { BD.hover = null; bdFocusChanged(); } };
  });
  $("#bd-walk").onclick = () => BD.walking ? bdStopWalk() : bdWalk();
  bdStrip();
}
function bdStrip() {
  const n = BD.floor ?? bdCur();
  $$(".bd-strip button").forEach(b => {
    const k = +b.dataset.n;
    b.classList.toggle("on", k === n);
    b.classList.toggle("past", n !== null && k < n);
    b.setAttribute("aria-selected", k === n ? "true" : "false");
  });
  const cap = $("#bd-caption");
  if (cap) {
    const f = FLOORS[n];
    cap.innerHTML = f ? `<b data-nonum="label">Floor ${f.n}: ${esc(f.name)}.</b> ${realOf(f.n, "cap", bdP())}`
      : `<b>“${bdP()}”</b> starts in the ground and climbs. Press <b>Follow the prompt up</b>, or pick any floor.`;
  }
  const w = $("#bd-walk");
  if (w) w.textContent = BD.walking ? "Stop" : BD.focus === 11 ? "Climb again" : "Follow the prompt up";
}

// ---- the walk ----
function bdWalk() {
  BD.walking = true;
  BD.hover = null;
  const start = BD.focus !== null && BD.focus < 11 ? BD.focus : 0;
  const step = n => {
    if (!BD.walking) return;
    BD.focus = n; bdFocusChanged(true);
    BD.timer = setTimeout(() => n < 11 ? step(n + 1) : bdStopWalk(), WALK_MS);
  };
  step(start);
}
function bdStopWalk() {
  BD.walking = false;
  clearTimeout(BD.timer); BD.timer = null;
  bdStrip();
}
STOPPERS.push(view => {
  if (view !== "building") bdStopWalk();
  if (view !== "building" && view !== "floor" && BD.ro) { BD.ro.disconnect(); BD.ro = null; }
  if (view !== "floor") BD.floor = null;
});

// ---- the right-hand panel: how to read the building, or one floor's notes ----
function bdInfoLobby() {
  const c = { shown: 0, partly: 0, none: 0 };
  FLOORS.forEach(f => c[f.state]++);
  $("#info").innerHTML = `<div><span class="chip">the building</span></div>
    <h2>How to read the building</h2>
    <h3>In plain English</h3>
    <p>Local AI with the front wall taken off. Each floor does one job. Your prompt goes in at the ground and climbs to the
      roof, and on every floor you can stop and look at what happened to it there.</p>
    <div class="why"><b>The ice core.</b> The glass shaft on the right of the building is the prompt's path. The strip along the
      bottom shows the open model's own numbers on every floor: hover them to see where each came from.</div>
    <h3>Three rules</h3>
    <ul class="bd-ul"><li><b>One trace runs through every floor.</b> The same prompt, followed all the way up.</li>
      <li><b>Build a floor only when you need it.</b> The floors are a map, not a to-do list.</li>
      <li><b>Real numbers only.</b> Each one is read from the file, measured on this machine, or worked out, and says which.</li></ul>
    <h3>Today or finished</h3>
    <p><b>Today</b> shows where icecore stands: <span data-nonum="label">${c.shown} floors shown, ${c.partly} partly, ${c.none} not started</span>
      (scaffolding). <b>Finished</b> shows every floor built. Lit windows are pages you can open now; dark ones are still to build.</p>
    <p class="dim">The plan, with every file and line it was checked against: <code>docs/roadmap/ROADMAP.md</code>.</p>
    <h3>Go</h3><div class="btns"><a class="btn" href="#/floor/0">Walk in at the ground</a><a class="btn" href="#/model">Explore the model</a></div>`;
}
function bdInfoFloor(n) {
  const f = FLOORS[n], st = FLOOR_STATE[f.state];
  const room = floorHasRoom(n);
  $("#info").innerHTML = `<div><span class="chip" style="color:${fcol(n)};border-color:${fcol(n)}" data-nonum="label">floor ${n}</span>
      <span class="chip bd-st st-${f.state}" data-tip="${esc(st.tip)}">${room ? "its own room" : "today: " + st.label}</span></div>
    <h2>${esc(f.name)}</h2>
    <h3>In plain English</h3>
    <p class="bd-analogy" style="color:${fcol(n)}">${esc(f.analogy)}</p>
    <p>${esc(f.see)}</p>
    <div class="why"><b>Your prompt here.</b> ${realOf(n, "cap", bdP())}</div>
    <h3>Where it lives</h3>
    ${f.code.length ? `<ul class="bd-ul bd-code">${f.code.map(([t, p]) => `<li>${t}<br>${codeRef(p)}</li>`).join("")}</ul>`
      : `<p>Nothing yet. A search of both repos for it found nothing.</p>`}
    <p class="dim">Read on the roadmap's date; each line is cited in <code>docs/roadmap/ROADMAP.md</code>.</p>
    <h3>Not built yet</h3>
    <ul class="bd-ul">${f.next.map(t => `<li>${t}</li>`).join("")}</ul>
    ${BD.floor === n && !f.links.length ? "" : `<h3>Go</h3><div class="btns">${BD.floor === n ? "" : `<a class="btn primary" href="#/floor/${n}">Walk in</a>`}${f.links.map(([t, h]) => `<a class="btn" href="${h}">${esc(t)}</a>`).join("")}</div>`}`;
  // inside the floor, its module can add to the panel (floor 6: the Chat tab, first)
  if (BD.floor === n && room && typeof FLOOR_MODS[n].info === "function") FLOOR_MODS[n].info($("#info"));
}

// ---- the building page ----
function bdModeHtml() {
  return `<div class="bd-seg" role="group" aria-label="Show the building as">
    <button data-mode="today" aria-pressed="${BD.mode === "today"}" data-tip="Where icecore stands today: floors not started are scaffolding, partly built ones are hatched.">Today</button>
    <button data-mode="finished" aria-pressed="${BD.mode === "finished"}" data-tip="The building when every floor is built: what each floor will show.">Finished</button></div>`;
}
function bdSetMode(m) {
  BD.mode = m;
  localStorage.setItem("icecore-building-mode", m);
  $$(".bd").forEach(p => p.dataset.mode = m);
  $$(".bd-seg button").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === m));
  bdCard();
}
function bdCard() {
  const el = $("#bd-card");
  if (!el) return;
  const n = bdCur();
  if (n === null || n === undefined) {
    const c = { shown: 0, partly: 0, none: 0 };
    FLOORS.forEach(f => c[f.state]++);
    el.style.removeProperty("--fc");
    el.innerHTML = `<div class="bd-over">
      <div class="bd-k">Where icecore stands</div>
      <div class="bd-bar" data-nonum="label">${["shown", "partly", "none"].map(k => `<span class="st-${k}" style="flex:${c[k]}" data-tip="${esc(FLOOR_STATE[k].tip)}">${c[k]} ${FLOOR_STATE[k].short}</span>`).join("")}</div>
      <div class="bd-k">The build order</div>
      <div class="bd-order">${BUILD_ORDER.map((k, i) => `${i ? `<i aria-hidden="true">›</i>` : ""}<a href="#/floor/${k}" style="--c:${fcol(k)}" data-n="${k}" data-nonum="label"><b>${k}</b> ${esc(FLOORS[k].short)}</a>`).join("")}</div>
      <p class="bd-small">Sampling first: the smallest step with the biggest surprise. The floors are a map, so any of them can come next.</p>
      <div class="bd-k">The numbers on every floor</div>
      <p class="bd-small">come from the open model, ${mname()}${API.online ? "" : " (the built-in example)"}, and from this machine. Switch models in the top bar and the building follows.</p>
    </div>`;
    $$(".bd-order a", el).forEach(a => {
      a.onmouseenter = () => { BD.hover = +a.dataset.n; bdFocusChanged(); };
      a.onmouseleave = () => { BD.hover = null; bdFocusChanged(); };
    });
    bdFitZoom(el); bdFitSoon();
    return;
  }
  if (n === 0) bdMachine();
  const f = FLOORS[n], st = FLOOR_STATE[f.state], facts = realOf(n, "facts");
  el.style.setProperty("--fc", fcol(n));
  const fin = BD.mode === "finished";
  el.innerHTML = `<div class="bd-prev">
    <div class="bd-prev-head"><span class="bd-bign" data-nonum="label">${n}</span><div><h2>${esc(f.name)}</h2><p>${esc(f.an)}</p></div>
      <span class="bd-pill st-${f.state}" data-tip="${esc(st.tip)}">${floorHasRoom(n) ? "its own room" : st.label}</span></div>
    ${fin ? `<div class="bd-k">When it's finished</div><p class="bd-small">${esc(f.see)}</p><ul class="bd-ul">${f.next.map(t => `<li>${t}</li>`).join("")}</ul>`
      : `${facts.length ? `<div class="bd-k">From the open model and this machine</div><div class="bd-facts">${facts.map(([k, v]) => `<div>${esc(k)}</div><div>${v}</div>`).join("")}</div>` : ""}
        <div class="bd-k">Open today</div>
        <div class="btns">${f.links.length ? f.links.map(([t, h]) => `<a class="btn" href="${h}">${esc(t)}</a>`).join("") : `<span class="bd-small">Nothing yet: this floor is scaffolding.</span>`}</div>
        <div class="bd-k">Still to build</div><ul class="bd-ul bd-todo">${f.next.slice(0, 2).map(t => `<li>${t}</li>`).join("")}</ul>`}
    <div class="bd-prev-go"><a class="btn primary" href="#/floor/${n}">Walk in ›</a></div>
  </div>`;
  bdFitZoom(el); bdFitSoon();
}
function bdFocusChanged(fromPick) {
  bdLight(); bdStrip(); bdCard();
  const n = bdCur();
  if (BD.floor === null) {
    if (n === null || n === undefined) bdInfoLobby(); else bdInfoFloor(n);
    if (fromPick) history.replaceState(null, "", BD.focus === null ? "#/building" : "#/building/" + BD.focus);
  }
}
function bdTower(compact) {
  const host = $("#bd-tower");
  if (BD.ro) BD.ro.disconnect();
  let last = "";
  BD.ro = new ResizeObserver(() => {
    const k = host.clientWidth + "x" + host.clientHeight;
    if (k === last) return;
    last = k;
    drawTower(host, compact);
  });
  BD.ro.observe(host);
  drawTower(host, compact);
}

VIEWS.building = function (r) {
  BD.floor = null;
  BD.hover = null;
  const want = r.parts[1] !== undefined ? parseInt(r.parts[1], 10) : null;
  BD.focus = Number.isInteger(want) ? clamp(want, 0, 11) : (BD.walking ? BD.focus : null);
  const pane = newPane();
  pane.className = "pane bd no-fit";
  pane.dataset.cols = "none";
  pane.dataset.mode = BD.mode;
  pane.innerHTML = `<div class="bd-main">
      <div class="bd-tower" id="bd-tower"></div>
      <div class="bd-side">
        <div class="bd-head">
          <h1>Twelve floors between a prompt and an answer</h1>
          <p class="lead">Local AI as a building with the front wall off. Your prompt goes in at the ground and climbs to the roof.
            Pick a floor to walk in: every room is a white-box view of the same prompt.</p>
          <div class="bd-ctl">
            <label class="bd-prompt" data-tip="The prompt that climbs the building. Floors that can run it for real (Follow one word, Live) start with it."><span>Prompt</span>
              <input type="text" id="bd-prompt" maxlength="120" value="${esc(BD.prompt)}" aria-label="The prompt that climbs the building"></label>
            ${bdModeHtml()}
          </div>
        </div>
        <div class="bd-card" id="bd-card"></div>
      </div>
    </div>${bdStripHtml()}`;
  $$(".bd-seg button", pane).forEach(b => b.onclick = () => bdSetMode(b.dataset.mode));
  $("#bd-prompt").addEventListener("input", e => {
    BD.prompt = e.target.value.trim() || "Why does ice float?";
    localStorage.setItem("icecore-prompt", BD.prompt);
    bdStrip();
    const n = bdCur();
    if (n !== null && n !== undefined) bdInfoFloor(n);
  });
  bdStripWire();
  bdTower(false);
  bdFocusChanged();
};

// ---- inside one floor ----
function bdTryPrompt(where) {   // hand the building's prompt to a page that can run it for real
  if (where === "#/follow" && typeof FL !== "undefined") FL.prompt = BD.prompt;
  if (where === "#/model" && $("#dk-in")) $("#dk-in").value = BD.prompt;
  go(where);
}
VIEWS.floor = function (r) {
  const n = clamp(parseInt(r.parts[1] || "0", 10) || 0, 0, 11);
  const f = FLOORS[n], st = FLOOR_STATE[f.state];
  BD.floor = n; BD.hover = null; BD.focus = n;
  if (n === 0) bdMachine();
  const pane = newPane();
  pane.className = "pane bd bd-in no-fit";
  pane.dataset.cols = "none";
  pane.dataset.mode = BD.mode;
  pane.style.setProperty("--fc", fcol(n));
  pane.innerHTML = `<div class="bd-main">
      <div class="bd-tower compact" id="bd-tower"></div>
      <div class="bd-floor">
        <div class="bd-fhead">
          <span class="bd-bign" data-nonum="label">${n}</span>
          <div><h1>${esc(f.name)}</h1><p>${esc(f.analogy)}</p></div>
          <div class="bd-nav">
            <span class="bd-pill st-${f.state}" data-tip="${esc(st.tip)}">${floorHasRoom(n) ? "its own room" : "today: " + st.label}</span>
            <button id="bd-dn" ${n === 0 ? "disabled" : ""} data-tip="The floor below (page down)">▼ down</button>
            <button id="bd-up" ${n === 11 ? "disabled" : ""} data-tip="The floor above (page up)">▲ up</button>
            <a class="btn" href="#/building" data-tip="Back out to the whole building (Esc)">building</a>
          </div>
        </div>
        <div class="bd-room" id="bd-room"><div class="bd-room-in"></div></div>
      </div>
    </div>${bdStripHtml()}`;
  $("#bd-dn").onclick = () => go("#/floor/" + (n - 1));
  $("#bd-up").onclick = () => go("#/floor/" + (n + 1));
  const room = $("#bd-room .bd-room-in");
  if (floorHasRoom(n)) {
    room.classList.add("mod");
    try { FLOOR_MODS[n].room(room, r); } catch (e) { console.error(e); room.innerHTML = `<p class="err">This floor's room could not be drawn: ${esc(e.message)}</p>`; }
  } else room.innerHTML = bdRoomDefault(n);
  $$("[data-try]", room).forEach(b => b.onclick = () => bdTryPrompt(b.dataset.try));
  bdStripWire();
  bdTower(true);
  bdInfoFloor(n);
  bdLight();
  bdFitRoom(); bdFitSoon();
};
// the room of a floor no module has claimed yet: what exists today, and what the finished floor adds
function bdRoomDefault(n) {
  const f = FLOORS[n], facts = realOf(n, "facts");
  const tryIt = { 3: "#/follow", 4: "#/follow", 5: "#/follow" }[n];
  const today = f.links.length || facts.length ? `
    ${facts.length ? `<div class="bd-facts big">${facts.map(([k, v]) => `<div>${esc(k)}</div><div>${v}</div>`).join("")}</div>` : ""}
    ${f.links.length ? `<div class="bd-doors">${f.links.map(([t, h]) => `<a class="bd-door" href="${h}"><span class="bd-door-light"></span><b>${esc(t)}</b><small>open the page</small></a>`).join("")}</div>` : ""}
    ${tryIt && API.online ? `<button class="primary" data-try="${tryIt}">Run “${bdP()}” in Follow one word</button>` : ""}`
    : `<p class="bd-small">Nothing on this floor yet. It's scaffolding: a search of both repos found nothing for it.</p>`;
  return `<div class="bd-hero"><svg viewBox="-4 -4 56 44" aria-hidden="true">${floorIcon(n, bdColor(n))}</svg>
      <div><div class="bd-k">Your prompt on this floor</div><p>${realOf(n, "cap", bdP())}</p></div></div>
    <div class="bd-room-grid">
    <div class="card bd-today"><h3>In icecore today</h3>${today}</div>
    <div class="card bd-plan"><h3>When this floor is finished <span class="bd-pill st-none">not built yet</span></h3>
      <p class="bd-small">${esc(f.see)}</p>
      <ol class="bd-steps">${f.next.map(t => `<li>${t}</li>`).join("")}</ol>
      <p class="bd-small">The plan for this floor, and the files it stands on, are in the right-hand panel.</p>
    </div></div>`;
}
// floor 0 shows this machine: read it once (the Start page reads the same /api/machine), then draw the floor again
function bdMachine() {
  if (!API.online || STATE.machine || BD.mfetch) return;
  BD.mfetch = API.get("/api/machine").then(m => {
    STATE.machine = m;
    const r = CURRENT_ROUTE;
    if (r && r.view === "floor" && BD.floor === 0) render();
    else if (r && r.view === "building" && bdCur() === 0) bdCard();
  }).catch(e => console.error(e));
}

// the preview card and a floor module's room can be any size: shrink them (never below 70%) so the page stays one screen
// (the box keeps its size; what is inside it shrinks)
function bdFitZoom(el) {
  const inner = el && el.firstElementChild;
  if (!inner) return;
  let z = 1;
  inner.style.zoom = 1;
  for (let k = 0; k < 5 && z > .7; k++) {
    const need = el.scrollHeight, avail = el.clientHeight;
    if (need <= avail + 1) break;
    z = Math.max(.7, z * avail / need - .005);
    inner.style.zoom = z;
  }
}
const bdFitRoom = () => bdFitZoom($("#bd-room"));
const bdFitAll = () => { bdFitZoom($("#bd-card")); bdFitRoom(); };
const bdFitSoon = () => requestAnimationFrame(bdFitAll);
if (document.fonts && document.fonts.ready) document.fonts.ready.then(bdFitAll);   // the display font changes line breaks
window.addEventListener("resize", bdFitSoon);

// ---- keys on the building: space walks, up and down step, Enter walks in ----
document.addEventListener("keydown", e => {
  const v = CURRENT_ROUTE && CURRENT_ROUTE.view;
  if (v !== "building" && v !== "floor") return;
  const t = e.target instanceof Element ? e.target : document.body;
  if (t.matches("input, textarea, select")) return;
  if (v === "floor") {
    if (e.key === "PageUp" && BD.floor < 11) { e.preventDefault(); go("#/floor/" + (BD.floor + 1)); }
    if (e.key === "PageDown" && BD.floor > 0) { e.preventDefault(); go("#/floor/" + (BD.floor - 1)); }
    return;
  }
  if (e.key === " " && !t.matches("button, a, [tabindex]")) { e.preventDefault(); BD.walking ? bdStopWalk() : bdWalk(); }
  else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
    e.preventDefault(); bdStopWalk();
    const c = BD.focus ?? -1;
    BD.focus = clamp(c + (e.key === "ArrowUp" ? 1 : -1), 0, 11);
    bdFocusChanged(true);
  } else if (e.key === "Enter" && BD.focus !== null && !t.matches("button, a, [tabindex]")) go("#/floor/" + BD.focus);
});
