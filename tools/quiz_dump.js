// Runs the page's own quiz (web/src/quiz.js with util.js, arch.js, content.js) in Node on one header JSON and prints
// every question it can ask with its right answer: node tools/quiz_dump.js HEADER.json. Used by tools/check_quiz.py (M5-3).
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const files = ["util.js", "arch.js", "content.js", "quiz.js"];
const src = files.map(f => fs.readFileSync(path.join(__dirname, "..", "web", "src", f), "utf8")).join("\n;\n");
const h = fs.readFileSync(process.argv[2], "utf8");
const stub = { console, location: { hash: "" }, document: {}, window: {}, navigator: {}, localStorage: { getItem() { return null; }, setItem() {} },
  setTimeout, clearTimeout, setInterval, clearInterval, HashChangeEvent: function () {} };
vm.createContext(stub);
vm.runInContext(src + `\n;M = buildModel(${h}, {}); globalThis.__Q = quizBank().map(q => ({ q: q.q, right: q.right, opts: q.opts, how: q.how }));`, stub);
console.log(JSON.stringify(stub.__Q));
