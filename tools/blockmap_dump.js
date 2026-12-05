// Runs the page's own arch.js (with util.js) in Node on one header JSON and prints the block map it builds:
//   node tools/blockmap_dump.js HEADER.json  ->  {"arch", "n_layers", "layers": [[mixer, window, ffn, n_experts_used?], ...]}
// Used by tools/check_blockmap.py (M3-1). Nothing here is shown to anyone; it only checks the page's reading.
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const src = ["util.js", "arch.js"].map(f => fs.readFileSync(path.join(__dirname, "..", "web", "src", f), "utf8")).join("\n;\n");
const stub = { console, location: { hash: "" }, document: {}, window: {}, navigator: {}, localStorage: { getItem() { return null; }, setItem() {} },
  setTimeout, clearTimeout, setInterval, clearInterval, HashChangeEvent: function () {} };
vm.createContext(stub);
vm.runInContext(src + "\n;globalThis.__buildModel = buildModel;", stub);
const h = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const M = stub.__buildModel(h, {});
console.log(JSON.stringify({
  arch: M.arch, n_layers: M.layers.length,
  layers: M.layers.map(L => [L.mixer, L.window || 0, L.ffn]),
}));
