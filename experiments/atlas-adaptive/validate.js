"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),{summary}=require("./run.js");
const r=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
assert.equal(r.rows.length,40);assert.equal(new Set(r.rows.map(x=>x.seed+"/"+x.regime)).size,40);
for(const x of r.rows){assert.equal(x.candidates.length,14);assert.equal(new Set(x.candidates.map(y=>y.method)).size,14);assert(x.candidates.every(y=>Number.isInteger(y.bytes)&&y.bytes>0));assert.equal(x.adaptive.bytes,Math.min(...x.candidates.map(y=>y.bytes)));assert.equal(x.bestDirect.bytes,Math.min(...x.candidates.filter(y=>y.method.startsWith("direct-")).map(y=>y.bytes)));assert(x.adaptive.bytes<=x.bestDirect.bytes);assert.equal(x.hybrid.sections.length,4);assert.equal(x.hybrid.bytes,4+x.hybrid.sections.reduce((s,y)=>s+y.bytes,0));assert(x.hybrid.sections[0].name.startsWith("direct"));}
console.log("ADAPTIVE_SUMMARY "+JSON.stringify(summary(r)));
console.log("Verified 40 fixtures, 560 serialized candidate archives, adaptive selection and full byte accounting.");
