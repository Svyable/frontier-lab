"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),core=require("./overlap-core.js");
const read=p=>JSON.parse(fs.readFileSync(path.join(__dirname,p),"utf8"));
assert.deepEqual(core.overlap(["a","b"],["b","c"]),{score:1/3,shared:["b"]});assert.equal(core.overlap([],["a"]).score,null);assert.equal(core.overlap(["a"],["b"]).score,0);
const atlas=read("atlas.json"),files=["fingerprints-external.json","fingerprints-applied.json","fingerprints-manifests.json"].map(read),rows=core.profiles(atlas,files);
const repoIds=new Set(atlas.nodes.filter(n=>n.type==="repo").map(n=>n.id));assert.equal(rows.length,repoIds.size);const seen=new Set();
for(const f of files)for(const r of f.records){assert(repoIds.has(r.id));assert.equal(r.repository,atlas.nodes.find(n=>n.id===r.id).url.split("/").slice(3,5).join("/"));for(const s of r.sources){assert(/^[0-9a-f]{40}$/.test(s.blob_sha));assert(s.url.startsWith("https://github.com/"));assert(["readme","manifest"].includes(s.kind));assert.equal(s.tags.length,new Set(s.tags).size);const key=r.id+"/"+s.path;assert(!seen.has(key));seen.add(key);}}
const e=core.pairs(rows,"stack");assert.equal(e.length,rows.length*(rows.length-1)/2);const groups=core.components(rows,e,.4);assert.equal(groups.flat().length,rows.length);assert.equal(new Set(groups.flat()).size,rows.length);assert.deepEqual(core.components([{id:"a"},{id:"b"},{id:"c"}],[{a:"a",b:"b",score:.5},{a:"b",b:"c",score:.5}],.4),[["a","b","c"]]);assert.equal(core.neighborhoods([{id:"a"},{id:"b"}],[{a:"a",b:"b",score:null}],.1).length,0);
console.log("Validated "+rows.length+" repositories, "+seen.size+" source records, "+e.length+" pairs");
for(const axis of ["stack","manifest","mechanisms"]){const p=core.pairs(rows,axis);console.log(axis+": "+p.filter(e=>e.score!==null).length+" comparable; top cross-cluster: "+JSON.stringify(p.filter(e=>e.cross&&e.score!==null).slice(0,3)));}
