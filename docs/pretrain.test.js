"use strict";
const assert = require("node:assert/strict");
const {records, revision} = require("./pretrain.json");
const {nodes} = require("./atlas.json");

assert.match(revision, /^[a-f0-9]{40}$/);
const index = new Map(records.map(row => [row.id, row]));
assert.equal(index.size, records.length);
const counts = {};
let edges = 0;
for (const row of records) {
  assert.match(row.id, /^[a-z0-9-]+$/);
  assert.match(row.path, /^(labs|recipes|playbooks|open-problems|techniques)\/[a-zA-Z0-9_/-]+\.md$/);
  assert.ok(row.name.trim());
  counts[row.kind] = (counts[row.kind] || 0) + 1;
  if (row.kind === "Technique") {
    assert.match(row.evidence_tier, /^T[1-5]_/);
    assert.ok(row.category && row.edges);
  }
  for (const id of row.techniques || []) assert.equal(index.get(id)?.kind, "Technique", id);
  for (const [relation, targets] of Object.entries(row.edges || {})) {
    assert.ok(["requires", "synergizes_with", "conflicts_with", "evolved_from"].includes(relation));
    assert.ok(Array.isArray(targets));
    for (const id of targets) {
      assert.equal(index.get(id)?.kind, "Technique", id);
      assert.notEqual(row.id, id);
      if (relation === "conflicts_with") assert.ok(index.get(id).edges[relation].includes(row.id));
      edges++;
    }
  }
}
assert.deepEqual(counts, {Technique:354, Lab:24, Model:13, Recipe:39, Playbook:14, "Open problem":17});
assert.equal(edges, 1450);
const linked = nodes.filter(n => n.pretrain);
assert.ok(linked.length >= 7);
for (const n of linked) assert.equal(index.get(n.pretrain)?.kind, "Technique", n.id);
console.log(records.length, "entries,", edges, "technique edges,", linked.length, "Atlas links");
