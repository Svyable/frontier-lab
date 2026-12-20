"use strict";
const get = id => document.getElementById(id);
const pretty = value => value.replaceAll(/[-_]/g, " ");
const filters = Array.from(document.querySelectorAll("select"));
const values = (row, key) => [row[key] ?? []].flat();

function element(tag, text, href) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (href) node.href = href;
  return node;
}

async function read(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error("Cannot load " + path);
  return response.json();
}

function start([{revision, records}, atlas]) {
  const root = "https://github.com/Sudhendra/pretrain-index";
  get("upstream").href = root + "/tree/" + revision;
  get("upstream").append(" @ " + revision.slice(0, 8));
  const byId = new Map(records.map(row => [row.id, row]));
  const search = new Map();
  for (const row of records) {
    const fields = ["id", "name", "aliases", "symptoms", "symptoms_addressed", "optimizes"];
    search.set(row, pretty([...fields, ...filters.map(f => f.id)]
      .flatMap(key => values(row, key)).join(" ").toLowerCase()));
  }
  for (const filter of filters) {
    const options = new Set(records.flatMap(row => values(row, filter.id)));
    for (const key of [...options].sort()) filter.add(new Option(pretty(key), key));
  }
  const describe = row => [row.kind, row.category, row.evidence_tier]
    .filter(Boolean).map(pretty).join(" · ");

  function render() {
    const terms = pretty(get("q").value.toLowerCase()).trim().split(/\s+/);
    const matches = records.filter(row =>
      filters.every(f => !f.value || values(row, f.id).includes(f.value)) &&
      terms.every(term => search.get(row).includes(term)));
    get("count").textContent = matches.length
      ? matches.length + " of " + records.length + " entries"
      : "No matches. Try removing a filter.";
    get("results").replaceChildren(...matches.map(row => {
      const card = element("article", "");
      card.append(element("small", describe(row)), element("a", row.name, "#" + row.id),
        element("small", [...values(row, "modalities"), ...values(row, "scale_regimes")].join(" · ")));
      return card;
    }));
  }

  function inspect() {
    const panel = get("detail");
    panel.replaceChildren();
    if (!location.hash) return;
    const row = byId.get(location.hash.slice(1));
    panel.append(element("a", "Close entry", "#"));
    if (!row) return panel.append(element("p", "Entry unavailable in this snapshot."));
    panel.append(element("h2", row.name), element("p", describe(row)),
      element("a", "Read pinned entry and sources ↗", root + "/blob/" + revision + "/" + row.path));
    for (const node of atlas.nodes.filter(n => n.pretrain === row.id)) {
      panel.append(element("h3", "Frontier Lab · proposed test"),
        element("a", node.label, "index.html#" + node.id), element("p", node.test));
    }
    function group(label, ids) {
      if (!ids?.length) return;
      const list = element("ul", "");
      for (const id of ids) {
        const item = element("li", "");
        item.append(element("a", byId.get(id).name, "#" + id));
        list.append(item);
      }
      panel.append(element("h3", label), list);
    }
    group("Related techniques", row.techniques);
    for (const [relation, ids] of Object.entries(row.edges || {})) group(pretty(relation), ids);
    group("Referenced by", records.filter(r => r.techniques?.includes(row.id)).map(r => r.id));
    panel.focus({preventScroll:true});
    panel.scrollIntoView();
  }
  const form = document.querySelector("form");
  form.oninput = render;
  form.onsubmit = event => event.preventDefault();
  form.onreset = () => { location.hash = ""; setTimeout(render, 0); };
  window.addEventListener("hashchange", inspect);
  render();
  inspect();
}

Promise.all([read("pretrain.json"), read("atlas.json")]).then(start)
  .catch(error => { get("count").textContent = "Index unavailable. " + error.message; });
