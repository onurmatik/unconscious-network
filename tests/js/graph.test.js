const test = require('node:test');
const assert = require('node:assert/strict');


function loadGraphModule(t, legend) {
  const originalGlobals = {
    document: global.document,
    window: global.window,
  };
  const modulePath = require.resolve('../../static/maps/graph.js');
  t.after(() => {
    delete require.cache[modulePath];
    Object.entries(originalGlobals).forEach(([name, value]) => {
      if (value === undefined) delete global[name];
      else global[name] = value;
    });
  });

  global.document = {
    getElementById(id) {
      return id === 'legend' ? legend : null;
    },
    querySelectorAll() {
      return [];
    },
  };
  global.window = {
    addEventListener() {},
    d3: {
      interpolateRgb() {
        return () => '#FB7185';
      },
    },
  };

  require(modulePath);
  return global.window.NetworkGraph;
}


test('anchor legend shows ranked nodes with numeric cosine similarity', (t) => {
  const legend = { dataset: {}, innerHTML: '' };
  const graph = loadGraphModule(t, legend);
  const nodes = [
    { id: 'a', label: 'Dream', anchor_rank: 1, anchor_similarity: 0.91234 },
    { id: 'b', label: 'Memory', anchor_rank: 2, anchor_similarity: 0.80123 },
  ];

  graph.renderLegend(
    { dataset: { graphLegend: 'legend' } },
    nodes,
    { anchor: { label: 'Freedom' } },
  );

  assert.equal(legend.dataset.legendMode, 'anchor');
  assert.match(legend.innerHTML, /#1/);
  assert.match(legend.innerHTML, /Dream/);
  assert.match(legend.innerHTML, /0\.912/);
  assert.match(legend.innerHTML, /cosine similarity 0\.912/);
});


test('non-anchor legend lists the six closest pairs in descending similarity order', (t) => {
  const legend = { dataset: {}, innerHTML: '' };
  const graph = loadGraphModule(t, legend);
  const nodes = Array.from({ length: 8 }, (_, index) => ({
    id: String(index),
    label: `Concept ${index}`,
    cluster: index % 2,
  }));
  const distances = [
    ['0', '1', 0.55],
    ['0', '2', 0.98],
    ['1', '2', 0.91],
    ['2', '3', 0.87],
    ['3', '4', 0.82],
    ['4', '5', 0.78],
    ['5', '6', 0.74],
    ['6', '7', 0.70],
  ].map(([source, target, similarity]) => ({ source, target, similarity }));
  const meta = {
    clusters: [
      { id: 0, label: 'Inner worlds', size: 4 },
      { id: 1, label: 'Outer worlds', size: 4 },
    ],
  };

  graph.renderLegend(
    { dataset: { graphLegend: 'legend' } },
    nodes,
    meta,
    distances,
  );

  assert.equal(legend.dataset.legendMode, 'clusters');
  assert.match(legend.innerHTML, /Closest pairs/);
  assert.match(legend.innerHTML, /Concept 0 ↔ Concept 2/);
  assert.match(legend.innerHTML, /0\.980/);
  assert.doesNotMatch(legend.innerHTML, /Concept 6 ↔ Concept 7/);
  assert.ok(legend.innerHTML.indexOf('0.980') < legend.innerHTML.indexOf('0.910'));
});
