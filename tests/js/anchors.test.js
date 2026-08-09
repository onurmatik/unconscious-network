const test = require('node:test');
const assert = require('node:assert/strict');


function loadAnchorModule(t) {
  const originalGlobals = {
    document: global.document,
    window: global.window,
  };
  const modulePath = require.resolve('../../static/maps/anchors.js');
  t.after(() => {
    delete require.cache[modulePath];
    Object.entries(originalGlobals).forEach(([name, value]) => {
      if (value === undefined) delete global[name];
      else global[name] = value;
    });
  });

  global.document = {
    querySelectorAll() {
      return [];
    },
  };
  global.window = {
    addEventListener() {},
  };
  require(modulePath);
  return global.window.AnchorLenses;
}


function graphFixture() {
  return {
    nodes: [
      {
        id: '0', label: 'Dream', x: -0.4, y: 0.2, cluster: 0,
        anchor_similarity: 0.1, anchor_score: 0.0, anchor_rank: 2,
      },
      {
        id: '1', label: 'Freedom', x: 0.4, y: -0.2, cluster: 1,
        anchor_similarity: 0.9, anchor_score: 1.0, anchor_rank: 1,
      },
    ],
    edges: [{ source: '0', target: '1', similarity: 0.7 }],
    distances: [{ source: '0', target: '1', distance: 0.3 }],
    meta: {
      layout_model: 'raw_cosine_weighted_smacof_v1',
      anchor: { id: 'old', label: 'Old lens' },
    },
  };
}


test('No anchor strips only lens values and preserves base graph geometry', (t) => {
  const lenses = loadAnchorModule(t);
  const source = graphFixture();
  const base = lenses.stripAnchor(source);

  assert.equal(base.meta.anchor, undefined);
  assert.ok(base.nodes.every((node) => node.anchor_rank === undefined));
  assert.deepEqual(
    base.nodes.map(({ id, x, y, cluster }) => ({ id, x, y, cluster })),
    source.nodes.map(({ id, x, y, cluster }) => ({ id, x, y, cluster })),
  );
  assert.deepEqual(base.edges, source.edges);
  assert.deepEqual(base.distances, source.distances);
  assert.equal(source.meta.anchor.label, 'Old lens');
});


test('switching overlays replaces one active lens without moving graph artifacts', (t) => {
  const lenses = loadAnchorModule(t);
  const base = lenses.stripAnchor(graphFixture());
  const overlay = {
    meta: { id: 'new', label: 'New lens' },
    nodes: [
      { id: '0', anchor_similarity: 0.95, anchor_score: 1.0, anchor_rank: 1 },
      { id: '1', anchor_similarity: 0.25, anchor_score: 0.0, anchor_rank: 2 },
    ],
  };

  const active = lenses.applyOverlay(base, overlay);

  assert.equal(active.meta.anchor.label, 'New lens');
  assert.deepEqual(active.nodes.map((node) => node.anchor_rank), [1, 2]);
  assert.deepEqual(
    active.nodes.map(({ id, x, y, cluster }) => ({ id, x, y, cluster })),
    base.nodes.map(({ id, x, y, cluster }) => ({ id, x, y, cluster })),
  );
  assert.deepEqual(active.edges, base.edges);
  assert.deepEqual(active.distances, base.distances);
});


test('an incompatible cached overlay is rejected without mutating the current lens', (t) => {
  const lenses = loadAnchorModule(t);
  const current = graphFixture();
  const snapshot = structuredClone(current);

  assert.throws(
    () => lenses.applyOverlay(current, {
      meta: { id: 'broken', label: 'Broken lens' },
      nodes: [{ id: '0', anchor_similarity: 0.5, anchor_score: 0.5, anchor_rank: 1 }],
    }),
    /does not match this map version/,
  );
  assert.deepEqual(current, snapshot);
});
