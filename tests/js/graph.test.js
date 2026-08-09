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
  assert.match(legend.innerHTML, /0\.91/);
  assert.match(legend.innerHTML, /cosine similarity 0\.91/);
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
  assert.match(legend.innerHTML, /0\.98/);
  assert.doesNotMatch(legend.innerHTML, /Concept 6 ↔ Concept 7/);
  assert.ok(legend.innerHTML.indexOf('0.98') < legend.innerHTML.indexOf('0.91'));
});


test('node collision pass opens glyph overlaps while preserving semantic coordinates', (t) => {
  const graph = loadGraphModule(t, { dataset: {}, innerHTML: '' });
  const nodes = [
    { id: 'a', x: 100, y: 100 },
    { id: 'b', x: 100, y: 100 },
    { id: 'c', x: 220, y: 160 },
  ];

  const metrics = graph.separateOverlappingNodes(nodes, 320, 240);

  assert.equal(metrics.overlapCount, 0);
  assert.ok(Math.hypot(nodes[1].x - nodes[0].x, nodes[1].y - nodes[0].y) >= 20.75);
  assert.deepEqual(
    nodes.map(({ semanticX, semanticY }) => [semanticX, semanticY]),
    [[100, 100], [100, 100], [220, 160]],
  );
  assert.ok(nodes[0].displayDisplacement > 0);
  assert.ok(nodes[1].displayDisplacement > 0);
  assert.equal(nodes[2].displayDisplacement, 0);
});


function clusterVariant(count, nodeIds) {
  const clusters = Array.from({ length: count }, (_, clusterId) => {
    const memberIds = nodeIds.filter((_, index) => index % count === clusterId);
    return {
      id: clusterId,
      label: `Theme ${count}-${clusterId}`,
      rationale: `Shared theme ${clusterId}`,
      member_ids: memberIds,
      size: memberIds.length,
    };
  });
  return {
    cluster_count: count,
    requested_cluster_count: count,
    cluster_method: 'average_linkage_fixed_count_v1',
    cluster_selection_mode: 'fixed_count',
    cluster_silhouette: 0.5,
    clusters,
  };
}


test('cluster variants validate and resolve without moving semantic nodes', (t) => {
  const graph = loadGraphModule(t, { dataset: {}, innerHTML: '' });
  const nodeIds = ['0', '1', '2', '3'];
  const variants = [2, 3, 4].map((count) => clusterVariant(count, nodeIds));
  const defaultVariant = variants[1];
  const defaultAssignments = new Map(
    defaultVariant.clusters.flatMap((cluster) => (
      cluster.member_ids.map((memberId) => [memberId, cluster.id])
    )),
  );
  const data = {
    nodes: nodeIds.map((id, index) => ({
      id,
      label: `Node ${id}`,
      x: index * 0.1,
      y: index * -0.2,
      cluster: defaultAssignments.get(id),
    })),
    edges: [{ source: '0', target: '1', similarity: 0.8, weight: 0.8 }],
    distances: [{ source: '0', target: '1', distance: 0.2 }],
    meta: {
      default_cluster_count: 3,
      cluster_count: 3,
      clusters: defaultVariant.clusters,
      cluster_variants: variants,
    },
  };

  assert.equal(graph.clusterVariantContractError(data, data.nodes), '');
  assert.deepEqual(graph.clusterVariantCounts(data), [2, 3, 4]);

  const resolved = graph.resolveClusterVariant(data, 2);
  assert.equal(resolved.meta.cluster_count, 2);
  assert.deepEqual(
    resolved.nodes.map(({ x, y }) => [x, y]),
    data.nodes.map(({ x, y }) => [x, y]),
  );
  assert.deepEqual(resolved.nodes.map((node) => node.cluster), [0, 1, 0, 1]);
  assert.equal(resolved.edges, data.edges);
  assert.equal(resolved.distances, data.distances);
  assert.deepEqual(
    graph.clusterReference(resolved.nodes[0], resolved.meta),
    {
      id: 0,
      label: 'Theme 2-0',
      rationale: 'Shared theme 0',
      color: '#818CF8',
    },
  );
  assert.equal(data.meta.cluster_count, 3);
});


test('cluster variant validation rejects duplicate or incomplete membership', (t) => {
  const graph = loadGraphModule(t, { dataset: {}, innerHTML: '' });
  const nodeIds = ['0', '1', '2'];
  const variants = [2, 3].map((count) => clusterVariant(count, nodeIds));
  variants[0].clusters[1].member_ids.push('0');
  variants[0].clusters[1].size += 1;
  const defaultVariant = variants[1];
  const data = {
    nodes: nodeIds.map((id, index) => ({ id, cluster: index })),
    meta: {
      default_cluster_count: 3,
      cluster_count: 3,
      clusters: defaultVariant.clusters,
      cluster_variants: variants,
    },
  };

  assert.match(
    graph.clusterVariantContractError(data, data.nodes),
    /cover each node exactly once/,
  );
});


test('legacy graphs expose no switch options and keep their single clustering', (t) => {
  const graph = loadGraphModule(t, { dataset: {}, innerHTML: '' });
  const data = {
    nodes: [
      { id: '0', cluster: 0, x: -0.5, y: 0 },
      { id: '1', cluster: 0, x: 0.5, y: 0 },
    ],
    meta: {
      cluster_count: 1,
      clusters: [{ id: 0, label: 'Legacy cluster' }],
    },
  };

  assert.equal(graph.clusterVariantContractError(data, data.nodes), '');
  assert.deepEqual(graph.clusterVariantCounts(data), []);
  assert.equal(graph.resolveClusterVariant(data, 3), data);
});
