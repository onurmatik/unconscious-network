const test = require('node:test');
const assert = require('node:assert/strict');

const {
  layoutLabels,
  rectOverlapArea,
  rectIntersectsCircle,
} = require('../../static/maps/label-layout.js');


function denseLabels() {
  const names = [
    'Franklin D. Roosevelt',
    'George Washington Carver',
    'Mustafa Kemal Atatürk',
    'Ruth Bader Ginsburg',
    'Canan Dağdeviren',
    'Naim Süleymanoğlu',
    'Katherine Johnson',
    "Georgia O'Keeffe",
  ];
  const points = [
    [440, 300], [470, 303], [500, 298], [530, 304],
    [455, 330], [485, 328], [515, 332], [545, 327],
  ];
  return names.map((label, index) => ({
    id: String(index),
    label,
    nodeX: points[index][0],
    nodeY: points[index][1],
    width: label.length * 7.2 + 8,
    height: 17,
    nodeRadius: 9,
    cluster: index < 4 ? 0 : 1,
  }));
}


test('layout is deterministic and never mutates semantic node coordinates', () => {
  const labels = denseLabels();
  const snapshot = structuredClone(labels);
  const first = layoutLabels({ labels, width: 960, height: 640 });
  const second = layoutLabels({ labels, width: 960, height: 640 });

  assert.deepEqual(first, second);
  assert.deepEqual(labels, snapshot);
  first.placements.forEach((placement, index) => {
    assert.equal(placement.nodeX, snapshot[index].nodeX);
    assert.equal(placement.nodeY, snapshot[index].nodeY);
  });
});


test('desktop layout keeps the dense fixture fully visible and collision free', () => {
  const labels = denseLabels();
  const result = layoutLabels({ labels, width: 960, height: 640 });

  assert.equal(result.visibleMetrics.visibleCount, labels.length);
  assert.equal(result.visibleMetrics.hiddenCount, 0);
  assert.equal(result.visibleMetrics.labelPairCount, 0);
  assert.equal(result.visibleMetrics.foreignNodeCount, 0);
  assert.equal(result.visibleMetrics.obstacleCount, 0);
});


test('compact policy hides only unresolved labels and leaves visible evidence clean', () => {
  const labels = denseLabels().map((label) => ({
    ...label,
    nodeX: 110 + (label.nodeX - 440) * 0.28,
    nodeY: 105 + (label.nodeY - 298) * 0.36,
    width: label.width * 1.18,
  }));
  const result = layoutLabels({ labels, width: 240, height: 210 });
  const visible = result.placements.filter((placement) => placement.visible);

  assert.ok(result.visibleMetrics.hiddenCount > 0);
  assert.equal(result.visibleMetrics.labelPairCount, 0);
  assert.equal(result.visibleMetrics.foreignNodeCount, 0);
  assert.equal(result.visibleMetrics.obstacleCount, 0);
  visible.forEach((placement) => {
    labels.forEach((node, nodeIndex) => {
      if (nodeIndex === placement.index) return;
      assert.equal(
        rectIntersectsCircle(placement.rect, node.nodeX, node.nodeY, node.nodeRadius + 1.5),
        false,
      );
    });
  });
});


test('cluster label obstacles are never covered by visible node labels', () => {
  const labels = denseLabels();
  const obstacle = { left: 420, top: 250, right: 600, bottom: 285 };
  const result = layoutLabels({ labels, width: 960, height: 640, obstacles: [obstacle] });

  assert.equal(result.visibleMetrics.obstacleCount, 0);
  result.placements.filter((placement) => placement.visible).forEach((placement) => {
    assert.equal(rectOverlapArea(placement.rect, obstacle), 0);
  });
});


test('leader lines are finite and end at the label boundary', () => {
  const result = layoutLabels({ labels: denseLabels(), width: 960, height: 640 });
  result.placements.forEach((placement) => {
    assert.ok(Object.values(placement.leader).every(Number.isFinite));
    assert.ok(placement.leader.x2 >= placement.rect.left - 0.001);
    assert.ok(placement.leader.x2 <= placement.rect.right + 0.001);
    assert.ok(placement.leader.y2 >= placement.rect.top - 0.001);
    assert.ok(placement.leader.y2 <= placement.rect.bottom + 0.001);
  });
});
