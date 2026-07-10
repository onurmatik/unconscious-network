(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.NetworkGraphLabelLayout = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DEFAULT_NODE_RADIUS = 9;
  const LABEL_GAP = 5;
  const BOUNDARY_PADDING = 8;
  const LABEL_COLLISION_PENALTY = 120000;
  const NODE_COLLISION_PENALTY = 90000;
  const OBSTACLE_COLLISION_PENALTY = 140000;
  const DISPLACEMENT_WEIGHT = 0.06;

  const directions = [
    [0, -1],
    [1, 0],
    [-1, 0],
    [0, 1],
    [Math.SQRT1_2, -Math.SQRT1_2],
    [-Math.SQRT1_2, -Math.SQRT1_2],
    [Math.SQRT1_2, Math.SQRT1_2],
    [-Math.SQRT1_2, Math.SQRT1_2],
    [Math.cos(-Math.PI / 8), Math.sin(-Math.PI / 8)],
    [Math.cos(-3 * Math.PI / 8), Math.sin(-3 * Math.PI / 8)],
    [Math.cos(-5 * Math.PI / 8), Math.sin(-5 * Math.PI / 8)],
    [Math.cos(-7 * Math.PI / 8), Math.sin(-7 * Math.PI / 8)],
    [Math.cos(Math.PI / 8), Math.sin(Math.PI / 8)],
    [Math.cos(3 * Math.PI / 8), Math.sin(3 * Math.PI / 8)],
    [Math.cos(5 * Math.PI / 8), Math.sin(5 * Math.PI / 8)],
    [Math.cos(7 * Math.PI / 8), Math.sin(7 * Math.PI / 8)],
  ];

  function centeredRect(centerX, centerY, width, height) {
    return {
      left: centerX - width / 2,
      top: centerY - height / 2,
      right: centerX + width / 2,
      bottom: centerY + height / 2,
    };
  }

  function rectOverlapArea(left, right) {
    const width = Math.max(0, Math.min(left.right, right.right) - Math.max(left.left, right.left));
    const height = Math.max(0, Math.min(left.bottom, right.bottom) - Math.max(left.top, right.top));
    return width * height;
  }

  function rectIntersectsCircle(rect, x, y, radius) {
    const nearestX = Math.min(Math.max(x, rect.left), rect.right);
    const nearestY = Math.min(Math.max(y, rect.top), rect.bottom);
    return ((x - nearestX) ** 2) + ((y - nearestY) ** 2) < radius ** 2;
  }

  function normalizeLabels(labels) {
    if (!Array.isArray(labels) || labels.length === 0) {
      throw new Error('Label layout requires at least one label.');
    }
    return labels.map((label, index) => {
      const normalized = {
        id: String(label.id ?? index),
        index,
        label: String(label.label || ''),
        nodeX: Number(label.nodeX),
        nodeY: Number(label.nodeY),
        width: Math.max(12, Number(label.width)),
        height: Math.max(12, Number(label.height)),
        nodeRadius: Math.max(1, Number(label.nodeRadius || DEFAULT_NODE_RADIUS)),
        cluster: Number(label.cluster || 0),
      };
      if (
        !normalized.label
        || ![
          normalized.nodeX,
          normalized.nodeY,
          normalized.width,
          normalized.height,
          normalized.nodeRadius,
        ].every(Number.isFinite)
      ) {
        throw new Error(`Invalid label layout input at index ${index}.`);
      }
      return normalized;
    });
  }

  function baselineCenter(label) {
    return {
      x: label.nodeX,
      y: label.nodeY - label.nodeRadius - LABEL_GAP - label.height / 2,
    };
  }

  function placement(label, centerX, centerY) {
    const baseline = baselineCenter(label);
    const rect = centeredRect(centerX, centerY, label.width, label.height);
    return {
      ...label,
      centerX,
      centerY,
      rect,
      displacement: Math.hypot(centerX - baseline.x, centerY - baseline.y),
    };
  }

  function candidatePlacements(label, width, height, boundaryPadding) {
    const candidates = [];
    const seen = new Set();
    for (const expansion of [1, 1.35, 1.75, 2.25, 2.85]) {
      for (const [directionX, directionY] of directions) {
        const horizontalClearance = label.nodeRadius + LABEL_GAP + label.width / 2;
        const verticalClearance = label.nodeRadius + LABEL_GAP + label.height / 2;
        const unclampedX = label.nodeX + directionX * horizontalClearance * expansion;
        const unclampedY = label.nodeY + directionY * verticalClearance * expansion;
        const centerX = Math.min(
          width - boundaryPadding - label.width / 2,
          Math.max(boundaryPadding + label.width / 2, unclampedX),
        );
        const centerY = Math.min(
          height - boundaryPadding - label.height / 2,
          Math.max(boundaryPadding + label.height / 2, unclampedY),
        );
        const key = `${centerX.toFixed(4)},${centerY.toFixed(4)}`;
        if (seen.has(key)) continue;
        seen.add(key);
        candidates.push(placement(label, centerX, centerY));
      }
    }
    return candidates;
  }

  function placementCost(candidate, others, labels, obstacles) {
    let cost = candidate.displacement ** 2 * DISPLACEMENT_WEIGHT;
    for (const other of others) {
      if (!other) continue;
      const area = rectOverlapArea(candidate.rect, other.rect);
      if (area > 0) cost += LABEL_COLLISION_PENALTY + area * 300;
    }
    for (const node of labels) {
      if (node.index === candidate.index) continue;
      if (rectIntersectsCircle(candidate.rect, node.nodeX, node.nodeY, node.nodeRadius + 1.5)) {
        cost += NODE_COLLISION_PENALTY;
      }
    }
    for (const obstacle of obstacles) {
      const area = rectOverlapArea(candidate.rect, obstacle);
      if (area > 0) cost += OBSTACLE_COLLISION_PENALTY + area * 300;
    }
    return cost;
  }

  function layoutMetrics(placements, labels, obstacles, visibleIndices = null) {
    const visible = visibleIndices ? new Set(visibleIndices) : null;
    const selected = placements.filter((candidate) => !visible || visible.has(candidate.index));
    let labelPairCount = 0;
    let labelOverlapArea = 0;
    let foreignNodeCount = 0;
    let obstacleCount = 0;
    for (let leftIndex = 0; leftIndex < selected.length; leftIndex += 1) {
      for (let rightIndex = leftIndex + 1; rightIndex < selected.length; rightIndex += 1) {
        const area = rectOverlapArea(selected[leftIndex].rect, selected[rightIndex].rect);
        if (area > 0) {
          labelPairCount += 1;
          labelOverlapArea += area;
        }
      }
    }
    for (const candidate of selected) {
      for (const node of labels) {
        if (node.index === candidate.index) continue;
        if (rectIntersectsCircle(candidate.rect, node.nodeX, node.nodeY, node.nodeRadius + 1.5)) {
          foreignNodeCount += 1;
        }
      }
      for (const obstacle of obstacles) {
        if (rectOverlapArea(candidate.rect, obstacle) > 0) obstacleCount += 1;
      }
    }
    return {
      visibleCount: selected.length,
      hiddenCount: placements.length - selected.length,
      labelPairCount,
      labelOverlapArea,
      foreignNodeCount,
      obstacleCount,
    };
  }

  function globalCost(placements, labels, obstacles) {
    const metrics = layoutMetrics(placements, labels, obstacles);
    const displacementCost = placements.reduce(
      (total, candidate) => total + candidate.displacement ** 2,
      0,
    );
    return (
      metrics.labelPairCount * LABEL_COLLISION_PENALTY
      + metrics.labelOverlapArea * 300
      + metrics.foreignNodeCount * NODE_COLLISION_PENALTY
      + metrics.obstacleCount * OBSTACLE_COLLISION_PENALTY
      + displacementCost * DISPLACEMENT_WEIGHT
    );
  }

  function solveLabelLayout(labels, width, height, obstacles, passes = 8) {
    const candidates = labels.map((label) => candidatePlacements(label, width, height, BOUNDARY_PADDING));
    const density = labels.map((label, index) => labels.reduce((count, other, otherIndex) => {
      if (index === otherIndex) return count;
      return count + (Math.hypot(other.nodeX - label.nodeX, other.nodeY - label.nodeY) < 150 ? 1 : 0);
    }, 0));
    const order = labels.map((_, index) => index).sort((left, right) => (
      density[right] - density[left]
      || labels[right].width - labels[left].width
      || labels[left].label.localeCompare(labels[right].label)
      || left - right
    ));

    const chosen = new Array(labels.length).fill(null);
    for (const index of order) {
      let best = null;
      let bestCost = Infinity;
      for (const candidate of candidates[index]) {
        const cost = placementCost(candidate, chosen, labels, obstacles);
        if (cost < bestCost) {
          best = candidate;
          bestCost = cost;
        }
      }
      chosen[index] = best;
    }

    let currentScore = globalCost(chosen, labels, obstacles);
    for (let pass = 0; pass < Math.max(0, passes); pass += 1) {
      let improved = false;
      for (const index of order) {
        const original = chosen[index];
        let best = original;
        let bestScore = currentScore;
        for (const candidate of candidates[index]) {
          if (candidate === original) continue;
          const proposal = chosen.slice();
          proposal[index] = candidate;
          const score = globalCost(proposal, labels, obstacles);
          if (score < bestScore - 0.000001) {
            best = candidate;
            bestScore = score;
          }
        }
        if (best !== original) {
          chosen[index] = best;
          currentScore = bestScore;
          improved = true;
        }
      }
      if (!improved) break;
    }
    return chosen;
  }

  function collisionFreeIndices(placements, labels, obstacles) {
    const safe = placements
      .filter((candidate) => {
        const hitsNode = labels.some((node) => (
          node.index !== candidate.index
          && rectIntersectsCircle(candidate.rect, node.nodeX, node.nodeY, node.nodeRadius + 1.5)
        ));
        const hitsObstacle = obstacles.some((obstacle) => rectOverlapArea(candidate.rect, obstacle) > 0);
        return !hitsNode && !hitsObstacle;
      })
      .map((candidate) => candidate.index);
    const conflicts = new Map(safe.map((index) => [index, new Set()]));
    for (let leftOffset = 0; leftOffset < safe.length; leftOffset += 1) {
      for (let rightOffset = leftOffset + 1; rightOffset < safe.length; rightOffset += 1) {
        const left = safe[leftOffset];
        const right = safe[rightOffset];
        if (rectOverlapArea(placements[left].rect, placements[right].rect) > 0) {
          conflicts.get(left).add(right);
          conflicts.get(right).add(left);
        }
      }
    }
    const byFewestConflicts = safe.slice().sort((left, right) => (
      conflicts.get(left).size - conflicts.get(right).size || left - right
    ));
    const byFewestThenLongest = safe.slice().sort((left, right) => (
      conflicts.get(left).size - conflicts.get(right).size
      || placements[right].label.length - placements[left].label.length
      || left - right
    ));
    const orders = [byFewestConflicts, byFewestThenLongest, safe, safe.slice().reverse()];
    const selections = orders.map((order) => {
      const selected = [];
      for (const index of order) {
        if (selected.every((other) => !conflicts.get(other).has(index))) selected.push(index);
      }
      return selected.sort((left, right) => left - right);
    });
    selections.sort((left, right) => (
      right.length - left.length || left.join(',').localeCompare(right.join(','))
    ));
    return selections[0];
  }

  function leaderLine(placement) {
    const dx = placement.centerX - placement.nodeX;
    const dy = placement.centerY - placement.nodeY;
    const distance = Math.hypot(dx, dy) || 1;
    const startRadius = placement.nodeRadius + 2;
    const startX = placement.nodeX + (dx / distance) * startRadius;
    const startY = placement.nodeY + (dy / distance) * startRadius;
    const scaleX = dx === 0 ? Infinity : (placement.width / 2) / Math.abs(dx);
    const scaleY = dy === 0 ? Infinity : (placement.height / 2) / Math.abs(dy);
    const edgeScale = Math.min(scaleX, scaleY);
    return {
      x1: startX,
      y1: startY,
      x2: placement.centerX - dx * edgeScale,
      y2: placement.centerY - dy * edgeScale,
    };
  }

  function layoutLabels({ labels: inputLabels, width, height, obstacles = [], passes = 8 }) {
    const viewportWidth = Number(width);
    const viewportHeight = Number(height);
    if (![viewportWidth, viewportHeight].every(Number.isFinite) || viewportWidth <= 0 || viewportHeight <= 0) {
      throw new Error('Label layout requires a positive finite viewport.');
    }
    const labels = normalizeLabels(inputLabels);
    const normalizedObstacles = obstacles.map((obstacle) => ({
      left: Number(obstacle.left),
      top: Number(obstacle.top),
      right: Number(obstacle.right),
      bottom: Number(obstacle.bottom),
    }));
    const placements = solveLabelLayout(
      labels,
      viewportWidth,
      viewportHeight,
      normalizedObstacles,
      passes,
    );
    const visibleIndices = collisionFreeIndices(placements, labels, normalizedObstacles);
    const visible = new Set(visibleIndices);
    const decorated = placements.map((candidate) => ({
      ...candidate,
      visible: visible.has(candidate.index),
      leader: leaderLine(candidate),
    }));
    return {
      placements: decorated,
      allMetrics: layoutMetrics(placements, labels, normalizedObstacles),
      visibleMetrics: layoutMetrics(placements, labels, normalizedObstacles, visibleIndices),
    };
  }

  return {
    layoutLabels,
    centeredRect,
    rectOverlapArea,
    rectIntersectsCircle,
  };
});
