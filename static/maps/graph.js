(function () {
  const palette = ['#818CF8', '#2DD4BF', '#FB7185', '#FCD34D', '#A78BFA', '#38BDF8', '#F97316', '#84CC16'];
  const labelPalette = ['Psyche & Perception', 'Social Constructs', 'Somatic Experience', 'Symbolic Memory', 'Language Field', 'Ritual Systems'];
  const DISTANCE_CONTRAST_EXPONENT = 1.35;
  const ANCHOR_RELATIVE_LAYOUT = 'anchor_relative_similarity';

  function parseGraphData(sourceId) {
    const source = document.getElementById(sourceId);
    if (!source) return null;
    try {
      return JSON.parse(source.textContent);
    } catch (error) {
      return null;
    }
  }

  function renderGraph(container) {
    if (container.networkGraphCleanup) {
      container.networkGraphCleanup();
      container.networkGraphCleanup = null;
    }
    container.innerHTML = '';

    const data = parseGraphData(container.dataset.graphSource);
    if (!data || !Array.isArray(data.nodes) || data.nodes.length === 0 || !window.d3) {
      container.innerHTML = '<div class="grid h-full min-h-[360px] place-items-center text-sm text-stone-500">No graph data available.</div>';
      return;
    }

    const detailPanel = container.dataset.nodeDetail ? document.getElementById(container.dataset.nodeDetail) : null;
    const nodePopover = container.hasAttribute('data-node-popover') ? createNodePopover(container) : null;
      const baseNodes = data.nodes.map((node) => ({ ...node, id: String(node.id) }));
    const comparedCount = Math.max(0, baseNodes.length - 1);
    const baseEdges = (data.edges || []).map((edge) => ({
      ...edge,
      sourceId: String(edge.source),
      targetId: String(edge.target),
      similarity: Number(edge.similarity || 0),
      weight: Number(edge.weight || edge.similarity || 0),
    }));
    const baseDistances = (data.distances || []).map((distance) => ({
      ...distance,
      sourceId: String(distance.source),
      targetId: String(distance.target),
      similarity: Number(distance.similarity || 0),
      distance: Number(distance.distance),
    }));

    const graphMeta = data.meta || {};
    renderLegend(container, baseNodes, graphMeta);

    const svg = d3.select(container).append('svg').attr('role', 'img').attr('aria-label', 'Semantic distance map');
    const root = svg.append('g');
    const nodeLayer = root.append('g');
    const labelLayer = root.append('g');
    const zoom = d3.zoom().scaleExtent([0.35, 3.5]).on('zoom', (event) => root.attr('transform', event.transform));
    svg.call(zoom);
    svg.on('click', () => hideNodePopover(nodePopover));

    let simulation = null;

    function dimensions() {
      const rect = container.getBoundingClientRect();
      return {
        width: Math.max(320, rect.width),
        height: Math.max(360, rect.height || 560),
      };
    }

    function draw() {
      const { width, height } = dimensions();
      svg.attr('viewBox', `0 0 ${width} ${height}`).attr('width', width).attr('height', height);
      if (simulation) simulation.stop();

      const nodes = baseNodes.map((node) => ({ ...node }));
      const compact = width < 520;
      const allLayoutLinks = buildLayoutLinks(baseDistances, baseEdges, nodes);
      const anchorRelative = isAnchorRelativeLayout(graphMeta, nodes);
      const layoutLinks = anchorRelative ? buildAnchorRelativeLinks(allLayoutLinks, nodes, graphMeta) : allLayoutLinks;
      const distanceScores = scoreDistances(layoutLinks);
      seedNodePositions(nodes, width, height, compact, anchorRelative);

      nodeLayer.selectAll('*').remove();
      labelLayer.selectAll('*').remove();

      const nodeGroups = nodeLayer
        .selectAll('circle')
        .data(nodes)
        .join('circle')
        .attr('r', nodeRadius)
        .attr('fill', nodeColor)
        .attr('stroke', '#ffffff')
        .attr('stroke-width', 2)
        .attr('filter', 'drop-shadow(0 2px 4px rgba(0, 0, 0, .08))')
        .attr('tabindex', 0)
        .attr('cursor', 'pointer')
        .on('mouseenter focus', function () {
          d3.select(this).transition().duration(160).attr('stroke-width', 3).attr('r', hoverNodeRadius);
        })
        .on('mouseleave blur', function () {
          d3.select(this).transition().duration(160).attr('stroke-width', 2).attr('r', nodeRadius);
        })
        .on('click keydown', function (event, node) {
          if (event.type === 'keydown' && event.key !== 'Enter' && event.key !== ' ') return;
          event.stopPropagation();
          showNodeDetail(node);
        });

      const labels = labelLayer
        .selectAll('text')
        .data(nodes)
        .join('text')
        .attr('class', 'graph-label')
        .attr('font-size', 12)
        .attr('font-weight', 650)
        .attr('text-anchor', 'middle')
        .attr('fill', '#1C1917')
        .text((node) => node.label);

      simulation = d3.forceSimulation(nodes)
        .force('link', d3.forceLink(layoutLinks).id((node) => node.id)
          .distance((link) => layoutDistance(distanceScores.get(link), compact))
          .strength((link) => layoutStrength(distanceScores.get(link), nodes.length, link)))
        .force('charge', d3.forceManyBody().strength((node) => anchorRelative ? anchorCharge(node, compact) : (compact ? -140 : -250)))
        .force('center', anchorRelative ? null : d3.forceCenter(width / 2, height / 2))
        .force('x', anchorRelative ? d3.forceX((node) => node.targetX || width / 2).strength((node) => node.layout_role === 'anchor' ? 0.4 : 0.18) : null)
        .force('y', anchorRelative ? d3.forceY((node) => node.targetY || height / 2).strength((node) => node.layout_role === 'anchor' ? 0.4 : 0.18) : null)
        .force('collision', d3.forceCollide().radius((node) => nodeRadius(node) + (compact ? 36 : 42)))
        .alpha(0.9)
        .stop();

      const tickCount = Math.min(280, 120 + nodes.length * 3);
      for (let index = 0; index < tickCount; index += 1) {
        simulation.tick();
      }
      positionGraphElements(nodes, nodeGroups, labels, width, height, compact);
    }

    function positionGraphElements(nodes, nodeGroups, labels, width, height, compact) {
      const boundsPadding = compact ? 74 : 36;
      nodes.forEach((node) => {
        node.x = Math.max(boundsPadding, Math.min(width - boundsPadding, node.x));
        node.y = Math.max(boundsPadding, Math.min(height - boundsPadding, node.y));
      });
      nodeGroups
        .attr('cx', (node) => node.x)
        .attr('cy', (node) => node.y);
      labels
        .attr('x', (node) => node.x)
        .attr('y', (node) => node.y - 16);
    }

    function showNodeDetail(node) {
      const nearestRows = nearestCrossSetRows(node);
      if (nodePopover) {
        const { width, height } = dimensions();
        const popoverWidth = 224;
        const anchorRows = anchorDetailRows(node, graphMeta);
        const popoverHeight = 126 + (node.description ? 54 : 0) + (nearestRows.length ? 72 : 0) + (anchorRows.length ? 56 : 0);
        const left = Math.max(12, Math.min(width - popoverWidth - 12, node.x + 18));
        const top = Math.max(12, Math.min(height - popoverHeight - 12, node.y - 18));
        nodePopover.style.transform = `translate(${left}px, ${top}px)`;
        nodePopover.innerHTML = `
          <p class="mb-1 text-[10px] font-bold uppercase tracking-[0.18em] text-moss">Node Detail</p>
          <div class="font-serif text-sm font-medium text-stone-900">${escapeHtml(node.label)}</div>
          ${node.description ? `<p class="mt-1 text-xs leading-5 text-stone-500">${escapeHtml(node.description)}</p>` : ''}
          <div class="mt-2 space-y-1 border-t border-stone-100 pt-2 text-[11px]">
            <div class="flex justify-between gap-4">
              <span class="text-stone-400">${node.set_label ? 'Set' : 'Region'}</span>
              <span class="text-right text-stone-700">${escapeHtml(node.set_label || clusterLabel(node.cluster))}</span>
            </div>
            <div class="flex justify-between gap-4">
              <span class="text-stone-400">Compared with</span>
              <span class="text-stone-700">${comparedCount}</span>
            </div>
          </div>
          ${anchorRows.length ? `
            <div class="mt-2 border-t border-stone-100 pt-2 text-[11px]">
              ${anchorRows.map((row) => `
                <div class="flex justify-between gap-4">
                  <span class="text-stone-400">${escapeHtml(row.label)}</span>
                  <span class="text-right text-stone-700">${escapeHtml(row.value)}</span>
                </div>
              `).join('')}
            </div>
          ` : ''}
          ${nearestRows.length ? `
            <div class="mt-2 border-t border-stone-100 pt-2 text-[11px]">
              <p class="mb-1 font-medium text-stone-500">Closest other sets</p>
              <div class="space-y-1">
                ${nearestRows.map((row) => `
                  <div class="flex items-center justify-between gap-2">
                    <span class="min-w-0 truncate text-stone-700">${escapeHtml(row.label)}</span>
                    <span class="shrink-0 text-stone-400">${formatSimilarity(row.similarity)} / ${formatDistance(row.distance)}</span>
                  </div>
                `).join('')}
              </div>
            </div>
          ` : ''}
        `;
        nodePopover.classList.remove('hidden');
        return;
      }
      if (!detailPanel) return;
      detailPanel.innerHTML = `
        <div class="font-semibold text-stone-900">${escapeHtml(node.label)}</div>
        <div class="mt-2 text-stone-500">${node.set_label ? `Set: ${escapeHtml(node.set_label)}` : `Cluster: ${Number(node.cluster || 0) + 1}`}</div>
        <div class="mt-1 text-stone-500">Compared with: ${comparedCount} concepts</div>
      `;
    }

    function nearestCrossSetRows(node) {
      if (!node.set_id) return [];
      const nodesById = new Map(baseNodes.map((item) => [item.id, item]));
      return baseDistances
        .map((record) => {
          const sourceId = String(record.sourceId);
          const targetId = String(record.targetId);
          if (sourceId !== node.id && targetId !== node.id) return null;
          const other = nodesById.get(sourceId === node.id ? targetId : sourceId);
          if (!other || !other.set_id || other.set_id === node.set_id) return null;
          return {
            label: other.label,
            setLabel: other.set_label,
            similarity: Number(record.similarity || 0),
            distance: numericDistance(record),
          };
        })
        .filter(Boolean)
        .sort((left, right) => left.distance - right.distance)
        .slice(0, 3);
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
    }

    draw();

    const fitButton = document.querySelector(`[data-fit-graph="${container.id}"]`);
    if (fitButton) {
      fitButton.addEventListener('click', () => {
        svg.transition().duration(240).call(zoom.transform, d3.zoomIdentity);
      });
    }

    if (window.ResizeObserver) {
      const observer = new ResizeObserver(() => draw());
      observer.observe(container);
      container.networkGraphCleanup = () => observer.disconnect();
    } else {
      const resizeHandler = () => draw();
      window.addEventListener('resize', resizeHandler);
      container.networkGraphCleanup = () => window.removeEventListener('resize', resizeHandler);
    }
  }

  function clusterColor(cluster) {
    return palette[Math.abs(Number(cluster || 0)) % palette.length];
  }

  function nodeColor(node) {
    if (hasAnchorOverlay(node)) return anchorOverlayColor(node.anchor_score);
    if (node && node.set_id) return safeColor(node.set_color) || clusterColor(node.cluster);
    return clusterColor(node ? node.cluster : 0);
  }

  function clusterLabel(cluster) {
    const index = Math.abs(Number(cluster || 0)) % labelPalette.length;
    return labelPalette[index] || `Cluster ${Number(cluster || 0) + 1}`;
  }

  function safeColor(value) {
    const color = String(value || '');
    return /^#[0-9a-f]{6}$/i.test(color) ? color : '';
  }

  function formatSimilarity(value) {
    const similarity = Number(value || 0);
    if (!Number.isFinite(similarity)) return '';
    return `${Math.round(Math.max(0, Math.min(1, similarity)) * 100)}%`;
  }

  function formatDistance(value) {
    const distance = Number(value || 0);
    if (!Number.isFinite(distance)) return '';
    return distance.toFixed(3);
  }

  function escapeHtml(value) {
    return String(value)
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#039;');
  }

  function createNodePopover(container) {
    const popover = document.createElement('div');
    popover.className = 'pointer-events-none absolute left-0 top-0 z-30 hidden w-56 rounded border border-stone-200 bg-white p-3 text-sm text-stone-700 shadow-xl';
    container.appendChild(popover);
    return popover;
  }

  function hideNodePopover(popover) {
    if (popover) popover.classList.add('hidden');
  }

  function nodeRadius(node) {
    if (hasAnchorOverlay(node)) return 8 + Number(node.anchor_score || 0) * 4;
    return node && node.layout_role === 'anchor' ? 10 : 9;
  }

  function hoverNodeRadius(node) {
    return nodeRadius(node) + 3;
  }

  function buildLayoutLinks(distances, fallbackEdges, nodes) {
    const nodeIds = new Set(nodes.map((node) => node.id));
    const records = distances.length ? distances : fallbackEdges.map((edge) => ({
      sourceId: edge.sourceId,
      targetId: edge.targetId,
      similarity: edge.similarity,
      distance: 1 - edge.similarity,
    }));

    return records
      .filter((record) => nodeIds.has(record.sourceId) && nodeIds.has(record.targetId))
      .map((record) => ({
        ...record,
        source: record.sourceId,
        target: record.targetId,
        distance: numericDistance(record),
      }));
  }

  function isAnchorRelativeLayout(meta, nodes) {
    if (!meta || meta.layout_model !== ANCHOR_RELATIVE_LAYOUT) return false;
    const hasPrimary = nodes.some((node) => node.layout_role === 'primary');
    const hasAnchor = nodes.some((node) => node.layout_role === 'anchor');
    return hasPrimary && hasAnchor;
  }

  function buildAnchorRelativeLinks(links, nodes, meta) {
    const primarySetId = String(meta.anchor_layout?.primary_set_id || '');
    const anchorSetIds = new Set((meta.anchor_layout?.anchor_set_ids || []).map((id) => String(id)));
    const primaryIds = new Set();
    const anchorIds = new Set();

    nodes.forEach((node) => {
      const setId = String(node.set_id || '');
      if (node.layout_role === 'primary' || (primarySetId && setId === primarySetId)) {
        primaryIds.add(node.id);
      } else if (node.layout_role === 'anchor' || anchorSetIds.has(setId)) {
        anchorIds.add(node.id);
      }
    });

    const filtered = links
      .map((link) => {
        const sourcePrimary = primaryIds.has(link.sourceId);
        const targetPrimary = primaryIds.has(link.targetId);
        const sourceAnchor = anchorIds.has(link.sourceId);
        const targetAnchor = anchorIds.has(link.targetId);
        if ((sourcePrimary && targetAnchor) || (targetPrimary && sourceAnchor)) {
          return { ...link, layoutKind: 'primary_anchor' };
        }
        if (sourcePrimary && targetPrimary) {
          return { ...link, layoutKind: 'primary_primary' };
        }
        return null;
      })
      .filter(Boolean);
    return filtered.length ? filtered : links;
  }

  function numericDistance(record) {
    const distance = Number(record.distance);
    if (Number.isFinite(distance)) return Math.max(0, Math.min(2, distance));
    const similarity = Number(record.similarity);
    if (Number.isFinite(similarity)) return Math.max(0, Math.min(2, 1 - similarity));
    return 1;
  }

  function scoreDistances(links) {
    if (!links.length) return new Map();
    const distances = links.map((link) => numericDistance(link));
    const min = Math.min(...distances);
    const max = Math.max(...distances);
    const range = max - min;
    const scores = new Map();
    links.forEach((link) => {
      const normalized = range > 0.0001 ? (numericDistance(link) - min) / range : 0.5;
      scores.set(link, Math.max(0, Math.min(1, normalized)));
    });
    return scores;
  }

  function distanceScore(value) {
    const score = Math.max(0, Math.min(1, Number(value || 0)));
    if (score < 0.5) {
      return 0.5 * Math.pow(score * 2, DISTANCE_CONTRAST_EXPONENT);
    }
    return 1 - 0.5 * Math.pow((1 - score) * 2, DISTANCE_CONTRAST_EXPONENT);
  }

  function layoutDistance(score, compact) {
    const minDistance = compact ? 54 : 68;
    const maxDistance = compact ? 182 : 265;
    return minDistance + distanceScore(score) * (maxDistance - minDistance);
  }

  function layoutStrength(score, nodeCount, link = null) {
    const densityScale = Math.min(1, 32 / Math.max(1, nodeCount));
    const baseStrength = (0.012 + Math.pow(1 - distanceScore(score), 1.2) * 0.052) * densityScale;
    if (link && link.layoutKind === 'primary_primary') return baseStrength * 0.18;
    if (link && link.layoutKind === 'primary_anchor') return baseStrength * 1.15;
    return baseStrength;
  }

  function anchorCharge(node, compact) {
    if (node.layout_role === 'anchor') return compact ? -70 : -110;
    return compact ? -120 : -190;
  }

  function seedNodePositions(nodes, width, height, compact, anchorRelative = false) {
    if (anchorRelative && seedProjectedNodePositions(nodes, width, height, compact)) {
      return;
    }

    const radiusX = width * (compact ? 0.24 : 0.32);
    const radiusY = height * (compact ? 0.20 : 0.28);
    const count = Math.max(1, nodes.length);
    nodes.forEach((node, index) => {
      const angle = (2 * Math.PI * index) / count;
      node.x = width / 2 + Math.cos(angle) * radiusX;
      node.y = height / 2 + Math.sin(angle) * radiusY;
    });
  }

  function seedProjectedNodePositions(nodes, width, height, compact) {
    const projectedNodes = nodes.filter((node) => Number.isFinite(Number(node.x)) && Number.isFinite(Number(node.y)));
    if (projectedNodes.length !== nodes.length) return false;

    const scale = Math.max(90, Math.min(width, height) * (compact ? 0.34 : 0.42));
    nodes.forEach((node) => {
      const projectedX = Number(node.x);
      const projectedY = Number(node.y);
      node.x = width / 2 + projectedX * scale;
      node.y = height / 2 + projectedY * scale;
      node.targetX = node.x;
      node.targetY = node.y;
      if (node.layout_role === 'anchor') {
        node.fx = node.x;
        node.fy = node.y;
      }
    });
    return true;
  }

  function renderLegend(container, nodes, meta = {}) {
    const legendId = container.dataset.graphLegend;
    if (!legendId) return;

    const legend = document.getElementById(legendId);
    if (!legend) return;

    const anchor = meta.anchor && typeof meta.anchor === 'object' ? meta.anchor : null;
    if (anchor?.label) {
      legend.innerHTML = `
        <div class="flex items-center gap-2">
          <span class="h-2 w-2 rounded-full" style="background:${anchorOverlayColor(1)}"></span>
          <span>Closer to ${escapeHtml(anchor.label)}</span>
        </div>
        <div class="flex items-center gap-2">
          <span class="h-2 w-2 rounded-full" style="background:${anchorOverlayColor(0)}"></span>
          <span>Farther</span>
        </div>
      `;
      return;
    }

    const conceptSets = setLegendItems(nodes, meta);
    if (conceptSets.length) {
      legend.innerHTML = conceptSets.map((conceptSet) => `
        <div class="flex items-center gap-2">
          <span class="h-2 w-2 rounded-full" style="background:${safeColor(conceptSet.color) || clusterColor(0)}"></span>
          <span>${escapeHtml(conceptSet.label)}</span>
        </div>
      `).join('');
      return;
    }

    const clusters = [...new Set(nodes.map((node) => Number(node.cluster || 0)))].sort((a, b) => a - b).slice(0, 6);
    if (!clusters.length) {
      legend.innerHTML = '<span>No semantic regions yet</span>';
      return;
    }

    legend.innerHTML = clusters.map((cluster, index) => `
      <div class="flex items-center gap-2">
        <span class="h-2 w-2 rounded-full" style="background:${clusterColor(cluster)}"></span>
        <span>${labelPalette[index] || `Cluster ${cluster + 1}`}</span>
      </div>
    `).join('');
  }

  function setLegendItems(nodes, meta) {
    const fromMeta = Array.isArray(meta.sets) ? meta.sets : [];
    const sets = [];
    const seen = new Set();
    fromMeta.forEach((conceptSet) => {
      const id = String(conceptSet.id || '');
      if (!id || seen.has(id)) return;
      seen.add(id);
      sets.push({
        id,
        label: conceptSet.label || id,
        color: conceptSet.color || '',
      });
    });
    nodes.forEach((node) => {
      const id = String(node.set_id || '');
      if (!id || seen.has(id)) return;
      seen.add(id);
      sets.push({
        id,
        label: node.set_label || id,
        color: node.set_color || '',
      });
    });
    return sets;
  }

  function hasAnchorOverlay(node) {
    return node && Number.isFinite(Number(node.anchor_score));
  }

  function anchorOverlayColor(value) {
    const score = Math.max(0, Math.min(1, Number(value || 0)));
    if (window.d3?.interpolateRgb) {
      return window.d3.interpolateRgb('#A8A29E', '#FB7185')(score);
    }
    return score >= 0.5 ? '#FB7185' : '#A8A29E';
  }

  function anchorDetailRows(node, meta) {
    if (!hasAnchorOverlay(node)) return [];
    const anchor = meta?.anchor && typeof meta.anchor === 'object' ? meta.anchor : {};
    const rows = [];
    if (anchor.label) {
      rows.push({ label: 'Anchor', value: anchor.label });
    }
    if (Number.isFinite(Number(node.anchor_similarity))) {
      rows.push({ label: 'Anchor closeness', value: formatSimilarity(node.anchor_similarity) });
    }
    if (Number.isFinite(Number(node.anchor_rank))) {
      rows.push({ label: 'Anchor rank', value: `#${Number(node.anchor_rank)}` });
    }
    return rows;
  }

  window.NetworkGraph = {
    render: renderGraph,
    renderAll() {
      document.querySelectorAll('[data-network-graph]').forEach(renderGraph);
    },
    renderById(id) {
      const container = document.getElementById(id);
      if (container) renderGraph(container);
    },
  };

  window.addEventListener('DOMContentLoaded', () => {
    window.NetworkGraph.renderAll();
  });
})();
