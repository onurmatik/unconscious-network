(function () {
  const palette = ['#818CF8', '#2DD4BF', '#FB7185', '#FCD34D', '#A78BFA', '#38BDF8', '#F97316', '#84CC16'];
  const labelPalette = ['Psyche & Perception', 'Social Constructs', 'Somatic Experience', 'Symbolic Memory', 'Language Field', 'Ritual Systems'];
  const DISTANCE_CONTRAST_EXPONENT = 1.35;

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

    renderLegend(container, baseNodes);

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
      const layoutLinks = buildLayoutLinks(baseDistances, baseEdges, nodes);
      const distanceScores = scoreDistances(layoutLinks);
      seedNodePositions(nodes, width, height, width < 520);

      nodeLayer.selectAll('*').remove();
      labelLayer.selectAll('*').remove();

      const nodeGroups = nodeLayer
        .selectAll('circle')
        .data(nodes)
        .join('circle')
        .attr('r', nodeRadius)
        .attr('fill', (node) => clusterColor(node.cluster))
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

      const compact = width < 520;

      simulation = d3.forceSimulation(nodes)
        .force('link', d3.forceLink(layoutLinks).id((node) => node.id)
          .distance((link) => layoutDistance(distanceScores.get(link), compact))
          .strength((link) => layoutStrength(distanceScores.get(link), nodes.length)))
        .force('charge', d3.forceManyBody().strength(compact ? -140 : -250))
        .force('center', d3.forceCenter(width / 2, height / 2))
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
      if (nodePopover) {
        const { width, height } = dimensions();
        const popoverWidth = 224;
        const popoverHeight = node.description ? 172 : 118;
        const left = Math.max(12, Math.min(width - popoverWidth - 12, node.x + 18));
        const top = Math.max(12, Math.min(height - popoverHeight - 12, node.y - 18));
        nodePopover.style.transform = `translate(${left}px, ${top}px)`;
        nodePopover.innerHTML = `
          <p class="mb-1 text-[10px] font-bold uppercase tracking-[0.18em] text-moss">Node Detail</p>
          <div class="font-serif text-sm font-medium text-stone-900">${escapeHtml(node.label)}</div>
          ${node.description ? `<p class="mt-1 text-xs leading-5 text-stone-500">${escapeHtml(node.description)}</p>` : ''}
          <div class="mt-2 space-y-1 border-t border-stone-100 pt-2 text-[11px]">
            <div class="flex justify-between gap-4">
              <span class="text-stone-400">Region</span>
              <span class="text-right text-stone-700">${escapeHtml(clusterLabel(node.cluster))}</span>
            </div>
            <div class="flex justify-between gap-4">
              <span class="text-stone-400">Compared with</span>
              <span class="text-stone-700">${comparedCount}</span>
            </div>
          </div>
        `;
        nodePopover.classList.remove('hidden');
        return;
      }
      if (!detailPanel) return;
      detailPanel.innerHTML = `
        <div class="font-semibold text-stone-900">${escapeHtml(node.label)}</div>
        <div class="mt-2 text-stone-500">Cluster: ${Number(node.cluster || 0) + 1}</div>
        <div class="mt-1 text-stone-500">Compared with: ${comparedCount} concepts</div>
      `;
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

  function clusterLabel(cluster) {
    const index = Math.abs(Number(cluster || 0)) % labelPalette.length;
    return labelPalette[index] || `Cluster ${Number(cluster || 0) + 1}`;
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

  function nodeRadius() {
    return 9;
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

  function layoutStrength(score, nodeCount) {
    const densityScale = Math.min(1, 32 / Math.max(1, nodeCount));
    return (0.012 + Math.pow(1 - distanceScore(score), 1.2) * 0.052) * densityScale;
  }

  function seedNodePositions(nodes, width, height, compact) {
    const radiusX = width * (compact ? 0.24 : 0.32);
    const radiusY = height * (compact ? 0.20 : 0.28);
    const count = Math.max(1, nodes.length);
    nodes.forEach((node, index) => {
      const angle = (2 * Math.PI * index) / count;
      node.x = width / 2 + Math.cos(angle) * radiusX;
      node.y = height / 2 + Math.sin(angle) * radiusY;
    });
  }

  function renderLegend(container, nodes) {
    const legendId = container.dataset.graphLegend;
    if (!legendId) return;

    const legend = document.getElementById(legendId);
    if (!legend) return;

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
