(function () {
  const palette = ['#818CF8', '#2DD4BF', '#FB7185', '#FCD34D', '#A78BFA', '#38BDF8', '#F97316', '#84CC16'];
  const labelPalette = ['Psyche & Perception', 'Social Constructs', 'Somatic Experience', 'Symbolic Memory', 'Language Field', 'Ritual Systems'];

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
    const data = parseGraphData(container.dataset.graphSource);
    if (!data || !Array.isArray(data.nodes) || data.nodes.length === 0 || !window.d3) {
      container.innerHTML = '<div class="grid h-full min-h-[360px] place-items-center text-sm text-stone-500">No graph data available.</div>';
      return;
    }

    const detailPanel = container.dataset.nodeDetail ? document.getElementById(container.dataset.nodeDetail) : null;
    const baseNodes = data.nodes.map((node) => ({ ...node, id: String(node.id) }));
    const baseEdges = (data.edges || []).map((edge) => ({
      ...edge,
      sourceId: String(edge.source),
      targetId: String(edge.target),
      similarity: Number(edge.similarity || 0),
      weight: Number(edge.weight || edge.similarity || 0),
    }));

    renderLegend(container, baseNodes);

    const svg = d3.select(container).append('svg').attr('role', 'img').attr('aria-label', 'Semantic network graph');
    const root = svg.append('g');
    const linkLayer = root.append('g');
    const nodeLayer = root.append('g');
    const labelLayer = root.append('g');
    const zoom = d3.zoom().scaleExtent([0.35, 3.5]).on('zoom', (event) => root.attr('transform', event.transform));
    svg.call(zoom);

    let simulation = null;

    function dimensions() {
      const rect = container.getBoundingClientRect();
      return {
        width: Math.max(320, rect.width),
        height: Math.max(360, rect.height || 560),
      };
    }

    function currentThreshold() {
      const control = document.querySelector(`[data-edge-filter="${container.id}"]`);
      return control ? Number(control.value) : Number(data.meta?.threshold || 0.35);
    }

    function draw() {
      const { width, height } = dimensions();
      svg.attr('viewBox', `0 0 ${width} ${height}`).attr('width', width).attr('height', height);
      if (simulation) simulation.stop();

      const threshold = currentThreshold();
      const nodes = baseNodes.map((node) => ({ ...node }));
      const edges = baseEdges
        .filter((edge) => edge.similarity >= threshold)
        .map((edge) => ({ ...edge, source: edge.sourceId, target: edge.targetId }));
      const edgeScores = scoreEdges(edges);

      linkLayer.selectAll('*').remove();
      nodeLayer.selectAll('*').remove();
      labelLayer.selectAll('*').remove();

      const links = linkLayer
        .selectAll('line')
        .data(edges)
        .join('line')
        .attr('stroke', (edge) => edgeColor(edge, nodes))
        .attr('stroke-linecap', 'round')
        .attr('stroke-opacity', (edge) => 0.12 + edge.weight * 0.42)
        .attr('stroke-width', (edge) => 1 + edge.weight * 3.5);

      const nodeGroups = nodeLayer
        .selectAll('circle')
        .data(nodes)
        .join('circle')
        .attr('r', (node) => 8 + Math.min(8, Number(node.degree || 0) * 1.4))
        .attr('fill', (node) => clusterColor(node.cluster))
        .attr('stroke', '#ffffff')
        .attr('stroke-width', 2)
        .attr('filter', 'drop-shadow(0 2px 4px rgba(0, 0, 0, .08))')
        .attr('tabindex', 0)
        .attr('cursor', 'pointer')
        .on('mouseenter focus', function () {
          d3.select(this).transition().duration(160).attr('stroke-width', 3).attr('r', function (node) {
            return 11 + Math.min(9, Number(node.degree || 0) * 1.5);
          });
        })
        .on('mouseleave blur', function () {
          d3.select(this).transition().duration(160).attr('stroke-width', 2).attr('r', function (node) {
            return 8 + Math.min(8, Number(node.degree || 0) * 1.4);
          });
        })
        .on('click keydown', function (event, node) {
          if (event.type === 'keydown' && event.key !== 'Enter' && event.key !== ' ') return;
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
      const spreadX = compact ? 0.2 : 0.32;
      const spreadY = compact ? 0.23 : 0.30;

      simulation = d3.forceSimulation(nodes)
        .force('link', d3.forceLink(edges).id((node) => node.id)
          .distance((edge) => linkDistance(edgeScores.get(edge), compact))
          .strength((edge) => 0.07 + edgeScore(edgeScores.get(edge)) * 0.34))
        .force('charge', d3.forceManyBody().strength(compact ? -260 : -470))
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('x', d3.forceX((node) => width / 2 + Number(node.x || 0) * width * spreadX).strength(0.08))
        .force('y', d3.forceY((node) => height / 2 + Number(node.y || 0) * height * spreadY).strength(0.08))
        .force('collision', d3.forceCollide().radius((node) => 44 + Math.min(22, Number(node.degree || 0) * 2)))
        .alpha(0.9)
        .on('tick', () => {
          const boundsPadding = compact ? 74 : 36;
          nodes.forEach((node) => {
            node.x = Math.max(boundsPadding, Math.min(width - boundsPadding, node.x));
            node.y = Math.max(boundsPadding, Math.min(height - boundsPadding, node.y));
          });
          links
            .attr('x1', (edge) => edge.source.x)
            .attr('y1', (edge) => edge.source.y)
            .attr('x2', (edge) => edge.target.x)
            .attr('y2', (edge) => edge.target.y);
          nodeGroups
            .attr('cx', (node) => node.x)
            .attr('cy', (node) => node.y);
          labels
            .attr('x', (node) => node.x)
            .attr('y', (node) => node.y - 16);
        });
    }

    function showNodeDetail(node) {
      if (!detailPanel) return;
      const source = node.source === 'ai_expanded' ? 'AI expanded' : 'User provided';
      const description = node.description ? `<div class="mt-2 leading-5 text-stone-600">${escapeHtml(node.description)}</div>` : '';
      detailPanel.innerHTML = `
        <div class="font-semibold text-stone-900">${escapeHtml(node.label)}</div>
        ${description}
        <div class="mt-2 text-stone-500">Source: ${source}</div>
        <div class="mt-1 text-stone-500">Cluster: ${Number(node.cluster || 0) + 1}</div>
        <div class="mt-1 text-stone-500">Relationships: ${Number(node.degree || 0)}</div>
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

    const filter = document.querySelector(`[data-edge-filter="${container.id}"]`);
    if (filter) filter.addEventListener('input', draw);

    const fitButton = document.querySelector(`[data-fit-graph="${container.id}"]`);
    if (fitButton) {
      fitButton.addEventListener('click', () => {
        svg.transition().duration(240).call(zoom.transform, d3.zoomIdentity);
      });
    }

    if (window.ResizeObserver) {
      const observer = new ResizeObserver(() => draw());
      observer.observe(container);
    } else {
      window.addEventListener('resize', draw);
    }
  }

  function clusterColor(cluster) {
    return palette[Math.abs(Number(cluster || 0)) % palette.length];
  }

  function edgeColor(edge, nodes) {
    const source = nodes.find((node) => node.id === String(edge.sourceId));
    const target = nodes.find((node) => node.id === String(edge.targetId));
    if (source && target && source.cluster === target.cluster) {
      return clusterColor(source.cluster);
    }
    return '#A8A29E';
  }

  function scoreEdges(edges) {
    if (!edges.length) return new Map();
    const similarities = edges.map((edge) => edge.similarity);
    const min = Math.min(...similarities);
    const max = Math.max(...similarities);
    const range = max - min;
    const scores = new Map();
    edges.forEach((edge) => {
      const normalized = range > 0.0001 ? (edge.similarity - min) / range : edge.weight;
      scores.set(edge, Math.max(0, Math.min(1, normalized)));
    });
    return scores;
  }

  function edgeScore(value) {
    return Math.max(0, Math.min(1, Number(value || 0)));
  }

  function linkDistance(score, compact) {
    const minDistance = compact ? 58 : 72;
    const maxDistance = compact ? 170 : 235;
    return minDistance + Math.pow(1 - edgeScore(score), 1.35) * (maxDistance - minDistance);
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

  window.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-network-graph]').forEach(renderGraph);
  });
})();
