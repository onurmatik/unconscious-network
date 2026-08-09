(function () {
  const palette = ['#818CF8', '#2DD4BF', '#FB7185', '#FCD34D', '#A78BFA', '#38BDF8', '#F97316', '#84CC16'];
  const SEMANTIC_MDS_LAYOUT = 'raw_cosine_weighted_smacof_v1';

  function parseGraphData(sourceId) {
    const source = document.getElementById(sourceId);
    if (!source) return null;
    try {
      return JSON.parse(source.textContent);
    } catch (error) {
      console.error('[NetworkGraph] Invalid graph JSON.', error);
      return null;
    }
  }

  function renderGraphError(container, message) {
    console.error(`[NetworkGraph] ${message}`);
    container.dataset.graphError = 'true';
    container.innerHTML = `
      <div class="grid h-full min-h-[360px] place-items-center px-6 text-center" role="alert" data-graph-error>
        <div>
          <p class="text-sm font-semibold text-rose-800">Graph rendering failed</p>
          <p class="mt-1 max-w-xl text-xs leading-5 text-stone-500">${escapeHtml(message)}</p>
        </div>
      </div>
    `;
    const legendId = container.dataset.graphLegend;
    const legend = legendId ? document.getElementById(legendId) : null;
    if (legend) legend.innerHTML = '';
    const clusterSwitch = document.querySelector(`[data-cluster-switch="${container.id}"]`);
    if (clusterSwitch) {
      clusterSwitch.classList.add('hidden');
      clusterSwitch.classList.remove('flex');
      clusterSwitch.innerHTML = '';
    }
  }

  function semanticGraphContractError(data, nodes) {
    const meta = data.meta || {};
    if (meta.layout_model !== SEMANTIC_MDS_LAYOUT) {
      return `Unsupported layout model: ${meta.layout_model || 'missing'}. Expected ${SEMANTIC_MDS_LAYOUT}.`;
    }

    const coordinateRadius = meta.coordinate_max_radius;
    if (!hasFiniteNumber(coordinateRadius) || coordinateRadius <= 0) {
      return 'Semantic projection metadata must include a positive coordinate_max_radius.';
    }
    if (!hasSemanticCoordinates(nodes)) {
      return 'Semantic projection nodes must contain finite, non-degenerate x/y coordinates.';
    }
    if (nodes.some((node) => Math.hypot(node.x, node.y) > coordinateRadius + 0.00001)) {
      return 'Semantic projection coordinates exceed coordinate_max_radius.';
    }

    const nodeIds = nodes.map((node) => String(node.id || ''));
    if (nodeIds.some((id) => !id) || new Set(nodeIds).size !== nodes.length) {
      return 'Semantic projection nodes must have unique, non-empty ids.';
    }

    if (!Array.isArray(meta.clusters) || meta.clusters.length === 0) {
      return 'Semantic projection metadata must include clusters.';
    }
    if (!Number.isInteger(meta.cluster_count) || meta.cluster_count !== meta.clusters.length) {
      return 'cluster_count must match the clusters metadata length.';
    }
    const clusterIds = new Set();
    for (const cluster of meta.clusters) {
      const clusterId = cluster?.id;
      if (!Number.isInteger(clusterId) || clusterIds.has(clusterId) || !String(cluster?.label || '').trim()) {
        return 'Every semantic cluster must have a unique integer id and a non-empty label.';
      }
      clusterIds.add(clusterId);
    }
    if (nodes.some((node) => !Number.isInteger(node.cluster) || !clusterIds.has(node.cluster))) {
      return 'Every node cluster id must exist in meta.clusters.';
    }

    const setNodes = nodes.filter((node) => node.set_id);
    if (setNodes.length) {
      if (!Array.isArray(meta.sets) || meta.sets.length === 0) {
        return 'Multi-set graphs must include meta.sets.';
      }
      const setsById = new Map();
      for (const conceptSet of meta.sets) {
        const setId = String(conceptSet?.id || '');
        if (!setId || setsById.has(setId) || !String(conceptSet?.label || '').trim() || !safeColor(conceptSet?.color)) {
          return 'Every concept set must have a unique id, label, and six-digit hex color.';
        }
        setsById.set(setId, conceptSet);
      }
      if (setNodes.some((node) => !setsById.has(String(node.set_id)) || !safeColor(node.set_color))) {
        return 'Every multi-set node must reference a set and its six-digit hex color.';
      }
    }

    if (meta.anchor) {
      if (!String(meta.anchor.label || '').trim()) {
        return 'Anchor metadata must include a label.';
      }
      if (nodes.some((node) => (
        !hasFiniteNumber(node.anchor_score)
        || node.anchor_score < 0
        || node.anchor_score > 1
        || !hasFiniteNumber(node.anchor_similarity)
        || node.anchor_similarity < -1
        || node.anchor_similarity > 1
        || !Number.isInteger(node.anchor_rank)
        || node.anchor_rank < 1
      ))) {
        return 'Every anchored node must include bounded similarity scores and an integer rank.';
      }
      const rankedNodes = nodes.slice().sort((left, right) => (
        right.anchor_similarity - left.anchor_similarity
        || String(left.label || '').localeCompare(String(right.label || ''))
      ));
      if (rankedNodes.some((node, index) => node.anchor_rank !== index + 1)) {
        return 'Anchor ranks must match descending anchor similarity.';
      }
    }

    const expectedDistanceCount = (nodes.length * (nodes.length - 1)) / 2;
    if (!Array.isArray(data.distances) || data.distances.length !== expectedDistanceCount) {
      return `Semantic projection requires ${expectedDistanceCount} all-pair distance records.`;
    }
    const requiredDistanceFields = [
      'similarity',
      'distance',
      'relative_similarity',
      'cluster_distance',
      'layout_distance',
    ];
    const validNodeIds = new Set(nodeIds);
    const pairKeys = new Set();
    for (const record of data.distances) {
      if (requiredDistanceFields.some((field) => !hasFiniteNumber(record?.[field]))) {
        return 'Every distance record must contain finite raw and relative geometry values.';
      }
      if (
        record.similarity < -1
        || record.similarity > 1
        || record.distance < 0
        || record.distance > 2
        || record.relative_similarity < -1
        || record.relative_similarity > 1
        || record.cluster_distance < 0
        || record.cluster_distance > 1
        || record.layout_distance < 0
        || record.layout_distance > 2
        || Math.abs(record.distance - (1 - record.similarity)) > 0.000002
        || Math.abs(record.layout_distance - record.distance) > 0.000001
      ) {
        return 'Raw cosine and layout distances must use the same bounded pair geometry.';
      }
      const sourceId = record.source;
      const targetId = record.target;
      if (typeof sourceId !== 'string' || typeof targetId !== 'string') {
        return 'Distance record source and target ids must be strings.';
      }
      if (!validNodeIds.has(sourceId) || !validNodeIds.has(targetId) || sourceId === targetId) {
        return 'Every distance record must reference two different graph nodes.';
      }
      const pairKey = [sourceId, targetId].sort().join('\u0000');
      if (pairKeys.has(pairKey)) {
        return 'All-pair distance records must be unique.';
      }
      pairKeys.add(pairKey);
    }
    return '';
  }

  function clusterVariantCounts(data) {
    const variants = Array.isArray(data?.meta?.cluster_variants)
      ? data.meta.cluster_variants
      : [];
    return variants
      .map((variant) => Number(variant?.cluster_count))
      .filter((count) => Number.isInteger(count))
      .sort((left, right) => left - right);
  }

  function clusterVariantContractError(data, nodes) {
    const variants = data?.meta?.cluster_variants;
    if (variants === undefined || variants === null) return '';
    if (!Array.isArray(variants) || variants.length === 0) {
      return 'cluster_variants must be a non-empty list.';
    }

    const nodeIds = new Set(nodes.map((node) => String(node.id || '')));
    const expectedCounts = [];
    for (let count = 2; count <= Math.min(4, nodes.length); count += 1) {
      expectedCounts.push(count);
    }
    const defaultCount = Number(data.meta.default_cluster_count);
    const expectedDefault = Math.min(3, nodes.length);
    if (!Number.isInteger(defaultCount) || defaultCount !== expectedDefault) {
      return 'default_cluster_count does not match the graph size.';
    }

    const variantsByCount = new Map();
    for (const variant of variants) {
      const count = Number(variant?.cluster_count);
      if (
        !Number.isInteger(count)
        || !expectedCounts.includes(count)
        || variantsByCount.has(count)
        || Number(variant?.requested_cluster_count) !== count
        || variant?.cluster_method !== 'average_linkage_fixed_count_v1'
        || variant?.cluster_selection_mode !== 'fixed_count'
        || !hasFiniteNumber(variant?.cluster_silhouette)
        || !Array.isArray(variant?.clusters)
        || variant.clusters.length !== count
      ) {
        return 'Cluster variant metadata is invalid.';
      }

      const assignments = new Map();
      const clusterIds = new Set();
      for (const cluster of variant.clusters) {
        const clusterId = cluster?.id;
        const memberIds = cluster?.member_ids;
        if (
          !Number.isInteger(clusterId)
          || clusterIds.has(clusterId)
          || !String(cluster?.label || '').trim()
          || !Array.isArray(memberIds)
          || memberIds.length === 0
          || Number(cluster?.size) !== memberIds.length
        ) {
          return 'Cluster variant records are invalid.';
        }
        clusterIds.add(clusterId);
        for (const memberId of memberIds) {
          if (typeof memberId !== 'string' || !nodeIds.has(memberId) || assignments.has(memberId)) {
            return 'Cluster variant members must cover each node exactly once.';
          }
          assignments.set(memberId, clusterId);
        }
      }
      if (assignments.size !== nodeIds.size) {
        return 'Cluster variant members must cover each node exactly once.';
      }
      variantsByCount.set(count, { variant, assignments });
    }

    if (
      variantsByCount.size !== expectedCounts.length
      || expectedCounts.some((count) => !variantsByCount.has(count))
    ) {
      return 'Cluster variants are incomplete.';
    }
    const defaultVariant = variantsByCount.get(defaultCount);
    if (
      Number(data.meta.cluster_count) !== defaultCount
      || JSON.stringify(data.meta.clusters) !== JSON.stringify(defaultVariant.variant.clusters)
      || nodes.some((node) => node.cluster !== defaultVariant.assignments.get(String(node.id)))
    ) {
      return 'Top-level clusters must match the default cluster variant.';
    }
    return '';
  }

  function resolveClusterVariant(data, requestedCount) {
    const variants = Array.isArray(data?.meta?.cluster_variants)
      ? data.meta.cluster_variants
      : [];
    if (!variants.length) return data;
    const fallbackCount = Number(data.meta.default_cluster_count);
    const count = Number.isInteger(Number(requestedCount))
      ? Number(requestedCount)
      : fallbackCount;
    const variant = variants.find((item) => Number(item?.cluster_count) === count);
    if (!variant) return null;

    const assignments = new Map();
    for (const cluster of variant.clusters || []) {
      for (const memberId of cluster.member_ids || []) {
        assignments.set(String(memberId), cluster.id);
      }
    }
    const resolvedMeta = {
      ...data.meta,
      ...variant,
      cluster_variants: data.meta.cluster_variants,
      default_cluster_count: data.meta.default_cluster_count,
    };
    if (!Object.hasOwn(variant, 'cluster_labels_stale')) {
      delete resolvedMeta.cluster_labels_stale;
    }
    return {
      ...data,
      nodes: data.nodes.map((node) => ({
        ...node,
        cluster: assignments.get(String(node.id)),
      })),
      meta: resolvedMeta,
    };
  }

  function clusterSwitchButtonClass(selected) {
    return [
      'flex h-7 min-w-7 items-center justify-center rounded px-2 text-[11px] font-semibold transition-colors',
      selected
        ? 'bg-white text-ink shadow-sm'
        : 'text-ink/50 hover:text-ink',
    ].join(' ');
  }

  function renderClusterSwitchControl(control, counts, selectedCount) {
    if (!control) return;
    const visible = counts.length > 1;
    control.classList.toggle('hidden', !visible);
    control.classList.toggle('flex', visible);
    if (!visible) {
      control.innerHTML = '';
      return;
    }
    control.innerHTML = `
      <span class="hidden text-[10px] font-bold uppercase tracking-wider text-ink/40 sm:inline">Clusters</span>
      <div class="inline-flex items-stretch rounded border border-ink/15 bg-paper p-0.5 shadow-sm" role="group" aria-label="Cluster count">
        ${counts.map((count) => `
          <button
            class="${clusterSwitchButtonClass(count === selectedCount)}"
            type="button"
            data-cluster-count="${count}"
            aria-pressed="${count === selectedCount}"
            aria-label="Show ${count} clusters"
          >${count}</button>
        `).join('')}
      </div>
    `;
  }

  function updateClusterSwitchSelection(control, selectedCount) {
    if (!control) return;
    control.querySelectorAll('[data-cluster-count]').forEach((button) => {
      const selected = Number(button.dataset.clusterCount) === selectedCount;
      button.className = clusterSwitchButtonClass(selected);
      button.setAttribute('aria-pressed', String(selected));
    });
  }

  function renderGraph(container) {
    if (container.networkGraphCleanup) {
      container.networkGraphCleanup();
      container.networkGraphCleanup = null;
    }
    container.innerHTML = '';
    delete container.dataset.graphError;
    let active = true;
    const isStatic = container.hasAttribute('data-graph-static');

    const sourceData = parseGraphData(container.dataset.graphSource);
    if (sourceData && typeof sourceData.error === 'string' && sourceData.error.trim()) {
      renderGraphError(container, sourceData.error);
      return;
    }
    if (!sourceData || !Array.isArray(sourceData.nodes) || sourceData.nodes.length === 0) {
      renderGraphError(container, 'Graph payload must contain at least one node.');
      return;
    }
    if (
      !window.d3
      || typeof window.d3.select !== 'function'
      || typeof window.d3.polygonHull !== 'function'
      || typeof window.d3.zoom !== 'function'
      || typeof window.d3.line !== 'function'
      || typeof window.d3.interpolateRgb !== 'function'
      || !window.d3.curveCatmullRomClosed
    ) {
      renderGraphError(container, 'D3 v7 is required but was not loaded completely.');
      return;
    }
    if (!window.NetworkGraphLabelLayout || typeof window.NetworkGraphLabelLayout.layoutLabels !== 'function') {
      renderGraphError(container, 'Collision-aware label layout is required but was not loaded.');
      return;
    }
    if (!window.ResizeObserver) {
      renderGraphError(container, 'ResizeObserver is required but is not available.');
      return;
    }
    if (sourceData.nodes.some((node) => typeof node?.id !== 'string' || !node.id)) {
      renderGraphError(container, 'Semantic projection node ids must be non-empty strings.');
      return;
    }

    const sourceNodes = sourceData.nodes.map((node) => ({ ...node, id: String(node.id) }));
    const variantError = clusterVariantContractError(sourceData, sourceNodes);
    if (variantError) {
      renderGraphError(container, variantError);
      return;
    }
    const availableClusterCounts = clusterVariantCounts(sourceData);
    const requestedClusterCount = Number(container.dataset.clusterCount);
    const initialClusterCount = availableClusterCounts.includes(requestedClusterCount)
      ? requestedClusterCount
      : Number(sourceData.meta?.default_cluster_count);
    let data = resolveClusterVariant(sourceData, initialClusterCount);
    if (!data) {
      renderGraphError(container, 'Requested cluster variant is unavailable.');
      return;
    }

    const detailPanel = container.dataset.nodeDetail ? document.getElementById(container.dataset.nodeDetail) : null;
    const nodePopover = !isStatic && container.hasAttribute('data-node-popover')
      ? createNodePopover(container)
      : null;
    let baseNodes = data.nodes.map((node) => ({ ...node, id: String(node.id) }));
    let graphMeta = data.meta || {};
    const contractError = semanticGraphContractError(data, baseNodes);
    if (contractError) {
      renderGraphError(container, contractError);
      return;
    }
    const comparedCount = Math.max(0, baseNodes.length - 1);
    const baseDistances = (data.distances || []).map((distance) => ({
      ...distance,
      sourceId: String(distance.source),
      targetId: String(distance.target),
      similarity: Number(distance.similarity),
      distance: Number(distance.distance),
      relative_similarity: Number(distance.relative_similarity),
      cluster_distance: Number(distance.cluster_distance),
      layout_distance: Number(distance.layout_distance),
    }));

    renderLegend(container, baseNodes, graphMeta, baseDistances);

    const svg = d3.select(container)
      .append('svg')
      .attr('role', 'img')
      .attr('focusable', 'false')
      .attr('aria-label', 'Semantic distance map');
    const root = svg.append('g');
    const regionLayer = root.append('g').attr('class', 'semantic-cluster-regions').attr('pointer-events', 'none');
    const regionLabelLayer = root.append('g').attr('class', 'semantic-cluster-labels').attr('pointer-events', 'none');
    const labelLeaderLayer = root.append('g').attr('class', 'graph-label-leaders').attr('pointer-events', 'none');
    const nodeLayer = root.append('g');
    const labelLayer = root.append('g');
    const zoom = isStatic
      ? null
      : d3.zoom().scaleExtent([0.35, 3.5]).on('zoom', (event) => root.attr('transform', event.transform));
    if (zoom) {
      svg.call(zoom);
      svg.on('click', () => hideNodePopover(nodePopover));
    }

    function dimensions() {
      const rect = container.getBoundingClientRect();
      return {
        width: rect.width,
        height: rect.height,
      };
    }

    function draw() {
      const { width, height } = dimensions();
      svg.attr('viewBox', `0 0 ${width} ${height}`).attr('width', width).attr('height', height);
      if (width < 160 || height < 160) return;

      const nodes = baseNodes.map((node) => ({ ...node }));
      const compact = width < 640;
      seedSemanticNodePositions(nodes, width, height, compact, graphMeta);
      const nodeCollisionMetrics = separateOverlappingNodes(nodes, width, height);
      container.dataset.nodeCollisionLayout = 'anchored_minimum_separation_v1';
      container.dataset.nodeOverlapCount = String(nodeCollisionMetrics.overlapCount);
      container.dataset.nodeMaxDisplacement = nodeCollisionMetrics.maxDisplacement.toFixed(2);

      regionLayer.selectAll('*').remove();
      regionLabelLayer.selectAll('*').remove();
      labelLeaderLayer.selectAll('*').remove();
      nodeLayer.selectAll('*').remove();
      labelLayer.selectAll('*').remove();

      const labelObstacles = renderClusterRegions(
        regionLayer,
        regionLabelLayer,
        nodes,
        graphMeta,
        width,
        height,
        compact,
        !isStatic,
      );

      const nodeGroups = nodeLayer
        .selectAll('circle')
        .data(nodes)
        .join('circle')
        .attr('data-node-id', (node) => node.id)
        .attr('data-semantic-x', (node) => node.semanticX)
        .attr('data-semantic-y', (node) => node.semanticY)
        .attr('data-display-displacement', (node) => node.displayDisplacement)
        .attr('r', nodeRadius)
        .attr('fill', nodeColor)
        .attr('stroke', '#ffffff')
        .attr('stroke-width', 2)
        .attr('filter', 'drop-shadow(0 2px 4px rgba(0, 0, 0, .08))');

      if (isStatic) {
        nodeGroups
          .attr('aria-hidden', 'true')
          .attr('cursor', 'default');
      } else {
        nodeGroups
          .attr('role', 'button')
          .attr('aria-label', (node) => nodeAccessibleLabel(node, graphMeta, baseNodes.length))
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
      }

      if (!isStatic) {
        nodeGroups.append('title').text((node) => nodeTitle(node, graphMeta));
      }

      const labels = labelLayer
        .selectAll('text')
        .data(nodes)
        .join('text')
        .attr('class', 'graph-label')
        .attr('data-node-id', (node) => node.id)
        .attr('font-size', 12)
        .attr('font-weight', 650)
        .attr('text-anchor', 'middle')
        .attr('dominant-baseline', 'central')
        .attr('fill', '#1C1917')
        .attr('data-full-label', (node) => node.label)
        .text((node) => node.label);

      const maxLabelWidth = Math.max(
        72,
        Math.min(compact ? 160 : 260, width * (compact ? 0.42 : 0.30)),
      );
      labels.each(function (node) {
        truncateSvgLabel(this, node.label, maxLabelWidth);
      });

      nodeGroups
        .attr('cx', (node) => node.x)
        .attr('cy', (node) => node.y);

      const labelInputs = [];
      labels.each(function (node, index) {
        const bounds = this.getBBox();
        labelInputs.push({
          id: node.id,
          label: node.label,
          nodeX: node.x,
          nodeY: node.y,
          nodeRadius: nodeRadius(node),
          width: Math.ceil(bounds.width + 8),
          height: Math.max(17, Math.ceil(bounds.height + 5)),
          cluster: node.cluster,
          index,
        });
      });
      const labelLayout = window.NetworkGraphLabelLayout.layoutLabels({
        labels: labelInputs,
        width,
        height,
        obstacles: labelObstacles,
      });
      const placementById = new Map(
        labelLayout.placements.map((placement) => [placement.id, placement]),
      );
      labels
        .attr('x', (node) => placementById.get(node.id).centerX)
        .attr('y', (node) => placementById.get(node.id).centerY)
        .attr('display', (node) => (placementById.get(node.id).visible ? null : 'none'))
        .attr('data-label-visible', (node) => String(placementById.get(node.id).visible))
        .attr('data-label-displaced', (node) => String(placementById.get(node.id).displacement > 4));

      const leaderPlacements = labelLayout.placements.filter(
        (placement) => placement.visible && placement.displacement > 4,
      );
      labelLeaderLayer
        .selectAll('line')
        .data(leaderPlacements, (placement) => placement.id)
        .join('line')
        .attr('class', 'graph-label-leader')
        .attr('data-label-leader-for', (placement) => placement.id)
        .attr('x1', (placement) => placement.leader.x1)
        .attr('y1', (placement) => placement.leader.y1)
        .attr('x2', (placement) => placement.leader.x2)
        .attr('y2', (placement) => placement.leader.y2);

      const metrics = labelLayout.visibleMetrics;
      container.dataset.labelLayout = 'collision_aware_fixed_nodes_v1';
      container.dataset.visibleLabelCount = String(metrics.visibleCount);
      container.dataset.hiddenLabelCount = String(metrics.hiddenCount);
      container.dataset.labelPairOverlapCount = String(metrics.labelPairCount);
      container.dataset.labelForeignNodeCount = String(metrics.foreignNodeCount);
      container.dataset.labelObstacleCount = String(metrics.obstacleCount);
      svg.attr(
        'aria-label',
        `Semantic distance map. ${metrics.visibleCount} of ${nodes.length} labels shown without collisions.`,
      );
    }

    function showNodeDetail(node) {
      const nearestRows = nearestCrossSetRows(node);
      if (nodePopover) {
        const { width, height } = dimensions();
        const anchorRows = anchorDetailRows(node, graphMeta);
        const clusterRows = clusterDetailRows(node.cluster, graphMeta);
        nodePopover.innerHTML = `
          <p class="mb-1 text-[10px] font-bold uppercase tracking-[0.18em] text-moss">Node Detail</p>
          <div class="font-serif text-sm font-medium text-stone-900">${escapeHtml(node.label)}</div>
          ${node.description ? `<p class="mt-1 text-xs leading-5 text-stone-500">${escapeHtml(node.description)}</p>` : ''}
          <div class="mt-2 space-y-1 border-t border-stone-100 pt-2 text-[11px]">
            <div class="flex justify-between gap-4">
              <span class="text-stone-400">${node.set_label ? 'Set' : 'Region'}</span>
              <span class="text-right text-stone-700">${escapeHtml(node.set_label || clusterLabel(node.cluster, graphMeta))}</span>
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
          ${clusterRows.length ? `
            <div class="mt-2 space-y-2 border-t border-stone-100 pt-2 text-[11px]">
              ${clusterRows.map((row) => `
                <div>
                  <p class="font-medium text-stone-400">${escapeHtml(row.label)}</p>
                  <p class="mt-0.5 leading-4 text-stone-600">${escapeHtml(row.value)}</p>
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
        const popoverWidth = nodePopover.offsetWidth || 224;
        const popoverHeight = nodePopover.offsetHeight || 126;
        const left = Math.max(12, Math.min(width - popoverWidth - 12, node.x + 18));
        const top = Math.max(12, Math.min(height - popoverHeight - 12, node.y - 18));
        nodePopover.style.transform = `translate(${left}px, ${top}px)`;
        return;
      }
      if (!detailPanel) return;
      detailPanel.innerHTML = `
        <div class="font-semibold text-stone-900">${escapeHtml(node.label)}</div>
        <div class="mt-2 text-stone-500">${node.set_label ? `Set: ${escapeHtml(node.set_label)}` : `Region: ${escapeHtml(clusterLabel(node.cluster, graphMeta))}`}</div>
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
            similarity: Number(record.similarity),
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

    const clusterSwitchControl = document.querySelector(`[data-cluster-switch="${container.id}"]`);
    let selectedClusterCount = availableClusterCounts.includes(initialClusterCount)
      ? initialClusterCount
      : null;
    let clusterSwitchClickHandler = null;
    let clusterSwitchKeyHandler = null;
    if (clusterSwitchControl) {
      renderClusterSwitchControl(
        clusterSwitchControl,
        availableClusterCounts,
        selectedClusterCount,
      );
    }

    function selectClusterCount(clusterCount) {
      if (!availableClusterCounts.includes(clusterCount) || clusterCount === selectedClusterCount) {
        return false;
      }
      const resolved = resolveClusterVariant(sourceData, clusterCount);
      if (!resolved) return false;
      const resolvedNodes = resolved.nodes.map((node) => ({ ...node, id: String(node.id) }));
      const resolvedError = semanticGraphContractError(resolved, resolvedNodes);
      if (resolvedError) {
        renderGraphError(container, resolvedError);
        return false;
      }
      data = resolved;
      baseNodes = resolvedNodes;
      graphMeta = resolved.meta || {};
      selectedClusterCount = clusterCount;
      container.dataset.clusterCount = String(clusterCount);
      hideNodePopover(nodePopover);
      renderLegend(container, baseNodes, graphMeta, baseDistances);
      updateClusterSwitchSelection(clusterSwitchControl, clusterCount);
      draw();
      container.dispatchEvent(new CustomEvent('network-graph:cluster-change', {
        detail: {
          clusterCount,
          nodes: baseNodes.map((node) => ({ ...node })),
          meta: { ...graphMeta },
        },
      }));
      return true;
    }

    container.networkGraphSetClusterCount = selectClusterCount;
    if (clusterSwitchControl && availableClusterCounts.length > 1) {
      clusterSwitchClickHandler = (event) => {
        const button = event.target.closest('[data-cluster-count]');
        if (!button || !clusterSwitchControl.contains(button)) return;
        selectClusterCount(Number(button.dataset.clusterCount));
      };
      clusterSwitchKeyHandler = (event) => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
        const button = event.target.closest('[data-cluster-count]');
        if (!button) return;
        event.preventDefault();
        const currentIndex = availableClusterCounts.indexOf(Number(button.dataset.clusterCount));
        let nextIndex = currentIndex;
        if (event.key === 'Home') nextIndex = 0;
        if (event.key === 'End') nextIndex = availableClusterCounts.length - 1;
        if (event.key === 'ArrowLeft') nextIndex = Math.max(0, currentIndex - 1);
        if (event.key === 'ArrowRight') nextIndex = Math.min(availableClusterCounts.length - 1, currentIndex + 1);
        const nextCount = availableClusterCounts[nextIndex];
        selectClusterCount(nextCount);
        clusterSwitchControl.querySelector(`[data-cluster-count="${nextCount}"]`)?.focus();
      };
      clusterSwitchControl.addEventListener('click', clusterSwitchClickHandler);
      clusterSwitchControl.addEventListener('keydown', clusterSwitchKeyHandler);
    }

    try {
      draw();
    } catch (error) {
      renderGraphError(container, error instanceof Error ? error.message : String(error));
      return;
    }

    if (document.fonts?.ready) {
      document.fonts.ready.then(() => {
        if (!active || !container.isConnected || container.dataset.graphError) return;
        try {
          draw();
        } catch (error) {
          renderGraphError(container, error instanceof Error ? error.message : String(error));
        }
      });
    }

    const fitButton = document.querySelector(`[data-fit-graph="${container.id}"]`);
    let fitHandler = null;
    if (fitButton && zoom) {
      fitHandler = () => {
        svg.transition().duration(240).call(zoom.transform, d3.zoomIdentity);
      };
      fitButton.addEventListener('click', fitHandler);
    }

    const observer = new ResizeObserver(() => {
      try {
        draw();
      } catch (error) {
        observer.disconnect();
        renderGraphError(container, error instanceof Error ? error.message : String(error));
      }
    });
    observer.observe(container);
    container.networkGraphCleanup = () => {
      active = false;
      observer.disconnect();
      if (fitButton && fitHandler) fitButton.removeEventListener('click', fitHandler);
      if (clusterSwitchControl && clusterSwitchClickHandler) {
        clusterSwitchControl.removeEventListener('click', clusterSwitchClickHandler);
      }
      if (clusterSwitchControl && clusterSwitchKeyHandler) {
        clusterSwitchControl.removeEventListener('keydown', clusterSwitchKeyHandler);
      }
      delete container.networkGraphSetClusterCount;
    };
  }

  function clusterColor(cluster) {
    return palette[Math.abs(Number(cluster)) % palette.length];
  }

  function nodeColor(node) {
    if (hasAnchorOverlay(node)) return anchorOverlayColor(node.anchor_score);
    if (node.set_id) return safeColor(node.set_color);
    return clusterColor(node.cluster);
  }

  function clusterLabel(cluster, meta) {
    const clusterId = Number(cluster);
    const summary = clusterSummary(clusterId, meta);
    return summary.label;
  }

  function clusterSummary(cluster, meta) {
    const clusterId = Number(cluster);
    return clusterMetadata(meta).find((item) => item.id === clusterId);
  }

  function clusterMetadata(meta) {
    return meta.clusters
      .map((cluster) => {
        const id = Number(cluster?.id);
        return {
          ...cluster,
          id,
          label: String(cluster.label),
          size: Number(cluster.size),
        };
      });
  }

  function clusterDetailRows(cluster, meta) {
    const summary = clusterSummary(cluster, meta);
    const description = metadataText(summary?.description);
    const rationale = metadataText(summary?.rationale);
    const rows = [];
    if (description) rows.push({ label: 'Region description', value: description });
    if (rationale && rationale !== description) rows.push({ label: 'Why grouped', value: rationale });
    return rows;
  }

  function clusterRegionTitle(cluster, meta) {
    const label = clusterLabel(cluster, meta);
    const details = clusterDetailRows(cluster, meta);
    return [label, ...details.map((row) => `${row.label}: ${row.value}`)].join('\n');
  }

  function metadataText(value) {
    return typeof value === 'string' ? value.trim() : '';
  }

  function clusterReference(node, meta) {
    const clusterId = Number(node.cluster);
    const summary = clusterSummary(clusterId, meta);
    return {
      id: clusterId,
      label: summary.label,
      rationale: metadataText(summary.rationale || summary.description),
      color: clusterColor(clusterId),
    };
  }

  function safeColor(value) {
    const color = String(value || '');
    return /^#[0-9a-f]{6}$/i.test(color) ? color : '';
  }

  function formatSimilarity(value) {
    const similarity = Number(value);
    if (!Number.isFinite(similarity)) return '';
    return `${Math.round(Math.max(0, Math.min(1, similarity)) * 100)}%`;
  }

  function formatDistance(value) {
    const distance = Number(value);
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

  function nodeRadius() {
    return 9;
  }

  function hoverNodeRadius() {
    return 12;
  }

  function hasSemanticCoordinates(nodes) {
    if (nodes.length < 2) return false;
    if (!nodes.every((node) => hasFiniteCoordinate(node.x) && hasFiniteCoordinate(node.y))) return false;
    return new Set(nodes.map((node) => `${Number(node.x)},${Number(node.y)}`)).size > 1;
  }

  function hasFiniteCoordinate(value) {
    return hasFiniteNumber(value);
  }

  function hasFiniteNumber(value) {
    return typeof value === 'number' && Number.isFinite(value);
  }

  function groupedClusterNodes(nodes) {
    const groups = new Map();
    nodes.forEach((node) => {
      const clusterId = Number(node.cluster || 0);
      if (!groups.has(clusterId)) groups.set(clusterId, []);
      groups.get(clusterId).push(node);
    });
    return [...groups.entries()]
      .map(([id, members]) => ({ id, members }))
      .sort((left, right) => left.id - right.id);
  }

  function displayClusterLabel(value, maxLength = 38) {
    const label = String(value || '');
    if (label.length <= maxLength) return label;
    return `${label.slice(0, maxLength - 1).trimEnd()}…`;
  }

  function truncateSvgLabel(element, value, maxWidth) {
    const fullLabel = String(value || '');
    element.textContent = fullLabel;
    if (element.getComputedTextLength() <= maxWidth) return fullLabel;
    let lower = 1;
    let upper = fullLabel.length;
    let best = '…';
    while (lower <= upper) {
      const middle = Math.floor((lower + upper) / 2);
      const candidate = `${fullLabel.slice(0, middle).trimEnd()}…`;
      element.textContent = candidate;
      if (element.getComputedTextLength() <= maxWidth) {
        best = candidate;
        lower = middle + 1;
      } else {
        upper = middle - 1;
      }
    }
    element.textContent = best;
    return best;
  }

  function renderClusterRegions(regionLayer, labelLayer, nodes, meta, width, height, compact, interactive = true) {
    const regionPadding = compact ? 40 : 52;
    const regions = groupedClusterNodes(nodes).map((group) => {
      const expandedPoints = [];
      group.members.forEach((node) => {
        for (let index = 0; index < 12; index += 1) {
          const angle = (2 * Math.PI * index) / 12;
          expandedPoints.push([
            node.x + Math.cos(angle) * regionPadding,
            node.y + Math.sin(angle) * regionPadding,
          ]);
        }
      });
      const hull = d3.polygonHull(expandedPoints);
      if (!hull) {
        throw new Error(`Cluster ${group.id} hull could not be computed.`);
      }
      const path = d3.line().curve(d3.curveCatmullRomClosed.alpha(0.65))(hull);
      const averageX = group.members.reduce((sum, node) => sum + node.x, 0) / group.members.length;
      const bottom = Math.max(...group.members.map((node) => node.y)) + regionPadding;
      const fullLabel = clusterLabel(group.id, meta);
      const label = displayClusterLabel(fullLabel, compact ? 27 : 38);
      return {
        ...group,
        path,
        color: clusterColor(group.id),
        fullLabel,
        label,
        title: clusterRegionTitle(group.id, meta),
        labelX: Math.max(64, Math.min(width - 64, averageX)),
        labelY: Math.max(26, Math.min(height - 24, bottom - 14)),
        labelWidth: Math.max(76, Math.min(compact ? 190 : 250, label.length * 6.2 + 22)),
      };
    });

    regionLayer
      .selectAll('path')
      .data(regions, (region) => region.id)
      .join('path')
      .attr('data-cluster-region', (region) => region.id)
      .attr('d', (region) => region.path)
      .attr('fill', (region) => region.color)
      .attr('fill-opacity', 0.055)
      .attr('stroke', (region) => region.color)
      .attr('stroke-opacity', 0.2)
      .attr('stroke-width', 1.25)
      .attr('stroke-dasharray', '4 5');

    const labels = labelLayer
      .selectAll('g')
      .data(regions, (region) => region.id)
      .join('g')
      .attr('data-cluster-label', (region) => region.id)
      .attr('data-full-label', (region) => region.fullLabel)
      .attr('aria-label', (region) => region.title)
      .attr('pointer-events', interactive ? 'all' : 'none')
      .attr('transform', (region) => `translate(${region.labelX}, ${region.labelY})`);

    if (interactive) {
      labels
        .append('title')
        .text((region) => region.title);
    }

    labels
      .append('rect')
      .attr('x', (region) => -region.labelWidth / 2)
      .attr('y', -11)
      .attr('width', (region) => region.labelWidth)
      .attr('height', 22)
      .attr('rx', 11)
      .attr('fill', '#FFFFFF')
      .attr('fill-opacity', 0.9)
      .attr('stroke', (region) => region.color)
      .attr('stroke-opacity', 0.26);

    labels
      .append('text')
      .attr('text-anchor', 'middle')
      .attr('dominant-baseline', 'central')
      .attr('fill', '#57534E')
      .attr('font-size', 9.5)
      .attr('font-weight', 700)
      .attr('letter-spacing', '0.08em')
      .text((region) => region.label);

    return regions.map((region) => ({
      left: region.labelX - region.labelWidth / 2 - 4,
      top: region.labelY - 15,
      right: region.labelX + region.labelWidth / 2 + 4,
      bottom: region.labelY + 15,
    }));
  }

  function numericDistance(record) {
    const distance = Number(record.distance);
    return Math.max(0, Math.min(2, distance));
  }

  function seedSemanticNodePositions(nodes, width, height, compact, meta) {
    const coordinateRadius = Number(meta.coordinate_max_radius);
    const mobile = width < 440;
    const horizontalPadding = mobile ? 62 : (compact ? 72 : 92);
    const verticalPadding = mobile ? 66 : (compact ? 72 : 82);
    const availableWidth = width - horizontalPadding * 2;
    const availableHeight = height - verticalPadding * 2;
    if (availableWidth <= 0 || availableHeight <= 0) {
      throw new Error('Graph container is too small for semantic projection rendering.');
    }
    const scale = Math.min(availableWidth, availableHeight) / (coordinateRadius * 2);
    nodes.forEach((node) => {
      node.x = width / 2 + Number(node.x) * scale;
      node.y = height / 2 + Number(node.y) * scale;
    });
  }

  function separateOverlappingNodes(nodes, width, height, options = {}) {
    const gap = Number.isFinite(Number(options.gap)) ? Number(options.gap) : 3;
    const anchoredPasses = Number.isInteger(options.anchoredPasses) ? options.anchoredPasses : 28;
    const constraintPasses = Number.isInteger(options.constraintPasses) ? options.constraintPasses : 20;
    const boundaryGap = 2;

    nodes.forEach((node) => {
      node.semanticX = Number(node.x);
      node.semanticY = Number(node.y);
    });

    function projectPair(left, right) {
      let dx = right.x - left.x;
      let dy = right.y - left.y;
      let distance = Math.hypot(dx, dy);
      const minimumDistance = nodeRadius(left) + nodeRadius(right) + gap;
      if (distance >= minimumDistance - 0.01) return 0;
      if (distance <= 1e-9) {
        const direction = stablePairDirection(left.id, right.id);
        dx = direction.x;
        dy = direction.y;
        distance = 1;
      }
      const correction = (minimumDistance - distance) / 2;
      const unitX = dx / distance;
      const unitY = dy / distance;
      left.x -= unitX * correction;
      left.y -= unitY * correction;
      right.x += unitX * correction;
      right.y += unitY * correction;
      return minimumDistance - distance;
    }

    function clampNode(node) {
      const radius = nodeRadius(node) + boundaryGap;
      node.x = Math.max(radius, Math.min(width - radius, node.x));
      node.y = Math.max(radius, Math.min(height - radius, node.y));
    }

    for (let pass = 0; pass < anchoredPasses + constraintPasses; pass += 1) {
      let maximumCorrection = 0;
      for (let leftIndex = 0; leftIndex < nodes.length - 1; leftIndex += 1) {
        for (let rightIndex = leftIndex + 1; rightIndex < nodes.length; rightIndex += 1) {
          maximumCorrection = Math.max(
            maximumCorrection,
            projectPair(nodes[leftIndex], nodes[rightIndex]),
          );
        }
      }
      nodes.forEach((node) => {
        if (pass < anchoredPasses) {
          node.x = node.semanticX + (node.x - node.semanticX) * 0.94;
          node.y = node.semanticY + (node.y - node.semanticY) * 0.94;
        }
        clampNode(node);
      });
      if (pass >= anchoredPasses && maximumCorrection < 0.01) break;
    }

    let overlapCount = 0;
    for (let leftIndex = 0; leftIndex < nodes.length - 1; leftIndex += 1) {
      for (let rightIndex = leftIndex + 1; rightIndex < nodes.length; rightIndex += 1) {
        const left = nodes[leftIndex];
        const right = nodes[rightIndex];
        const minimumDistance = nodeRadius(left) + nodeRadius(right) + gap;
        if (Math.hypot(right.x - left.x, right.y - left.y) < minimumDistance - 0.25) {
          overlapCount += 1;
        }
      }
    }
    nodes.forEach((node) => {
      node.displayDisplacement = Math.hypot(
        node.x - node.semanticX,
        node.y - node.semanticY,
      );
    });
    return {
      overlapCount,
      maxDisplacement: Math.max(0, ...nodes.map((node) => node.displayDisplacement)),
    };
  }

  function stablePairDirection(leftId, rightId) {
    const leftKey = String(leftId);
    const rightKey = String(rightId);
    const ordered = [leftKey, rightKey].sort();
    const key = ordered.join('\u0000');
    let hash = 2166136261;
    for (let index = 0; index < key.length; index += 1) {
      hash ^= key.charCodeAt(index);
      hash = Math.imul(hash, 16777619);
    }
    const angle = ((hash >>> 0) / 4294967296) * Math.PI * 2;
    const direction = leftKey === ordered[0] ? 1 : -1;
    return { x: Math.cos(angle) * direction, y: Math.sin(angle) * direction };
  }

  function renderLegend(container, nodes, meta = {}, distances = []) {
    const legendId = container.dataset.graphLegend;
    if (!legendId) return;

    const legend = document.getElementById(legendId);
    if (!legend) return;

    const anchor = anchorMetadata(meta);
    if (anchor) {
      const rankedNodes = anchorRankedNodes(nodes);
      legend.dataset.legendMode = 'anchor';
      legend.innerHTML = `
        <div class="flex min-w-0 flex-col gap-2 xl:flex-row xl:items-center xl:gap-5" data-anchor-lens>
          <div class="flex shrink-0 flex-wrap items-center gap-2">
            <span class="rounded border border-coral/20 bg-coral/10 px-2 py-0.5 text-[10px] font-bold uppercase tracking-[0.16em] text-coral">Anchor lens:</span>
            <span class="font-semibold text-stone-900">${escapeHtml(anchor.label)}</span>
          </div>
          <div class="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-stone-500">
            <span class="inline-flex shrink-0 items-center gap-1.5" aria-label="Farther to closer color scale">
              <span>Farther</span>
              <span class="h-2 w-16 rounded-full" style="background:linear-gradient(90deg, ${anchorOverlayColor(0)}, ${anchorOverlayColor(1)})"></span>
              <span>Closer</span>
            </span>
            <span>Node color shows relative closeness within this map. All nodes are the same size.</span>
          </div>
          ${rankedNodes.length ? `
            <div class="flex min-w-0 flex-wrap items-center gap-1.5 xl:border-l xl:border-stone-200 xl:pl-5">
              <span class="mr-0.5 text-[10px] font-bold uppercase tracking-[0.14em] text-stone-400">Closest</span>
              <ol class="flex min-w-0 flex-wrap gap-1.5">
                ${rankedNodes.map((node) => `
                  <li class="inline-flex max-w-[13rem] items-center gap-1 rounded-full border border-stone-200 bg-paper px-2 py-0.5 text-[11px] font-medium text-stone-700" title="${escapeHtml(node.label)} — anchor rank #${anchorRank(node)}, cosine similarity ${formatSimilarityValue(node.anchor_similarity)}">
                    <span class="shrink-0 text-stone-400">#${anchorRank(node)}</span>
                    <span class="truncate">${escapeHtml(node.label)}</span>
                    <span class="ml-1 shrink-0 text-[10px] font-normal text-stone-400">${formatSimilarityValue(node.anchor_similarity)}</span>
                  </li>
                `).join('')}
              </ol>
            </div>
          ` : ''}
        </div>
      `;
      return;
    }

    legend.dataset.legendMode = 'clusters';

    const conceptSets = setLegendItems(meta);
    const clusters = groupedClusterNodes(nodes).map((group) => ({
      id: group.id,
      label: clusterLabel(group.id, meta),
    }));
    const closestPairs = closestPairRows(nodes, distances);
    const categoryItems = conceptSets.length
      ? conceptSets.map((conceptSet) => `
            <div class="flex items-center gap-2">
              <span class="h-2 w-2 rounded-full" style="background:${safeColor(conceptSet.color)}"></span>
              <span>${escapeHtml(conceptSet.label)}</span>
            </div>
          `).join('')
      : clusters.map((cluster) => `
            <div class="flex items-center gap-2">
              <span class="h-2 w-2 rounded-full" style="background:${clusterColor(cluster.id)}"></span>
              <span>${escapeHtml(cluster.label)}</span>
            </div>
          `).join('');

    legend.innerHTML = `
      <div class="flex min-w-0 flex-col gap-2">
        <div class="flex flex-wrap gap-x-4 gap-y-1.5">
          ${categoryItems}
        </div>
        ${closestPairs.length ? `
          <div class="flex min-w-0 flex-wrap items-center gap-1.5 border-t border-stone-200/70 pt-2">
            <span class="mr-0.5 text-[10px] font-bold uppercase tracking-[0.14em] text-stone-400">Closest pairs</span>
            <ol class="flex min-w-0 flex-wrap gap-1.5">
              ${closestPairs.map((pair) => `
                <li class="inline-flex max-w-[16rem] items-center gap-1.5 rounded-full border border-stone-200 bg-paper px-2 py-0.5 text-[11px] font-medium text-stone-700" title="${escapeHtml(pair.sourceLabel)} ↔ ${escapeHtml(pair.targetLabel)} — cosine similarity ${formatSimilarityValue(pair.similarity)}">
                  <span class="truncate">${escapeHtml(pair.sourceLabel)} ↔ ${escapeHtml(pair.targetLabel)}</span>
                  <span class="shrink-0 text-[10px] font-normal text-stone-400">${formatSimilarityValue(pair.similarity)}</span>
                </li>
              `).join('')}
            </ol>
          </div>
        ` : ''}
      </div>
    `;
  }

  function closestPairRows(nodes, distances, limit = 6) {
    const nodesById = new Map(nodes.map((node) => [String(node.id), node]));
    return distances
      .map((record) => {
        const sourceId = String(record.sourceId ?? record.source ?? '');
        const targetId = String(record.targetId ?? record.target ?? '');
        const source = nodesById.get(sourceId);
        const target = nodesById.get(targetId);
        const similarity = Number(record.similarity);
        if (!source || !target || sourceId === targetId || !Number.isFinite(similarity)) return null;
        const labels = [String(source.label || ''), String(target.label || '')].sort((left, right) => (
          left.localeCompare(right)
        ));
        return {
          sourceLabel: labels[0],
          targetLabel: labels[1],
          similarity,
        };
      })
      .filter(Boolean)
      .sort((left, right) => (
        right.similarity - left.similarity
        || left.sourceLabel.localeCompare(right.sourceLabel)
        || left.targetLabel.localeCompare(right.targetLabel)
      ))
      .slice(0, limit);
  }

  function setLegendItems(meta) {
    const fromMeta = Array.isArray(meta.sets) ? meta.sets : [];
    return fromMeta.map((conceptSet) => ({
      id: String(conceptSet.id),
      label: conceptSet.label,
      color: conceptSet.color,
    }));
  }

  function hasAnchorOverlay(node) {
    return node && Number.isFinite(Number(node.anchor_score));
  }

  function anchorMetadata(meta) {
    const anchor = meta?.anchor && typeof meta.anchor === 'object' ? meta.anchor : null;
    return anchor && String(anchor.label || '').trim() ? anchor : null;
  }

  function anchorRank(node) {
    const rank = Number(node?.anchor_rank);
    return Number.isInteger(rank) && rank > 0 ? rank : null;
  }

  function anchorRankedNodes(nodes) {
    return nodes
      .filter((node) => anchorRank(node) !== null)
      .slice()
      .sort((left, right) => (
        anchorRank(left) - anchorRank(right)
        || String(left.label || '').localeCompare(String(right.label || ''))
      ))
      .slice(0, 6);
  }

  function formatSimilarityValue(value) {
    const similarity = Number(value);
    if (!Number.isFinite(similarity)) return '';
    return similarity.toFixed(2);
  }

  function nodeTitle(node, meta) {
    const anchor = anchorMetadata(meta);
    const rank = anchorRank(node);
    if (!anchor || rank === null) return String(node.label || '');
    return `${node.label} — anchor rank #${rank} for closeness to ${anchor.label}`;
  }

  function nodeAccessibleLabel(node, meta, nodeCount) {
    const anchor = anchorMetadata(meta);
    const rank = anchorRank(node);
    if (!anchor || rank === null) return String(node.label || '');
    return `${node.label}. Anchor lens rank ${rank} of ${nodeCount} for relative closeness to ${anchor.label}.`;
  }

  function anchorOverlayColor(value) {
    const score = Math.max(0, Math.min(1, Number(value)));
    return window.d3.interpolateRgb('#A8A29E', '#FB7185')(score);
  }

  function anchorDetailRows(node, meta) {
    if (!hasAnchorOverlay(node)) return [];
    const anchor = anchorMetadata(meta) || {};
    const rows = [];
    if (anchor.label) {
      rows.push({ label: 'Anchor', value: anchor.label });
    }
    if (Number.isFinite(Number(node.anchor_similarity))) {
      rows.push({ label: 'Anchor closeness', value: formatSimilarity(node.anchor_similarity) });
    }
    if (anchorRank(node) !== null) {
      rows.push({ label: 'Anchor rank', value: `#${anchorRank(node)}` });
    }
    return rows;
  }

  window.NetworkGraph = {
    render: renderGraph,
    renderLegend,
    clusterReference,
    clusterVariantContractError,
    clusterVariantCounts,
    closestPairRows,
    separateOverlappingNodes,
    formatSimilarityValue,
    resolveClusterVariant,
    renderAll() {
      document.querySelectorAll('[data-network-graph]').forEach(renderGraph);
    },
    renderById(id) {
      const container = document.getElementById(id);
      if (container) renderGraph(container);
    },
    setClusterCount(id, clusterCount) {
      const container = document.getElementById(id);
      return Boolean(container?.networkGraphSetClusterCount?.(Number(clusterCount)));
    },
  };

  window.addEventListener('DOMContentLoaded', () => {
    window.NetworkGraph.renderAll();
  });
})();
