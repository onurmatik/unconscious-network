(function () {
  const ANCHOR_KEYS = ['anchor_similarity', 'anchor_score', 'anchor_rank'];

  function clone(value) {
    return JSON.parse(JSON.stringify(value));
  }

  function stripAnchor(graph) {
    const payload = clone(graph || {});
    payload.meta = { ...(payload.meta || {}) };
    delete payload.meta.anchor;
    payload.nodes = (payload.nodes || []).map((node) => {
      const clean = { ...node };
      ANCHOR_KEYS.forEach((key) => delete clean[key]);
      return clean;
    });
    return payload;
  }

  function applyOverlay(graph, overlay) {
    const payload = stripAnchor(graph);
    const valuesById = new Map((overlay?.nodes || []).map((node) => [String(node.id), node]));
    payload.nodes = payload.nodes.map((node) => {
      const values = valuesById.get(String(node.id));
      if (!values || ANCHOR_KEYS.some((key) => values[key] === undefined)) {
        throw new Error('The anchor lens does not match this map version.');
      }
      return {
        ...node,
        ...Object.fromEntries(ANCHOR_KEYS.map((key) => [key, values[key]])),
      };
    });
    payload.meta.anchor = { ...(overlay?.meta || {}) };
    return payload;
  }

  function parseJsonScript(id, fallback) {
    const source = document.getElementById(id);
    if (!source) return fallback;
    try {
      return JSON.parse(source.textContent);
    } catch (_error) {
      return fallback;
    }
  }

  function initAnchorManager(manager) {
    const publicId = manager.dataset.publicId;
    const target = manager.dataset.target || 'version';
    const version = manager.dataset.version || '';
    const select = manager.querySelector('[data-anchor-select]');
    const status = manager.querySelector('[data-anchor-status]');
    const defaultButton = manager.querySelector('[data-set-default-anchor]');
    const deleteButton = manager.querySelector('[data-delete-anchor]');
    const graphData = document.getElementById('detail-graph-data');
    const graphContainer = document.getElementById('detail-graph');
    const modal = document.querySelector('[data-anchor-modal]');
    const form = modal?.querySelector('[data-anchor-form]');
    const input = modal?.querySelector('[data-anchor-input]');
    const formStatus = modal?.querySelector('[data-anchor-form-status]');
    const openButtons = document.querySelectorAll('[data-open-anchor-modal]');
    const closeButtons = modal?.querySelectorAll('[data-close-anchor-modal]') || [];
    let anchors = parseJsonScript('detail-anchor-data', []);
    let activeId = manager.dataset.activeAnchorId || '';
    let baseGraph = stripAnchor(parseJsonScript('detail-graph-data', {}));
    let lastFocusedElement = null;

    function setStatus(message) {
      if (status) status.textContent = message || '';
    }

    function setFormStatus(message, type = 'error') {
      if (!formStatus) return;
      formStatus.textContent = message || '';
      formStatus.classList.toggle('hidden', !message);
      formStatus.classList.remove(
        'border-rose-200', 'bg-rose-50', 'text-rose-900',
        'border-teal-200', 'bg-teal-50', 'text-teal-900',
      );
      formStatus.classList.add(
        ...(type === 'success'
          ? ['border-teal-200', 'bg-teal-50', 'text-teal-900']
          : ['border-rose-200', 'bg-rose-50', 'text-rose-900']),
      );
    }

    function selectedAnchor() {
      return anchors.find((anchor) => anchor.id === activeId) || null;
    }

    function option(value, label, selected) {
      const item = document.createElement('option');
      item.value = value;
      item.textContent = label;
      item.selected = selected;
      return item;
    }

    function optionGroup(label, items, selectedId) {
      if (!items.length) return null;
      const group = document.createElement('optgroup');
      group.label = label;
      items.forEach((anchor) => {
        group.append(option(
          anchor.id,
          `${anchor.label}${anchor.is_default ? ' — default' : ''}`,
          anchor.id === selectedId,
        ));
      });
      return group;
    }

    function renderSelect(selectedId = activeId) {
      if (!select) return;
      const none = option('', 'No anchor', !selectedId);
      select.replaceChildren(none);
      const mapGroup = optionGroup('Map anchors', anchors.filter((anchor) => anchor.scope === 'map'), selectedId);
      const myGroup = optionGroup('My anchors', anchors.filter((anchor) => anchor.scope === 'mine'), selectedId);
      if (mapGroup) select.append(mapGroup);
      if (myGroup) select.append(myGroup);
      select.value = selectedId || '';
    }

    function showAction(button, visible) {
      if (!button) return;
      button.classList.toggle('hidden', !visible);
      button.classList.toggle('inline-flex', visible);
    }

    function updateActions() {
      const anchor = selectedAnchor();
      showAction(deleteButton, Boolean(anchor?.can_delete));
      showAction(defaultButton, Boolean(anchor?.can_set_default));
      if (defaultButton && anchor) {
        defaultButton.querySelector('span').textContent = anchor.is_default ? 'Clear default' : 'Set default';
        defaultButton.setAttribute('aria-pressed', String(Boolean(anchor.is_default)));
      }
    }

    function renderGraph(graph) {
      if (!graphData) return;
      graphData.textContent = JSON.stringify(graph);
      if (graphContainer) delete graphContainer.dataset.graphError;
      window.NetworkGraph?.renderById('detail-graph');
    }

    function overlayUrl(anchorId) {
      const parameters = new URLSearchParams({ target });
      if (version) parameters.set('version', version);
      return `/api/maps/${publicId}/anchors/${anchorId}/overlay/?${parameters.toString()}`;
    }

    async function selectAnchor(anchorId) {
      if (!anchorId) {
        activeId = '';
        renderGraph(baseGraph);
        renderSelect('');
        updateActions();
        setStatus('Anchor lens off.');
        return;
      }
      if (select) select.disabled = true;
      setStatus('Applying anchor lens...');
      try {
        const overlay = await window.MapGeneration.requestJson(overlayUrl(anchorId));
        renderGraph(applyOverlay(baseGraph, overlay));
        activeId = anchorId;
        renderSelect(activeId);
        updateActions();
        setStatus(`${overlay.anchor.label} applied.`);
      } catch (error) {
        renderSelect(activeId);
        setStatus(error.message);
      } finally {
        if (select) select.disabled = false;
      }
    }

    function openModal() {
      if (!modal) return;
      lastFocusedElement = document.activeElement;
      setFormStatus('');
      if (input) input.value = '';
      modal.classList.remove('hidden');
      modal.setAttribute('aria-hidden', 'false');
      document.body.classList.add('overflow-hidden');
      window.requestAnimationFrame(() => input?.focus());
    }

    function closeModal() {
      if (!modal || modal.classList.contains('hidden')) return;
      modal.classList.add('hidden');
      modal.setAttribute('aria-hidden', 'true');
      document.body.classList.remove('overflow-hidden');
      lastFocusedElement?.focus?.();
    }

    function setFormBusy(busy) {
      form?.querySelectorAll('button, input').forEach((element) => {
        element.disabled = busy;
      });
      closeButtons.forEach((button) => {
        button.disabled = busy;
      });
    }

    select?.addEventListener('change', () => selectAnchor(select.value));

    openButtons.forEach((button) => button.addEventListener('click', openModal));
    closeButtons.forEach((button) => button.addEventListener('click', closeModal));

    modal?.addEventListener('click', (event) => {
      const suggestion = event.target.closest('[data-anchor-suggestion]');
      if (!suggestion || !input) return;
      input.value = suggestion.dataset.anchorSuggestion || '';
      input.focus();
    });

    form?.addEventListener('submit', async (event) => {
      event.preventDefault();
      const label = input?.value.trim() || '';
      if (!label) {
        setFormStatus('Enter an anchor concept.');
        input?.focus();
        return;
      }
      setFormBusy(true);
      setFormStatus('Creating anchor lens...', 'success');
      try {
        const body = { label, target };
        if (version) body.version = Number(version);
        const payload = await window.MapGeneration.requestJson(`/api/maps/${publicId}/anchors/`, {
          method: 'POST',
          body: JSON.stringify(body),
        });
        anchors = payload.anchors || [];
        activeId = payload.anchor.id;
        renderSelect(activeId);
        renderGraph(applyOverlay(baseGraph, payload.overlay));
        updateActions();
        setStatus(`${payload.anchor.label} added.`);
        closeModal();
      } catch (error) {
        setFormStatus(error.message);
      } finally {
        setFormBusy(false);
      }
    });

    defaultButton?.addEventListener('click', async () => {
      const anchor = selectedAnchor();
      if (!anchor?.can_set_default) return;
      defaultButton.disabled = true;
      setStatus(anchor.is_default ? 'Clearing default anchor...' : 'Setting default anchor...');
      try {
        const payload = await window.MapGeneration.requestJson(`/api/maps/${publicId}/anchors/${anchor.id}/`, {
          method: 'PATCH',
          body: JSON.stringify({ is_default: !anchor.is_default }),
        });
        anchors = payload.anchors || [];
        renderSelect(activeId);
        updateActions();
        setStatus(anchor.is_default ? 'Default anchor cleared.' : 'Default anchor updated.');
      } catch (error) {
        setStatus(error.message);
      } finally {
        defaultButton.disabled = false;
      }
    });

    deleteButton?.addEventListener('click', async () => {
      const anchor = selectedAnchor();
      if (!anchor?.can_delete) return;
      if (!window.confirm(`Delete the anchor “${anchor.label}”?`)) return;
      deleteButton.disabled = true;
      setStatus('Deleting anchor...');
      try {
        const payload = await window.MapGeneration.requestJson(`/api/maps/${publicId}/anchors/${anchor.id}/`, {
          method: 'DELETE',
          body: '{}',
        });
        anchors = payload.anchors || [];
        activeId = '';
        renderGraph(baseGraph);
        renderSelect('');
        updateActions();
        setStatus('Anchor deleted.');
      } catch (error) {
        setStatus(error.message);
      } finally {
        deleteButton.disabled = false;
      }
    });

    document.addEventListener('keydown', (event) => {
      if (!modal || modal.classList.contains('hidden')) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        closeModal();
        return;
      }
      if (event.key !== 'Tab') return;
      const panel = modal.querySelector('[role="dialog"]');
      const focusable = Array.from(panel?.querySelectorAll('button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])') || []);
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    });

    document.addEventListener('anchor:graph-updated', (event) => {
      const payload = event.detail || {};
      if (!payload.graph) return;
      baseGraph = stripAnchor(payload.graph);
      if (Array.isArray(payload.anchors)) anchors = payload.anchors;
      activeId = payload.active_anchor_id || '';
      renderSelect(activeId);
      updateActions();
    });

    renderSelect(activeId);
    updateActions();
  }

  window.AnchorLenses = { applyOverlay, initAnchorManager, stripAnchor };

  window.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-anchor-manager]').forEach(initAnchorManager);
  });
})();
