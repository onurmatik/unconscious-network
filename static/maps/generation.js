(function () {
  const POLL_INTERVAL_MS = 700;

  function getCookie(name) {
    return document.cookie
      .split(';')
      .map((cookie) => cookie.trim())
      .find((cookie) => cookie.startsWith(`${name}=`))
      ?.split('=')
      .slice(1)
      .join('=') || '';
  }

  function errorMessage(payload, fallback = 'The map could not be generated.') {
    if (typeof payload?.detail === 'string') return payload.detail;
    if (Array.isArray(payload?.detail)) {
      return payload.detail.map((item) => item.msg || item.message || String(item)).join(', ');
    }
    if (typeof payload?.error === 'string' && payload.error) return payload.error;
    return fallback;
  }

  class RequestError extends Error {
    constructor(message, response, payload) {
      super(message);
      this.name = 'RequestError';
      this.status = response.status;
      this.code = payload?.code || '';
      this.upgradeUrl = payload?.upgrade_url || '';
    }
  }

  async function requestJson(url, options = {}) {
    const response = await fetch(url, {
      credentials: 'same-origin',
      headers: {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'X-CSRFToken': getCookie('csrftoken'),
        ...(options.headers || {}),
      },
      ...options,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new RequestError(errorMessage(payload), response, payload);
    return payload;
  }

  function delay(milliseconds) {
    return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  }

  async function waitForJob(initialJob, onUpdate) {
    let job = initialJob;
    onUpdate?.(job);
    while (job.status === 'queued' || job.status === 'running') {
      await delay(POLL_INTERVAL_MS);
      job = await requestJson(job.status_url);
      onUpdate?.(job);
    }
    if (job.status === 'failed') {
      throw new Error(job.error || 'The map could not be generated.');
    }
    return job;
  }

  function updateProgress(container, state) {
    if (!container) return;
    const progress = Math.max(0, Math.min(Number(state.progress) || 0, 100));
    const message = state.message || 'Generating map...';
    container.classList.remove('hidden', 'border-rose-200', 'bg-rose-50');
    container.classList.add('border-ink/10', 'bg-white');
    container.querySelector('[data-generation-message]')?.replaceChildren(message);
    container.querySelector('[data-generation-percent]')?.replaceChildren(`${progress}%`);
    const bar = container.querySelector('[data-generation-bar]');
    if (bar) bar.style.width = `${progress}%`;
    const track = container.querySelector('[data-generation-track]');
    if (track) track.setAttribute('aria-valuenow', String(progress));
    const icon = container.querySelector('[data-generation-icon]');
    if (icon) {
      icon.classList.add('animate-spin', 'text-moss');
      icon.classList.remove('text-coral');
    }
    const detail = container.querySelector('[data-generation-detail]');
    if (detail) {
      detail.textContent = progress < 100
        ? (container.dataset.generationRunningDetail || 'You can keep this page open while the AI and geometry steps run.')
        : (container.dataset.generationCompleteDetail || 'Opening your generated draft...');
    }
  }

  function showProgressError(container, message) {
    if (!container) return;
    container.classList.remove('hidden', 'border-ink/10', 'bg-white');
    container.classList.add('border-rose-200', 'bg-rose-50');
    container.querySelector('[data-generation-message]')?.replaceChildren(message);
    container.querySelector('[data-generation-percent]')?.replaceChildren('');
    const bar = container.querySelector('[data-generation-bar]');
    if (bar) bar.style.width = '0%';
    const track = container.querySelector('[data-generation-track]');
    if (track) track.setAttribute('aria-valuenow', '0');
    const icon = container.querySelector('[data-generation-icon]');
    if (icon) {
      icon.classList.remove('animate-spin', 'text-moss');
      icon.classList.add('text-coral');
    }
    const detail = container.querySelector('[data-generation-detail]');
    if (detail) detail.textContent = 'Your input is preserved. Review it and try again.';
  }

  function setFormBusy(form, busy) {
    form.querySelectorAll('button, textarea, input').forEach((element) => {
      element.disabled = busy;
    });
    const cancel = form.querySelector('[data-generation-cancel]');
    if (cancel) {
      cancel.classList.toggle('pointer-events-none', busy);
      cancel.classList.toggle('opacity-50', busy);
      cancel.setAttribute('aria-disabled', busy ? 'true' : 'false');
    }
    const label = form.querySelector('[data-generation-submit-label]');
    if (label) label.textContent = busy ? 'Generating...' : label.dataset.defaultLabel;
  }

  function formPayload(form) {
    const formData = new FormData(form);
    return {
      seed: String(formData.get('seed') || ''),
      anchor: String(formData.get('anchor') || ''),
    };
  }

  function enhanceCreateForm(form) {
    const progress = form.querySelector('[data-generation-progress]');
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const payload = formPayload(form);
      setFormBusy(form, true);
      updateProgress(progress, { progress: 0, message: 'Sending generation request...' });
      try {
        const job = await requestJson(form.dataset.generationUrl, {
          method: 'POST',
          body: JSON.stringify(payload),
        });
        const completed = await waitForJob(job, (state) => updateProgress(progress, state));
        window.location.assign(completed.redirect_url);
      } catch (error) {
        if (error.code === 'pro_required' && error.upgradeUrl) {
          window.location.assign(error.upgradeUrl);
          return;
        }
        showProgressError(progress, error.message);
        setFormBusy(form, false);
      }
    });
  }

  window.MapGeneration = {
    errorMessage,
    requestJson,
    showProgressError,
    updateProgress,
    waitForJob,
  };

  window.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-map-generation-form]').forEach(enhanceCreateForm);
  });
})();
