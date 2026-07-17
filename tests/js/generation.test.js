const test = require('node:test');
const assert = require('node:assert/strict');


test('generation form captures values before disabling its controls', async (t) => {
  const originalGlobals = {
    document: global.document,
    fetch: global.fetch,
    FormData: global.FormData,
    window: global.window,
  };
  const modulePath = require.resolve('../../static/maps/generation.js');
  t.after(() => {
    delete require.cache[modulePath];
    Object.entries(originalGlobals).forEach(([name, value]) => {
      if (value === undefined) delete global[name];
      else global[name] = value;
    });
  });

  const formListeners = {};
  const windowListeners = {};
  const controls = [
    { name: 'seed', value: 'music genres', disabled: false },
    { name: 'anchor', value: 'freedom', disabled: false },
    { name: '', value: '', disabled: false },
  ];
  const submitLabel = {
    dataset: { defaultLabel: 'Generate Draft' },
    textContent: 'Generate Draft',
  };
  const form = {
    controls,
    dataset: { generationUrl: '/api/map-generation-jobs/' },
    addEventListener(type, listener) {
      formListeners[type] = listener;
    },
    querySelector(selector) {
      if (selector === '[data-generation-submit-label]') return submitLabel;
      return null;
    },
    querySelectorAll() {
      return controls;
    },
  };

  let request;
  let redirectUrl;
  global.document = {
    cookie: '',
    querySelectorAll(selector) {
      return selector === '[data-map-generation-form]' ? [form] : [];
    },
  };
  global.FormData = class {
    constructor(sourceForm) {
      this.values = new Map(
        sourceForm.controls
          .filter((control) => control.name && !control.disabled)
          .map((control) => [control.name, control.value]),
      );
    }

    get(name) {
      return this.values.get(name) ?? null;
    }
  };
  global.fetch = async (url, options) => {
    request = { url, options };
    return {
      ok: true,
      json: async () => ({ status: 'succeeded', redirect_url: '/maps/generated/' }),
    };
  };
  global.window = {
    addEventListener(type, listener) {
      windowListeners[type] = listener;
    },
    location: {
      assign(url) {
        redirectUrl = url;
      },
    },
    setTimeout,
  };

  require(modulePath);
  windowListeners.DOMContentLoaded();
  await formListeners.submit({ preventDefault() {} });

  assert.equal(request.url, '/api/map-generation-jobs/');
  assert.deepEqual(JSON.parse(request.options.body), {
    seed: 'music genres',
    anchor: 'freedom',
  });
  assert.equal(redirectUrl, '/maps/generated/');
});


test('generation form redirects pro-required responses to the upgrade page', async (t) => {
  const originalGlobals = {
    document: global.document,
    fetch: global.fetch,
    FormData: global.FormData,
    window: global.window,
  };
  const modulePath = require.resolve('../../static/maps/generation.js');
  t.after(() => {
    delete require.cache[modulePath];
    Object.entries(originalGlobals).forEach(([name, value]) => {
      if (value === undefined) delete global[name];
      else global[name] = value;
    });
  });

  const formListeners = {};
  const windowListeners = {};
  const controls = [{ name: 'seed', value: 'another map', disabled: false }];
  const form = {
    controls,
    dataset: { generationUrl: '/api/map-generation-jobs/' },
    addEventListener(type, listener) {
      formListeners[type] = listener;
    },
    querySelector() {
      return null;
    },
    querySelectorAll() {
      return controls;
    },
  };
  let redirectUrl;
  global.document = {
    cookie: '',
    querySelectorAll(selector) {
      return selector === '[data-map-generation-form]' ? [form] : [];
    },
  };
  global.FormData = class {
    constructor(sourceForm) {
      this.values = new Map(sourceForm.controls.map((control) => [control.name, control.value]));
    }
    get(name) {
      return this.values.get(name) ?? null;
    }
  };
  global.fetch = async () => ({
    ok: false,
    status: 402,
    json: async () => ({
      code: 'pro_required',
      detail: 'Upgrade to Pro.',
      upgrade_url: '/pro/',
    }),
  });
  global.window = {
    addEventListener(type, listener) {
      windowListeners[type] = listener;
    },
    location: {
      assign(url) {
        redirectUrl = url;
      },
    },
    setTimeout,
  };

  require(modulePath);
  windowListeners.DOMContentLoaded();
  await formListeners.submit({ preventDefault() {} });

  assert.equal(redirectUrl, '/pro/');
});
