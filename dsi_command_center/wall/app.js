/* DSI Geospatial Risk Command -- scene engine.
 *
 * Loads data/wall.json once and renders it. No computation, no network after
 * the initial load, and no spinner anywhere: by the time this file runs, all
 * the slow work has already happened in the Python build.
 *
 * Two modes share one scene list:
 *   wall      -- unattended, auto-advances, no cursor, no chrome
 *   briefing  -- presenter-driven, timer paused, keyboard and clicks live
 */
(function () {
  'use strict';

  var ADVANCE_MS = 45000;
  var CURSOR_IDLE_MS = 3000;
  var BURN_IN_MS = 15 * 60 * 1000;
  var BURN_IN_STEPS = [0, 1, 0, -1];

  var state = {
    data: null,
    sceneIndex: 0,
    variantIndex: 0,
    mode: 'wall',
    paused: false,
    timer: null,
    cursorTimer: null,
    burnInIndex: 0
  };

  function $(id) { return document.getElementById(id); }

  function modeFromUrl() {
    var match = /[?&]mode=(wall|briefing)/.exec(window.location.search);
    return match ? match[1] : 'wall';
  }

  function hoursSince(isoString) {
    var then = Date.parse(isoString);
    if (isNaN(then)) { return Infinity; }
    return (Date.now() - then) / 3600000;
  }

  function formatBuiltAt(isoString) {
    var parsed = new Date(isoString);
    if (isNaN(parsed.getTime())) { return isoString; }
    return parsed.toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  }

  function renderHeader() {
    var scene = activeSceneSet()[state.sceneIndex];
    $('scene-title').textContent = scene.title;
    $('scene-subtitle').textContent = scene.subtitle;
    $('built-at').textContent = 'Built ' + formatBuiltAt(state.data.built_at) +
      ' - registry ' + state.data.registry_hash;

    var stale = hoursSince(state.data.built_at) > state.data.stale_after_hours;
    $('stale-chip').hidden = !stale;

    var scenarioChip = $('scenario-chip');
    var scenarioName = activeScenarioName();
    scenarioChip.textContent = scenarioName ? 'SCENARIO: ' + scenarioName : '';
    scenarioChip.hidden = !scenarioName;

    $('mode-chip').textContent = state.mode === 'wall' ? 'OPS WALL' : 'BRIEFING';
    $('disclaimer').textContent = state.data.disclaimer;
  }

  function renderTicker() {
    var scene = activeSceneSet()[state.sceneIndex];
    var ticker = $('ticker');
    var alerts = scene.alerts || [];

    if (!alerts.length) {
      ticker.hidden = true;
      ticker.textContent = '';
      return;
    }
    ticker.hidden = false;
    ticker.textContent = alerts.join('     |     ');
  }

  function renderFilmstrip() {
    var strip = $('filmstrip');
    strip.textContent = '';

    activeSceneSet().forEach(function (scene, index) {
      var button = document.createElement('button');
      button.className = 'filmstrip__item' +
        (index === state.sceneIndex ? ' filmstrip__item--active' : '');
      button.type = 'button';
      button.textContent = scene.title;
      button.addEventListener('click', function () { goTo(index); });

      if (index === state.sceneIndex && state.mode === 'wall' && !state.paused) {
        var progress = document.createElement('span');
        progress.className = 'filmstrip__progress';
        progress.style.animationDuration = ADVANCE_MS + 'ms';
        button.appendChild(progress);
      }
      strip.appendChild(button);
    });
  }

  function renderScene() {
    var scene = activeSceneSet()[state.sceneIndex];
    var body = $('scene-body');
    var renderers = window.wallRenderers || {};
    // Renderers read data.headline for the overview total band, which differs
    // per scenario, so hand them the active variant's headline.
    var data = Object.assign({}, state.data, { headline: activeHeadline() });

    body.classList.remove('scene-body--entering');
    body.textContent = '';

    // The scene body renderer is isolated from the rest of the chrome: it is
    // the piece most likely to fail (missing renderer script, a scenario's
    // data shape the renderer does not expect, and so on), and none of
    // renderHeader/renderTicker/renderFilmstrip depend on its output. A
    // throw here should cost the scene body, not the header, ticker, and
    // filmstrip that a presenter or wall viewer relies on to stay oriented.
    try {
      var rendered = scene.id === 'overview' ? renderers.overview(scene, data)
        : scene.id === 'uc2_landuse_change' ? renderers.landUseChange(scene, data)
        : renderers.useCase(scene, data);
      body.appendChild(rendered);

      // Force a reflow so the entry transition replays on every scene change.
      void body.offsetWidth;
      body.classList.add('scene-body--entering');
    } catch (renderError) {
      window.console.error('wall scene body render failed:', renderError);
    }

    renderHeader();
    renderTicker();
    renderFilmstrip();
  }

  function clampIndex(index, count) {
    return ((index % count) + count) % count;
  }

  function goTo(index) {
    var count = activeSceneSet().length;
    state.sceneIndex = count ? clampIndex(index, count) : 0;
    renderScene();
    restartTimer();
  }

  function next() { goTo(state.sceneIndex + 1); }

  function restartTimer() {
    if (state.timer) { window.clearTimeout(state.timer); state.timer = null; }
    if (state.mode === 'wall' && !state.paused) {
      state.timer = window.setTimeout(next, ADVANCE_MS);
    }
  }

  function togglePaused() {
    state.paused = !state.paused;
    restartTimer();
    renderFilmstrip();
  }

  function setMode(mode) {
    state.mode = mode === 'briefing' ? 'briefing' : 'wall';
    document.body.classList.toggle('is-wall-mode', state.mode === 'wall');
    renderHeader();
    renderFilmstrip();
    restartTimer();
    resetCursor();
  }

  function resetCursor() {
    document.body.classList.remove('is-cursor-hidden');
    if (state.cursorTimer) { window.clearTimeout(state.cursorTimer); }
    if (state.mode !== 'wall') { return; }
    state.cursorTimer = window.setTimeout(function () {
      document.body.classList.add('is-cursor-hidden');
    }, CURSOR_IDLE_MS);
  }

  function closeOverlays() {
    $('lightbox').hidden = true;
    $('assumptions').hidden = true;
  }

  // Friendly labels for the tile.metrics keys that show up across the three
  // use cases. Anything not listed here still renders (falls back to the raw
  // key) rather than being silently dropped -- an unlabelled metric beats a
  // missing one.
  var METRIC_LABELS = {
    commodity: 'Commodity',
    asset_type: 'Asset type',
    review_priority: 'Review priority',
    growth_pct: 'Growth (%)',
    excursion_pct: 'Excursion (%)',
    bottleneck_score: 'Bottleneck score',
    yard_change_pct: 'Yard change (%)',
    coastal_flood_pct: 'Coastal flood (%)',
    access_exposure: 'Access exposure'
  };

  function metricLabel(key) { return METRIC_LABELS[key] || key; }

  // tile.metrics is schema-required and carries caveats (e.g. UC3's
  // yard_change_note / queue_note) that exist specifically so a proxy value
  // is never read as a count. Keys ending "_note" are prose, not a
  // label/value pair, so they render as their own caveat paragraphs instead
  // of a "Yard Change Note: ..." row.
  function renderLightboxMetrics(tile) {
    var dl = $('lightbox-metrics');
    var notesBox = $('lightbox-notes');
    dl.textContent = '';
    notesBox.textContent = '';

    var metrics = tile.metrics || {};
    Object.keys(metrics).forEach(function (key) {
      if (/_note$/.test(key)) {
        notesBox.appendChild(el('p', 'lightbox__note', metrics[key]));
        return;
      }
      dl.appendChild(el('dt', null, metricLabel(key)));
      dl.appendChild(el('dd', null, String(metrics[key])));
    });
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined && text !== null) { node.textContent = text; }
    return node;
  }

  function openLightbox(tile) {
    if (!tile || !tile.img) { return; }
    // tile.img is a path relative to data/wall.json ("tiles/...png"), not to
    // this document. window.wallRenderers.tileImgSrc() is the one canonical
    // definition of that path convention -- see renderers.js.
    $('lightbox-img').src = window.wallRenderers.tileImgSrc(tile);
    $('lightbox-img').alt = tile.label;
    $('lightbox-caption').textContent =
      tile.label + ' - ' + tile.status_text + ' - ' + (tile.headline_metric || '');
    // tile.analysis is schema-required (pipeline/wall_schema.json) -- the
    // same one-sentence interpretation the wall tile shows beneath its
    // imagery, repeated here since the lightbox is the detail view.
    $('lightbox-analysis').textContent = tile.analysis || '';
    renderLightboxMetrics(tile);
    // The lightbox is a full-screen overlay that covers the page-level
    // #disclaimer -- every monetary figure on the wall carries the
    // disclaimer, and tile.headline_metric above is a USD range for every
    // use-case-1 tile, so the disclaimer must be repeated here rather than
    // left behind under the overlay.
    $('lightbox-disclaimer').textContent = state.data.disclaimer;
    $('lightbox').hidden = false;
  }

  function toggleAssumptions() {
    var panel = $('assumptions');
    if (panel.hidden) {
      // registry/economics.yaml states it is "displayed verbatim in the
      // wall's Assumptions panel, so treat the comments as user-facing
      // copy" -- protection_uplift's provenance and the scope paragraph both
      // live only in those comments. JSON.stringify(state.data.assumptions)
      // would throw every comment away, so assumptions_text (the raw file
      // text) is what actually renders here, not the parsed dict.
      $('assumptions-body').textContent = state.data.assumptions_text;
      panel.hidden = false;
    } else {
      panel.hidden = true;
    }
  }

  /* Every scenario ships precomputed in wall.json, so switching is a swap of
     which scene set is live -- no recompute, no fetch, no delay. Index 0 is
     the baseline; 1..n are the variants in registry order. */
  function scenarioStates() {
    return [null].concat(state.data.variants || []);
  }

  function activeSceneSet() {
    var variant = scenarioStates()[state.variantIndex];
    return variant ? variant.scenes : state.data.scenes;
  }

  function activeHeadline() {
    var variant = scenarioStates()[state.variantIndex];
    return variant ? variant.headline : state.data.headline;
  }

  function activeScenarioName() {
    var variant = scenarioStates()[state.variantIndex];
    return variant ? variant.name : null;
  }

  function cycleScenario() {
    var count = scenarioStates().length;
    if (count < 2) { return; }
    state.variantIndex = (state.variantIndex + 1) % count;

    // A variant's scene set is not guaranteed to have the same length as the
    // baseline (or as whichever variant was active before). Re-clamp the
    // current scene index into the newly active set so renderScene() never
    // indexes past its end.
    var sceneCount = activeSceneSet().length;
    state.sceneIndex = sceneCount ? clampIndex(state.sceneIndex, sceneCount) : 0;

    renderScene();
    // renderFilmstrip() rebuilds the progress element from scratch on every
    // render (fresh animationDuration, restarted CSS animation), so the
    // underlying setTimeout must restart with it -- otherwise the visible bar
    // and the real advance timer disagree about how much time is left.
    restartTimer();
  }

  function onKeyDown(event) {
    var key = event.key;
    if (key === 'Escape') { closeOverlays(); return; }
    if (key === '0') { goTo(0); return; }
    if (key === '1' || key === '2' || key === '3') { goTo(parseInt(key, 10)); return; }
    if (key === ' ') {
      // Pause/resume without changing mode: a presenter who hits Space in
      // briefing mode wants the timer held, not the wall handed back to itself.
      event.preventDefault();
      togglePaused();
      return;
    }
    if (key === 'm' || key === 'M') {
      setMode(state.mode === 'wall' ? 'briefing' : 'wall'); return;
    }
    if (key === 'a' || key === 'A') { toggleAssumptions(); return; }
    if (key === 'f' || key === 'F') {
      if (document.fullscreenElement) { document.exitFullscreen(); }
      else if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen();
      }
      return;
    }
    if (key === 's' || key === 'S') { cycleScenario(); }
  }

  function startBurnInShift() {
    // An always-on display will retain a static layout. A one-pixel shift on a
    // slow cycle is invisible to a viewer and enough to prevent it.
    window.setInterval(function () {
      state.burnInIndex = (state.burnInIndex + 1) % BURN_IN_STEPS.length;
      var offset = BURN_IN_STEPS[state.burnInIndex];
      $('wall').style.transform = 'translate(' + offset + 'px, ' + offset + 'px)';
    }, BURN_IN_MS);
  }

  function showSetupError() {
    $('setup-error').hidden = false;
    $('wall').hidden = true;
  }

  function start(data) {
    state.data = data;
    $('wall').hidden = false;
    $('setup-error').hidden = true;

    // Input handling and burn-in protection must survive a broken first
    // render, so they are wired up before that render is attempted -- not
    // after it. renderScene() already isolates the renderer call (see
    // above), so goTo(0) should not throw in practice; the try/catch here is
    // a second line of defense so that even an unanticipated throw during
    // setMode()/goTo() cannot skip the rest of setup, on a display where
    // "no keyboard for days" is the failure mode, not a stack trace.
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('mousemove', resetCursor);
    Array.prototype.forEach.call(document.querySelectorAll('[data-close]'),
      function (button) { button.addEventListener('click', closeOverlays); });
    startBurnInShift();

    try {
      setMode(modeFromUrl());
      goTo(0);
    } catch (renderError) {
      window.console.error('wall initial render failed:', renderError);
    }
  }

  window.wallApp = {
    state: state, goTo: goTo, next: next, setMode: setMode,
    toggleAssumptions: toggleAssumptions, openLightbox: openLightbox,
    closeOverlays: closeOverlays, togglePaused: togglePaused,
    cycleScenario: cycleScenario
  };

  window.addEventListener('DOMContentLoaded', function () {
    // The reject handler is passed as the second argument to .then (not
    // chained on afterward as .catch) so it only ever sees a failure to
    // fetch or parse data/wall.json. A chained .catch would also swallow
    // exceptions thrown later while rendering (e.g. a renderer script that
    // has not shipped yet), which would then be misreported as "wall.json
    // could not be loaded" and show the setup screen for a problem that has
    // nothing to do with the data file.
    fetch('data/wall.json', { cache: 'no-store' })
      .then(function (response) {
        if (!response.ok) { throw new Error('HTTP ' + response.status); }
        return response.json();
      })
      .then(function (data) {
        try {
          start(data);
        } catch (renderError) {
          // Data loaded and parsed fine; the failure happened while
          // rendering (e.g. window.wallRenderers is not defined because the
          // renderer script has not been added yet). Log it for
          // diagnostics, but do not claim the data is missing.
          window.console.error('wall render failed:', renderError);
        }
      }, function (fetchError) {
        window.console.error('wall.json could not be loaded:', fetchError);
        showSetupError();
      });
  });
}());
