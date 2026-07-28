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

  // Horizontal auto-pan: gentle and continuous on an unattended wall, so a
  // display nobody touches still reveals every tile/pair without input.
  // Slow on purpose -- this is ambient motion, not a carousel -- with a
  // pause at each end long enough to read the tiles sitting at that edge
  // before reversing.
  var PAN_PX_PER_SEC = 34;
  var PAN_END_PAUSE_MS = 3200;
  var COUNT_UP_MS = 700;

  var REDUCE_MOTION = !!(window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  var state = {
    data: null,
    sceneIndex: 0,
    variantIndex: 0,
    mode: 'wall',
    paused: false,
    timer: null,
    cursorTimer: null,
    burnInIndex: 0,
    panControllers: []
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

  function imagerySourceLabel(source) {
    return source === 'real' ? 'real imagery' : 'synthetic imagery';
  }

  function renderHeader() {
    var scene = activeSceneSet()[state.sceneIndex];
    $('scene-title').textContent = scene.title;
    $('scene-subtitle').textContent = scene.subtitle;
    $('built-at').textContent = 'Built ' + formatBuiltAt(state.data.built_at) +
      ' - registry ' + state.data.registry_hash +
      ' - ' + imagerySourceLabel(state.data.imagery_source);

    var stale = hoursSince(state.data.built_at) > state.data.stale_after_hours;
    $('stale-chip').hidden = !stale;

    var scenarioChip = $('scenario-chip');
    var scenarioName = activeScenarioName();
    scenarioChip.textContent = scenarioName ? 'SCENARIO: ' + scenarioName : '';
    scenarioChip.hidden = !scenarioName;

    $('mode-chip').textContent = state.mode === 'wall' ? 'OPS WALL' : 'BRIEFING';
    $('disclaimer').textContent = state.data.disclaimer;
  }

  // The marquee loops by translating a track holding TWO back-to-back
  // copies of the same text exactly -50%: when the first copy has scrolled
  // fully past, the second (identical) copy is sitting exactly where the
  // first one started, so the jump from -50% back to 0% is invisible. The
  // duplicate is aria-hidden so a screen reader announces the alert text
  // once, not twice.
  function renderTicker() {
    var scene = activeSceneSet()[state.sceneIndex];
    var ticker = $('ticker');
    var alerts = scene.alerts || [];

    ticker.textContent = '';
    if (!alerts.length) {
      ticker.hidden = true;
      return;
    }
    ticker.hidden = false;

    var text = alerts.join('     |     ');
    var track = el('div', 'ticker__track');
    var seg = el('span', 'ticker__seg', text);
    var dup = el('span', 'ticker__seg ticker__seg--dup', text);
    dup.setAttribute('aria-hidden', 'true');
    track.appendChild(seg);
    track.appendChild(dup);
    // Duration scales with the text so a long alert string is not whipped
    // past faster than it can be read (reduced motion switches the ticker
    // to a static truncated line via CSS, so this duration is moot then).
    track.style.animationDuration = Math.max(14, Math.round(text.length / 12)) + 's';
    ticker.appendChild(track);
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

  // ---------- Horizontal auto-pan ----------
  //
  // Every .tile-wall / .pairs-grid the current scene just rendered scrolls
  // itself, slowly and continuously, when nobody is at the wall to do it by
  // hand -- see the brief: "on a wall nobody touches, horizontal content
  // that needs scrolling should pan on its own." Direction reverses at each
  // end with a pause long enough to read what is sitting there. Briefing
  // mode does not run this loop at all -- a presenter drags or arrows
  // through it instead (see wireDrag() and the Arrow handling in
  // onKeyDown()) -- and reduced motion skips it entirely in every mode,
  // leaving native scroll (wheel/trackpad/drag) as the only way to move it.

  // Each entry in state.panControllers is a zero-arg "stop" closure (not a
  // raw rAF id) precisely so it can always cancel whichever frame is
  // CURRENTLY outstanding for its container -- a raw id captured once,
  // pushed once, would go stale the moment the loop scheduled its next
  // frame, and re-pushing a fresh id on every single animation frame
  // (i.e. ~2700 times over a 45s scene at 60fps) would grow this array
  // without bound for no benefit, since cancelling an id whose frame
  // already ran is a harmless no-op anyway.
  function stopHorizontalPans() {
    state.panControllers.forEach(function (stop) { stop(); });
    state.panControllers = [];
  }

  function startHorizontalPan(container) {
    var maxScroll = container.scrollWidth - container.clientWidth;
    if (maxScroll <= 1) { return; } // fits already -- nothing to pan

    var direction = 1;
    var pos = container.scrollLeft;
    var pausedUntil = 0;
    var lastTs = null;
    var rafId = null;

    function frame(ts) {
      if (state.mode !== 'wall') { return; } // mode changed since this loop started
      if (lastTs === null) { lastTs = ts; }
      var dt = ts - lastTs;
      lastTs = ts;

      if (ts >= pausedUntil) {
        pos += direction * PAN_PX_PER_SEC * (dt / 1000);
        if (pos >= maxScroll) {
          pos = maxScroll; direction = -1; pausedUntil = ts + PAN_END_PAUSE_MS;
        } else if (pos <= 0) {
          pos = 0; direction = 1; pausedUntil = ts + PAN_END_PAUSE_MS;
        }
        container.scrollLeft = pos;
      }
      rafId = window.requestAnimationFrame(frame);
    }
    rafId = window.requestAnimationFrame(frame);
    state.panControllers.push(function () { window.cancelAnimationFrame(rafId); });
  }

  // Briefing-mode dragging: pointer events work for mouse and touch alike.
  //
  // A press is not a drag until it has actually moved -- DRAG_THRESHOLD_PX
  // gates that. Below the threshold nothing but bookkeeping happens: no
  // is-dragging class, and critically no setPointerCapture, because
  // capturing the pointer on pointerdown redirects the click that a browser
  // would otherwise fire on mouseup back to the ORIGINAL target (a "Before"/
  // "Radar"/"Change overlay" button, or a tile figure) -- that redirect is
  // what was swallowing every real click on this row before this fix, even
  // though nothing here ever called preventDefault. Only once movement
  // crosses the threshold do we commit to a drag: add is-dragging and THEN
  // capture the pointer, past the point any click could still fire for this
  // gesture.
  var DRAG_THRESHOLD_PX = 6;

  function wireDrag(container) {
    var dragging = false;
    var pointerId = null;
    var startX = 0;
    var startY = 0;
    var startScroll = 0;

    container.addEventListener('pointerdown', function (event) {
      dragging = false;
      pointerId = event.pointerId;
      startX = event.clientX;
      startY = event.clientY;
      startScroll = container.scrollLeft;
    });
    container.addEventListener('pointermove', function (event) {
      if (pointerId === null || event.pointerId !== pointerId) { return; }
      if (!dragging) {
        var movedX = event.clientX - startX;
        var movedY = event.clientY - startY;
        if (Math.abs(movedX) < DRAG_THRESHOLD_PX && Math.abs(movedY) < DRAG_THRESHOLD_PX) {
          return; // still within click tolerance -- not a drag yet
        }
        dragging = true;
        container.classList.add('is-dragging');
        if (container.setPointerCapture) { container.setPointerCapture(pointerId); }
      }
      container.scrollLeft = startScroll - (event.clientX - startX);
    });
    function endDrag(event) {
      if (pointerId !== null && container.hasPointerCapture &&
        container.hasPointerCapture(pointerId) && container.releasePointerCapture) {
        container.releasePointerCapture(pointerId);
      }
      dragging = false;
      pointerId = null;
      container.classList.remove('is-dragging');
    }
    container.addEventListener('pointerup', endDrag);
    container.addEventListener('pointercancel', endDrag);
  }

  function setupHorizontalScrollers(root) {
    var containers = root.querySelectorAll('.tile-wall, .pairs-grid');
    Array.prototype.forEach.call(containers, function (container) {
      wireDrag(container);
      if (state.mode === 'wall' && !REDUCE_MOTION) { startHorizontalPan(container); }
    });
  }

  // ---------- Count-up ----------
  //
  // "Counters that count up when a scene enters" -- generic over every
  // headline-style figure on the wall, ranges included ("USD 74-146M" has
  // two numbers, "2 / 3" has two, "6.3 d" has one with a decimal): every
  // digit run in the final string ramps from 0 up to itself independently,
  // formatted back with the same decimal precision it started with, while
  // every non-numeric character (units, the "USD" prefix, the "/") stays
  // put. Short (700ms) and eased out so it settles well before a viewer's
  // eye lands on it, and well before this scene could auto-advance.
  function animateCountUp(node, finalText) {
    if (REDUCE_MOTION || !/\d/.test(finalText)) { node.textContent = finalText; return; }
    var start = null;

    function frame(ts) {
      if (start === null) { start = ts; }
      var t = Math.min((ts - start) / COUNT_UP_MS, 1);
      var eased = 1 - Math.pow(1 - t, 3);
      node.textContent = finalText.replace(/\d+(\.\d+)?/g, function (match) {
        var target = parseFloat(match);
        var decimals = (match.split('.')[1] || '').length;
        return (target * eased).toFixed(decimals);
      });
      if (t < 1) { window.requestAnimationFrame(frame); }
    }
    window.requestAnimationFrame(frame);
  }

  function applyCountUps(root) {
    var nodes = root.querySelectorAll('.kpi__value, .total-band__value, .var-footer__value');
    Array.prototype.forEach.call(nodes, function (node) {
      animateCountUp(node, node.textContent);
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
    stopHorizontalPans();

    // The scene body renderer is isolated from the rest of the chrome: it is
    // the piece most likely to fail (missing renderer script, a scenario's
    // data shape the renderer does not expect, and so on), and none of
    // renderHeader/renderTicker/renderFilmstrip depend on its output. A
    // throw here should cost the scene body, not the header, ticker, and
    // filmstrip that a presenter or wall viewer relies on to stay oriented.
    try {
      // uc2 (land-use) and uc3 (port) scenes both ship every site/port as a
      // satellite/classification pair panel (see build_scenes.py's
      // _uc2_pairs/_uc3_pairs) -- landUseChange renders whichever scene hands
      // it a non-empty `pairs` array, generic beyond its uc2-derived name
      // (see its own docstring). uc1 (corridor) has no per-asset
      // classification pairing, so it stays on the plain tile wall.
      var rendered = scene.id === 'overview' ? renderers.overview(scene, data)
        : (scene.id === 'uc2_landuse_change' || scene.id === 'uc3_port_bottleneck')
          ? renderers.landUseChange(scene, data)
        : renderers.useCase(scene, data);
      body.appendChild(rendered);

      // Force a reflow so the entry transition replays on every scene change.
      void body.offsetWidth;
      body.classList.add('scene-body--entering');

      applyCountUps(body);
      setupHorizontalScrollers(body);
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

    // A running pan loop notices a switch INTO briefing on its own (its
    // frame() bails out the moment state.mode !== 'wall'), but the reverse
    // -- switching INTO wall mode -- has nothing to restart the loop until
    // the next scene change, since renderScene() is what normally wires
    // this up. Restart it here too so toggling mode ('m') pans immediately
    // rather than only after the next scene advance.
    stopHorizontalPans();
    if (state.mode === 'wall' && !REDUCE_MOTION) {
      var containers = $('scene-body').querySelectorAll('.tile-wall, .pairs-grid');
      Array.prototype.forEach.call(containers, startHorizontalPan);
    }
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
    access_exposure: 'Access exposure',
    observed_coverage_pct: 'Observed coverage (%)'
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

  // tile.legend is optional (wall_schema.json's tile definition) -- only the
  // uc2 classification tile carries one (build_scenes._uc2_pairs attaches
  // the same per-class share breakdown the pair panel's own legend shows,
  // see wall/renderers.js's legendEl). Every other tile has none, so the box
  // stays hidden rather than showing an empty "Land cover" label.
  function renderLightboxLegend(tile) {
    var box = $('lightbox-legend-box');
    var mount = $('lightbox-legend');
    mount.textContent = '';
    if (tile.legend && tile.legend.length) {
      mount.appendChild(window.wallRenderers.legendEl(tile.legend));
      box.hidden = false;
    } else {
      box.hidden = true;
    }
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
    // tile.date is schema-required (pipeline/wall_schema.json) -- the
    // acquisition date of the specific scene this tile shows (null renders
    // as "Date unknown" rather than a guess; see renderers.js's formatDate).
    $('lightbox-date').textContent = 'Captured ' + window.wallRenderers.formatDate(tile.date);
    // tile.analysis is schema-required (pipeline/wall_schema.json) -- the
    // same one-sentence interpretation the wall tile shows beneath its
    // imagery, repeated here since the lightbox is the detail view.
    $('lightbox-analysis').textContent = tile.analysis || '';
    renderLightboxMetrics(tile);
    renderLightboxLegend(tile);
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
    if (key === 's' || key === 'S') { cycleScenario(); return; }
    if (key === 'ArrowLeft' || key === 'ArrowRight') {
      // The wall itself already auto-pans (see startHorizontalPan); arrow
      // keys are the Briefing-mode equivalent of a presenter's drag, so
      // they only drive the strip in Briefing, and never fight the wall's
      // own auto-pan loop by also nudging it in wall mode. scrollBy()'s
      // explicit behavior: 'smooth' is unaffected by the .tile-wall/
      // .pairs-grid CSS deliberately having no scroll-behavior of its own
      // (see the comment on those rules in styles.css).
      if (state.mode !== 'briefing') { return; }
      var container = $('scene-body').querySelector('.tile-wall, .pairs-grid');
      if (!container) { return; }
      event.preventDefault();
      var delta = container.clientWidth * 0.6 * (key === 'ArrowLeft' ? -1 : 1);
      container.scrollBy({ left: delta, behavior: 'smooth' });
    }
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
