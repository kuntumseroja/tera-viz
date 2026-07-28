/* Scene renderers for the DSI wall.
 *
 * Direction D+ -- imagery first. In every use-case scene the satellite tile
 * wall is the dominant element and the map is a small locator, not a basemap.
 * The overview scene is the source infographic, alive: same three numbered
 * panels, same value-at-risk footers, same total band.
 *
 * Every status indicator renders a colour AND a text label. Never one alone.
 */
(function () {
  'use strict';

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined && text !== null) { node.textContent = text; }
    return node;
  }

  function svgEl(tag, attributes) {
    var node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.keys(attributes || {}).forEach(function (name) {
      node.setAttribute(name, attributes[name]);
    });
    return node;
  }

  // wall.json is fetched from "data/wall.json" (see app.js), and every tile
  // path it carries (e.g. "tiles/berau_coal_optical_after.png") is relative
  // to that data/ directory, not to index.html. index.html is the document
  // serving this script, so an <img> src must be re-rooted through "data/"
  // or every tile and the lightbox would 404 against the page's own URL.
  function tileImgSrc(tile) {
    return tile.img ? 'data/' + tile.img : null;
  }

  var MONTH_ABBR = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  // pipeline/build_scenes.py ships every tile/pair date as either an ISO
  // "YYYY-MM-DD" string (from geo_core's GeoTIFF tag -- see s2_ingest.py /
  // sar_ingest.py) or null. null covers two honest cases this wall does not
  // try to tell apart in the UI: synthetic imagery (no real capture date
  // exists) and real imagery fetched before that tag existed (32 tiles on
  // this build). Either way, "Date unknown" beats guessing or silently
  // showing nothing where a date belongs. Short by design ("15 Aug 2023",
  // no time-of-day) -- this wall is read at 3-8 metres, not a log viewer.
  function formatDate(iso) {
    if (!iso) { return 'Date unknown'; }
    var parts = iso.split('-');
    var month = MONTH_ABBR[parseInt(parts[1], 10) - 1];
    if (parts.length !== 3 || !month) { return iso; }
    return parseInt(parts[2], 10) + ' ' + month + ' ' + parts[0];
  }

  // The metric slot in a tile's caption carries both the headline figure and
  // (whenever the tile actually has imagery to date) that imagery's capture
  // date -- one flex item, not two, so this rides the existing caption-head
  // layout instead of adding a row that risks growing the tile caption's
  // documented fixed-height budget (see the .tile__caption comment in
  // styles.css).
  function metricAndDateText(tile) {
    var parts = [];
    if (tile.headline_metric) { parts.push(tile.headline_metric); }
    if (tile.img) { parts.push(formatDate(tile.date)); }
    return parts.join('  ·  ');
  }

  /* A deliberately abstract locator: a graticule and status-coloured points
     over fixed national bounds. Not a basemap -- D+ demoted the map, and an
     honest abstract locator beats a fake coastline. */
  function locatorSvg(locator) {
    var width = 100;
    var height = 60;
    var bounds = locator.bounds;
    var svg = svgEl('svg', {
      viewBox: '0 0 ' + width + ' ' + height,
      class: 'locator', preserveAspectRatio: 'xMidYMid meet',
      role: 'img', 'aria-label': 'Locator map of monitored sites in Indonesia'
    });

    for (var gx = 0; gx <= width; gx += 10) {
      svg.appendChild(svgEl('line', {
        x1: gx, y1: 0, x2: gx, y2: height, class: 'locator__grid' }));
    }
    for (var gy = 0; gy <= height; gy += 10) {
      svg.appendChild(svgEl('line', {
        x1: 0, y1: gy, x2: width, y2: gy, class: 'locator__grid' }));
    }

    (locator.points || []).forEach(function (point) {
      var x = (point.lon - bounds[0]) / (bounds[2] - bounds[0]) * width;
      // SVG y grows downward, so the northern (higher-latitude) edge of the
      // bounds must map to y=0 and the southern edge to y=height -- invert
      // the fraction, do not just scale it.
      var y = height - (point.lat - bounds[1]) / (bounds[3] - bounds[1]) * height;

      // The radar ping ring is appended before the solid point so the
      // point paints on top of it (a legible dot with an expanding ring
      // behind it, not a ring obscuring the dot). Its animation duration
      // is severity-driven CSS (--pulse-high/medium/clear), not set here --
      // see .locator__ping--* in styles.css.
      svg.appendChild(svgEl('circle', {
        cx: x.toFixed(2), cy: y.toFixed(2), r: 1.6,
        class: 'locator__ping locator__ping--' + point.status
      }));
      svg.appendChild(svgEl('circle', {
        cx: x.toFixed(2), cy: y.toFixed(2), r: point.status === 'clear' ? 1.1 : 1.6,
        class: 'locator__point locator__point--' + point.status
      }));
    });

    return svg;
  }

  function statusDot(status, statusText) {
    var wrap = el('span', 'status');
    wrap.appendChild(el('span', 'status__dot status__dot--' + status));
    wrap.appendChild(el('span', 'status__text', statusText));
    return wrap;
  }

  function tileEl(tile) {
    var figure = el('figure', 'tile tile--' + tile.status);
    figure.setAttribute('tabindex', '0');
    figure.setAttribute('role', 'button');
    figure.setAttribute('aria-label', tile.label + ', ' + tile.status_text);

    var src = tileImgSrc(tile);
    if (src) {
      var img = el('img', 'tile__img');
      img.src = src;
      img.alt = tile.label;
      img.loading = 'eager';
      figure.appendChild(img);
    } else {
      var placeholder = el('div', 'tile__unavailable');
      placeholder.appendChild(el('span', null, 'Imagery unavailable'));
      placeholder.appendChild(el('span', 'tile__unavailable-note',
        'No usable scene for this site in the build window'));
      figure.appendChild(placeholder);
    }

    var caption = el('figcaption', 'tile__caption');

    var captionHead = el('div', 'tile__caption-head');
    captionHead.appendChild(el('span', 'tile__label', tile.label));
    captionHead.appendChild(statusDot(tile.status, tile.status_text));
    var metricText = metricAndDateText(tile);
    if (metricText) {
      captionHead.appendChild(el('span', 'tile__metric', metricText));
    }
    caption.appendChild(captionHead);

    // The analysis line is schema-required (pipeline/wall_schema.json), so
    // every tile carries one -- what TerraMind's classification actually
    // shows and means, composed once in build_scenes._tile_analysis. It is
    // interpretive prose, not a short identifying label like tile__label, so
    // it renders at the body-text floor rather than the 16px tile-label size
    // (see .tile__analysis in styles.css).
    if (tile.analysis) {
      caption.appendChild(el('p', 'tile__analysis', tile.analysis));
    }

    figure.appendChild(caption);

    function open() { window.wallApp.openLightbox(tile); }
    figure.addEventListener('click', open);
    figure.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); }
    });

    return figure;
  }

  /* ---------- Use case 2: satellite / classification pair panels ----------
   *
   * The land-use scene used to put every kind (before/after/SAR/change) for
   * every monitored site on the wall at once -- 9 sites x 4 kinds = 36
   * postage-stamp tiles, illegible from 3-8 metres and with no legend
   * anywhere explaining what the colour-blotched classification tile meant.
   * pipeline/build_scenes.py._uc2_pairs replaces that with large panels
   * (scene.pairs, one per monitored site, worst-first, uncapped -- see
   * scene.coverage_note, which now simply states every site is shown):
   * one satellite photo beside the model's land-cover classification of that
   * same scene, a legend of only the classes actually present, and a
   * plain-English caption. Before/SAR/change stay reachable per site via a
   * row of small "also available" buttons rather than competing for wall
   * space. With every site now on the wall at once, the panels overflow a
   * single screen width on a typical build -- they flow into a horizontal
   * row that scrolls and auto-pans, the same pattern .tile-wall already
   * uses (see the "Horizontal tile wall" comment in styles.css and app.js's
   * startHorizontalPan, which drives both).
   */

  // entry.share_label is schema-required (pipeline/wall_schema.json's
  // legend_entry) and pre-formatted by build_scenes._share_label -- e.g.
  // "38%" or "<1%" for a class present below this display's rounding
  // resolution. The wall computes nothing: this only ever places the string
  // the pipeline already produced next to the swatch/name it belongs to.
  function legendEl(entries) {
    var wrap = el('div', 'legend');
    (entries || []).forEach(function (entry) {
      var item = el('div', 'legend__item');
      var swatch = el('span', 'legend__swatch');
      swatch.style.background = entry.color;
      item.appendChild(swatch);
      item.appendChild(el('span', 'legend__name', entry.name));
      if (entry.share_label) {
        item.appendChild(el('span', 'legend__share', entry.share_label));
      }
      wrap.appendChild(item);
    });
    return wrap;
  }

  function pairImageEl(tile, kicker) {
    var figure = el('figure', 'pair-image');
    figure.setAttribute('tabindex', '0');
    figure.setAttribute('role', 'button');
    figure.setAttribute('aria-label', kicker + ': ' + tile.label);

    // The kicker already says what this image IS ("What the satellite
    // saw") -- appending its capture date here (only when there is an
    // actual image to date) puts the answer to "how old is this photo"
    // right on the panel, not one click away in the lightbox. This sits
    // inside the images row's own flexible track (.pair-image is a column
    // inside the panel's minmax(7rem, 1fr) row), so a date that makes the
    // kicker wrap to a second line only ever costs headroom that row can
    // already spare -- unlike the fixed-height head/caption rows above and
    // below it, which cannot (see the .pair__caption comment in
    // styles.css for what happens when one of those loses its floor).
    var kickerText = tile.img ? kicker + ' - ' + formatDate(tile.date) : kicker;
    figure.appendChild(el('p', 'pair-image__kicker', kickerText));

    var frame = el('div', 'pair-image__frame');
    var src = tileImgSrc(tile);
    if (src) {
      var img = el('img', 'pair-image__img');
      img.src = src;
      img.alt = tile.label;
      img.loading = 'eager';
      frame.appendChild(img);
    } else {
      var placeholder = el('div', 'tile__unavailable');
      placeholder.appendChild(el('span', null, 'Imagery unavailable'));
      frame.appendChild(placeholder);
    }
    figure.appendChild(frame);

    function open() { window.wallApp.openLightbox(tile); }
    figure.addEventListener('click', open);
    figure.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); }
    });

    return figure;
  }

  // Short, plain-language buttons for the kinds a pair panel does not lead
  // with -- the earlier photo, the radar scene, and the change overlay stay
  // one click away (the lightbox) instead of vanishing from the wall.
  var MORE_TILE_LABELS = {
    optical_before: 'Before', sar: 'Radar', change: 'Change overlay'
  };

  function moreTilesEl(tiles) {
    var wrap = el('div', 'pair-more');
    wrap.setAttribute('aria-label', 'Also available for this site');
    // "Also available:" as visible text plus three button labels wrapped to
    // a second line at the 20px floor within a ~415px-wide panel, eating
    // height the images (the entire point of this redesign) need far more.
    // The label stays for screen readers (via the wrapper's aria-label
    // above and each button's own text) without spending a visible row on
    // it -- sr-only, not display:none, so it is still announced.
    wrap.appendChild(el('span', 'pair-more__label sr-only', 'Also available:'));
    tiles.forEach(function (tile) {
      // This row already handles overflow by scrolling horizontally rather
      // than wrapping (see the comment on .pair-more in styles.css), so a
      // date appended to the label -- most importantly the "Before" button,
      // the only reachable place this pair panel identifies the *baseline*
      // (t0) scene's own capture date -- only ever makes a button wider,
      // never taller. Never clipped, unlike the fixed-height rows above it.
      var label = (MORE_TILE_LABELS[tile.kind] || tile.kind) + ' (' + formatDate(tile.date) + ')';
      var button = el('button', 'pair-more__btn', label);
      button.type = 'button';
      button.addEventListener('click', function () { window.wallApp.openLightbox(tile); });
      wrap.appendChild(button);
    });
    return wrap;
  }

  function pairEl(pair) {
    var node = el('section', 'pair pair--' + pair.status);

    var head = el('header', 'pair__head');
    head.appendChild(el('span', 'pair__name', pair.name));
    head.appendChild(statusDot(pair.status, pair.status_text));
    node.appendChild(head);

    var images = el('div', 'pair__images');
    images.appendChild(pairImageEl(pair.satellite_tile, 'What the satellite saw'));
    images.appendChild(pairImageEl(pair.classification_tile, 'What the model identified'));
    node.appendChild(images);

    if (pair.legend && pair.legend.length) {
      node.appendChild(legendEl(pair.legend));
    }

    node.appendChild(el('p', 'pair__caption', pair.caption));

    if (pair.more_tiles && pair.more_tiles.length) {
      node.appendChild(moreTilesEl(pair.more_tiles));
    }

    return node;
  }

  /* Shared right rail (locator + watchlist + var footer) for every use-case
     scene, including the land-use scene's paired-panel layout below. */
  function railEl(scene, data, listLabel) {
    var rail = el('aside', 'usecase-rail');

    var locatorBox = el('div', 'locator-box');
    locatorBox.appendChild(el('p', 'rail-label', 'Locator'));
    locatorBox.appendChild(locatorSvg(scene.locator));
    rail.appendChild(locatorBox);

    var listBox = el('div', 'rail-list');
    var rows = scene.corridors || scene.sites || scene.ports || [];
    listBox.appendChild(el('p', 'rail-label', listLabel));

    rows.slice(0, 6).forEach(function (row) {
      var item = el('div', 'rail-list__row');
      item.appendChild(el('span', 'rail-list__name', row.name));
      item.appendChild(statusDot(row.status, row.status_text));
      item.appendChild(el('span', 'rail-list__value', row.var_label || ''));
      listBox.appendChild(item);
    });
    rail.appendChild(listBox);

    rail.appendChild(varFooter(scene.var_label, data.disclaimer,
      data.headline.scope_label));
    return rail;
  }

  function landUseChange(scene, data) {
    // Generic beyond its uc2-derived name: any scene that ships a `pairs`
    // array (currently uc2's land-use sites and uc3's ports, both via
    // build_scenes.py's shared _pairs_for) renders through here, one
    // satellite/classification panel per entry.
    var root = el('div', 'scene scene--usecase scene--landuse');

    var kpis = el('div', 'kpi-rail');
    (scene.kpis || []).forEach(function (kpi) { kpis.appendChild(kpiEl(kpi)); });
    root.appendChild(kpis);

    if (scene.coverage_note) {
      root.appendChild(el('p', 'coverage-note', scene.coverage_note));
    }

    var main = el('div', 'usecase-main');

    // scene.pairs is the current schema (pipeline/build_scenes.py's
    // _uc2_pairs, one panel per monitored site, uncapped). A wall.json built
    // before that migration -- or any other producer that only ever emits
    // scene.tiles -- has no pairs to show; falling back to the same
    // horizontal tile-wall useCase() renders elsewhere means this scene
    // still shows every site it was handed instead of silently rendering an
    // empty column.
    if (scene.pairs && scene.pairs.length) {
      var col = el('div', 'pairs-col');
      if (scene.legend_note) {
        col.appendChild(el('p', 'legend-note', scene.legend_note));
      }
      var grid = el('div', 'pairs-grid');
      scene.pairs.forEach(function (pair) { grid.appendChild(pairEl(pair)); });
      col.appendChild(grid);
      main.appendChild(col);
    } else {
      var wall = el('div', 'tile-wall');
      (scene.tiles || []).forEach(function (tile) { wall.appendChild(tileEl(tile)); });
      main.appendChild(wall);
    }

    // Same list-label rule useCase() uses below: a corridor scene gets a
    // watchlist, a port scene gets terminal status, anything else (uc2's
    // sites) gets "Sites for review".
    var listLabel = scene.corridors ? 'Corridor watchlist'
      : scene.ports ? 'Terminal status' : 'Sites for review';
    main.appendChild(railEl(scene, data, listLabel));

    root.appendChild(main);
    return root;
  }

  function kpiEl(kpi) {
    var node = el('div', 'kpi kpi--' + kpi.status);
    node.appendChild(el('span', 'kpi__value', kpi.value));
    node.appendChild(el('span', 'kpi__label', kpi.label));
    return node;
  }

  // scopeLabel qualifies the value figure (e.g. "across 12 monitored sites")
  // -- it is optional because the overview's per-panel footers show a
  // use-case slice of the total, not the registry-wide figure the scope
  // label describes. It renders between the value and the disclaimer note so
  // it reads as a qualifier on the figure, not a caption lost beside it.
  function varFooter(label, disclaimer, scopeLabel) {
    var footer = el('div', 'var-footer');
    footer.appendChild(el('strong', 'var-footer__value', label));
    if (scopeLabel) {
      footer.appendChild(el('span', 'var-footer__scope', scopeLabel));
    }
    footer.appendChild(el('span', 'var-footer__note', disclaimer));
    return footer;
  }

  /* ---------- Use-case scene: tile wall dominant, locator demoted ---------- */

  function useCase(scene, data) {
    var root = el('div', 'scene scene--usecase');

    var kpis = el('div', 'kpi-rail');
    (scene.kpis || []).forEach(function (kpi) { kpis.appendChild(kpiEl(kpi)); });
    root.appendChild(kpis);

    var main = el('div', 'usecase-main');

    var wall = el('div', 'tile-wall');
    (scene.tiles || []).forEach(function (tile) { wall.appendChild(tileEl(tile)); });
    main.appendChild(wall);

    var listLabel = scene.corridors ? 'Corridor watchlist'
      : scene.ports ? 'Terminal status' : 'Sites for review';
    main.appendChild(railEl(scene, data, listLabel));

    root.appendChild(main);
    return root;
  }

  /* ---------- Overview scene: the infographic, alive ---------- */

  function panelEl(panel, disclaimer) {
    var node = el('section', 'panel');

    var head = el('header', 'panel__head');
    head.appendChild(el('span', 'panel__number', String(panel.number)));
    var titles = el('div', 'panel__titles');
    titles.appendChild(el('h2', 'panel__title', panel.title));
    titles.appendChild(el('p', 'panel__subtitle', panel.subtitle));
    head.appendChild(titles);
    node.appendChild(head);

    var tiles = el('div', 'panel__tiles');
    (panel.tiles || []).forEach(function (tile) { tiles.appendChild(tileEl(tile)); });
    node.appendChild(tiles);

    var list = el('ul', 'panel__bullets');
    (panel.bullets || []).forEach(function (bullet) {
      list.appendChild(el('li', null, bullet));
    });
    node.appendChild(list);

    node.appendChild(varFooter(panel.var_label, disclaimer));
    return node;
  }

  function overview(scene, data) {
    var root = el('div', 'scene scene--overview');

    var panels = el('div', 'panels');
    (scene.panels || []).forEach(function (panel) {
      panels.appendChild(panelEl(panel, data.disclaimer));
    });
    root.appendChild(panels);

    var band = el('div', 'total-band');
    band.appendChild(el('span', 'total-band__label',
      'Illustrative total value better protected'));
    // value and scope share one wrapper so the scope label reads as a
    // qualifier sitting under the figure, not a caption pushed away from it
    // by the band's own space-between justification.
    var figure = el('div', 'total-band__figure');
    figure.appendChild(el('strong', 'total-band__value',
      data.headline.total_var_label));
    figure.appendChild(el('span', 'total-band__scope',
      data.headline.scope_label));
    band.appendChild(figure);
    root.appendChild(band);

    return root;
  }

  window.wallRenderers = {
    overview: overview, useCase: useCase, landUseChange: landUseChange,
    locatorSvg: locatorSvg, tileEl: tileEl, tileImgSrc: tileImgSrc,
    legendEl: legendEl, formatDate: formatDate
  };
}());
