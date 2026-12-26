/* ==========================================================================
   WOLO release site · vanilla JS (no build step, works offline & on Pages)
   All benchmark values are copied verbatim (rounded to 4 d.p.) from
   SUBMISSION_V2/tables/all_paper_metrics.json  ->  stageC2_5fold / stageC1 /
   human_benchmark.  Specimens from assets/crops/crops_manifest.json.
   ========================================================================== */
(function () {
  'use strict';

  /* ----------------------------------------------------------------------
     DATA
     ---------------------------------------------------------------------- */
  var FAMILIES = {
    'Scratch':           { color: '#D1493B', label: 'Scratch' },
    'Classic IN-1k':     { color: '#C98B2B', label: 'Classic IN-1k' },
    'Supervised modern': { color: '#2A6F97', label: 'Supervised IN-21k/22k' },
    'Self-supervised':   { color: '#2F9E73', label: 'Self-supervised DINOv3' }
  };

  // 5-fold pooled primary models (stageC2_5fold). id/loeo = pooled out-of-fold (n=100);
  // id_tb / loeo_tb = zero-shot Test-B (n=153) from ID- or LOEO-trained folds;
  // single = strict single-frame 5-class accuracy & MAPE (ID-trained folds).
  var MODELS = [
    {"name":"ConvNeXt-IN22k","desc":"ConvNeXt-Tiny · ImageNet-22k · standard aug.","data":"real","family":"Supervised modern","params":"27.8M",
     "id":{"mae":0.0709,"ci":[0.0578,0.0859],"mape":18.73,"r2":0.9635,"icc":0.9114,"acc5":88.0},
     "id_tb":{"mean":0.1082,"sd":0.0433,"ens":0.0894,"ens_mape":18.44,"ens_r2":0.8111,"ens_acc5":83.7,"biomass":-14.34,"w1":0.0621},
     "single":{"id":76.65,"tb":67.84,"ta":49.9,"mix":64.8,"mape_mix":41.66},
     "loeo":{"mae":0.069,"ci":[0.0549,0.0859],"mape":18.83,"r2":0.9607,"icc":0.8406},
     "loeo_tb":{"mean":0.1296,"sd":0.0797,"ens":0.115,"ens_mape":23.04,"ens_r2":0.7664,"ens_acc5":77.1,"biomass":-21.71,"w1":0.0966}},
    {"name":"ConvNeXt-D3 (photo_gray)","desc":"ConvNeXt-Tiny · DINOv3 · lighting/greyscale/blur aug. (recommended)","data":"real","family":"Self-supervised","params":"27.8M","hero":true,
     "id":{"mae":0.0843,"ci":[0.0681,0.104],"mape":21.7,"r2":0.944,"icc":0.8741,"acc5":83.0},
     "id_tb":{"mean":0.0699,"sd":0.0078,"ens":0.0597,"ens_mape":13.91,"ens_r2":0.8696,"ens_acc5":88.9,"biomass":-3.94,"w1":0.0321},
     "single":{"id":73.4,"tb":76.48,"ta":46.21,"mix":65.36,"mape_mix":43.21},
     "loeo":{"mae":0.0928,"ci":[0.075,0.1135],"mape":24.66,"r2":0.9357,"icc":0.8112},
     "loeo_tb":{"mean":0.0802,"sd":0.0133,"ens":0.0689,"ens_mape":15.52,"ens_r2":0.8527,"ens_acc5":88.2,"biomass":-7.9,"w1":0.0377}},
    {"name":"ConvNeXt-D3","desc":"ConvNeXt-Tiny · DINOv3 · standard aug.","data":"real","family":"Self-supervised","params":"27.8M",
     "id":{"mae":0.081,"ci":[0.0657,0.0985],"mape":20.39,"r2":0.9509,"icc":0.8799,"acc5":88.0},
     "id_tb":{"mean":0.1179,"sd":0.0676,"ens":0.0809,"ens_mape":17.51,"ens_r2":0.8139,"ens_acc5":85.0,"biomass":-11.58,"w1":0.0523},
     "single":{"id":74.62,"tb":67.74,"ta":50.55,"mix":64.3,"mape_mix":43.91},
     "loeo":{"mae":0.0898,"ci":[0.0758,0.1056],"mape":21.54,"r2":0.9509,"icc":0.808},
     "loeo_tb":{"mean":0.1032,"sd":0.0275,"ens":0.0755,"ens_mape":16.46,"ens_r2":0.8345,"ens_acc5":85.0,"biomass":-11.43,"w1":0.0516}},
    {"name":"ConvNeXt-D3 (+synth)","desc":"ConvNeXt-Tiny · DINOv3 · standard aug. + 35% replicAnt","data":"synth","family":"Self-supervised","params":"27.8M",
     "id":{"mae":0.0734,"ci":[0.0596,0.0896],"mape":19.24,"r2":0.9592,"icc":0.8741,"acc5":85.0},
     "id_tb":{"mean":0.099,"sd":0.0228,"ens":0.0723,"ens_mape":16.21,"ens_r2":0.8506,"ens_acc5":86.9,"biomass":-7.41,"w1":0.0353},
     "single":{"id":71.86,"tb":68.48,"ta":48.47,"mix":62.94,"mape_mix":42.7},
     "loeo":{"mae":0.09,"ci":[0.073,0.1093],"mape":22.78,"r2":0.9411,"icc":0.7894},
     "loeo_tb":{"mean":0.0853,"sd":0.0298,"ens":0.065,"ens_mape":14.43,"ens_r2":0.857,"ens_acc5":88.2,"biomass":-6.85,"w1":0.037}},
    {"name":"ViT-S-IN21k","desc":"ViT-Small/16 · ImageNet-21k · standard aug.","data":"real","family":"Supervised modern","params":"21.7M",
     "id":{"mae":0.0729,"ci":[0.0572,0.0915],"mape":20.26,"r2":0.9543,"icc":0.8991,"acc5":87.0},
     "id_tb":{"mean":0.1017,"sd":0.0332,"ens":0.0774,"ens_mape":17.05,"ens_r2":0.8263,"ens_acc5":85.0,"biomass":-8.39,"w1":0.036},
     "single":{"id":76.2,"tb":67.93,"ta":52.31,"mix":65.48,"mape_mix":41.48},
     "loeo":{"mae":0.0777,"ci":[0.0625,0.0955],"mape":20.4,"r2":0.9532,"icc":0.8426},
     "loeo_tb":{"mean":0.1048,"sd":0.0669,"ens":0.0837,"ens_mape":17.56,"ens_r2":0.8162,"ens_acc5":86.3,"biomass":-14.28,"w1":0.0588}},
    {"name":"ViT-S-D3","desc":"ViT-Small/16 · DINOv3 · standard aug.","data":"real","family":"Self-supervised","params":"21.7M",
     "id":{"mae":0.0805,"ci":[0.0649,0.0991],"mape":22.73,"r2":0.9502,"icc":0.8732,"acc5":82.0},
     "id_tb":{"mean":0.1266,"sd":0.0447,"ens":0.1148,"ens_mape":22.84,"ens_r2":0.6743,"ens_acc5":73.2,"biomass":-11.42,"w1":0.0621},
     "single":{"id":71.83,"tb":63.19,"ta":50.25,"mix":61.76,"mape_mix":45.58},
     "loeo":{"mae":0.0794,"ci":[0.065,0.0964],"mape":20.52,"r2":0.9547,"icc":0.8146},
     "loeo_tb":{"mean":0.0973,"sd":0.0238,"ens":0.0807,"ens_mape":18.65,"ens_r2":0.8217,"ens_acc5":83.7,"biomass":-5.05,"w1":0.0345}},
    {"name":"EfficientNet-B0","desc":"EfficientNet-B0 · ImageNet-1k · standard aug.","data":"real","family":"Classic IN-1k","params":"4.0M",
     "id":{"mae":0.0977,"ci":[0.0765,0.1215],"mape":28.57,"r2":0.9196,"icc":0.8486,"acc5":80.0},
     "id_tb":{"mean":0.1389,"sd":0.0246,"ens":0.1273,"ens_mape":26.19,"ens_r2":0.6836,"ens_acc5":68.0,"biomass":-22.45,"w1":0.0965},
     "single":{"id":66.36,"tb":57.66,"ta":51.4,"mix":58.47,"mape_mix":49.0},
     "loeo":{"mae":0.0923,"ci":[0.0743,0.1129],"mape":26.17,"r2":0.9344,"icc":0.7737},
     "loeo_tb":{"mean":0.1276,"sd":0.0157,"ens":0.1205,"ens_mape":24.71,"ens_r2":0.707,"ens_acc5":69.9,"biomass":-21.51,"w1":0.0934}},
    {"name":"Scratch-CNN","desc":"Custom VGG-style CNN · from scratch","data":"real","family":"Scratch","params":"17.1M",
     "id":{"mae":0.0921,"ci":[0.0706,0.117],"mape":26.27,"r2":0.9207,"icc":0.8588,"acc5":81.0},
     "id_tb":{"mean":0.18,"sd":0.0387,"ens":0.1649,"ens_mape":38.73,"ens_r2":0.5798,"ens_acc5":60.1,"biomass":-18.59,"w1":0.1156},
     "single":{"id":67.73,"tb":50.79,"ta":46.26,"mix":54.93,"mape_mix":56.86},
     "loeo":{"mae":0.1886,"ci":[0.1507,0.2294],"mape":75.01,"r2":0.7314,"icc":0.7037},
     "loeo_tb":{"mean":0.1803,"sd":0.0468,"ens":0.1672,"ens_mape":36.69,"ens_r2":0.5879,"ens_acc5":62.1,"biomass":-25.98,"w1":0.1392}}
  ];

  // Fold-0 reference controls (stageC1; ID fold_0, LOEO dry-leaves, Test-B from ID fold_0).
  var CONTROLS = [
    {"name":"ResNet-18","desc":"ResNet-18 · ImageNet-1k","data":"real","family":"Classic IN-1k","params":"11.2M","ctrl":true,
     "id":{"mae":0.0874,"ci":[0.0523,0.1311],"mape":21.99,"r2":0.9443},"loeo":{"mae":0.0777,"mape":20.87,"r2":0.9636},
     "tb":{"mae":0.1379,"mape":29.06,"r2":0.6289}},
    {"name":"Scratch-CNN (GAP)","desc":"Scratch-CNN · GlobalAveragePooling","data":"real","family":"Scratch","params":"0.30M","ctrl":true,
     "id":{"mae":0.2034,"ci":[0.1488,0.2622],"mape":39.38,"r2":0.7909},"loeo":{"mae":0.2986,"mape":90.26,"r2":0.5448},
     "tb":{"mae":0.2572,"mape":45.54,"r2":0.2417}}
  ];

  // human_benchmark (n=14 participants; 30 test images)
  var HUMANS = [
    { name: 'All humans', desc: 'n = 14 · mean ± SD', human: true, acc: 39.8, acc_sd: 10.2, mape: 114.8 },
    { name: 'Experts', desc: 'n = 5 leaf-cutter ant researchers', human: true, acc: 45.3, mape: 93.4 },
    { name: 'Non-experts', desc: 'n = 9', human: true, acc: 37.6, mape: 126.6 }
  ];

  // crops_manifest.json
  var SPECIMENS = {
    id: [
      { f: 'id_c1.png', cls: 1, m: 1.2, p: 1.3 }, { f: 'id_c2.png', cls: 2, m: 2.8, p: 2.2 },
      { f: 'id_c3.png', cls: 3, m: 6.6, p: 7.4 }, { f: 'id_c4.png', cls: 4, m: 14.3, p: 12.4 },
      { f: 'id_c5.png', cls: 5, m: 36.1, p: 32.8 }
    ],
    testb: [
      { f: 'testb_c1.png', cls: 1, m: 1.9, p: 1.6 }, { f: 'testb_c2.png', cls: 2, m: 3.0, p: 3.2 },
      { f: 'testb_c3.png', cls: 3, m: 7.1, p: 7.1 }, { f: 'testb_c4.png', cls: 4, m: 15.5, p: 17.8 },
      { f: 'testb_c5.png', cls: 5, m: 36.8, p: 34.8 }
    ]
  };
  var CLASS_RANGES = ['< 2.15 mg', '2.15–4.70 mg', '4.70–10.25 mg', '10.25–24.40 mg', '> 24.40 mg'];
  var SPEC_NOTES = {
    id: 'Unseen individuals from the multi-camera recording rig (<em>MultiCamAnts</em>), one per 5-class mass bin. Positions on a logarithmic (log<sub>10</sub>) mass axis.',
    testb: 'Zero-shot out-of-distribution (OOD): foragers in a dense top-down laboratory foraging arena (<em>Test-B</em>). Colony, camera and scene were never seen in training. Positions on a logarithmic (log<sub>10</sub>) mass axis.'
  };

  /* ----------------------------------------------------------------------
     HELPERS
     ---------------------------------------------------------------------- */
  function $(s, r) { return (r || document).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function fx(v, d) { return v == null || isNaN(v) ? null : Number(v).toFixed(d); }
  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var toastTimer;
  function toast(msg) {
    var t = $('#toast'); if (!t) return;
    t.textContent = msg; t.classList.add('show');
    clearTimeout(toastTimer); toastTimer = setTimeout(function () { t.classList.remove('show'); }, 1900);
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise(function (resolve, reject) {
      var ta = document.createElement('textarea');
      ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy') ? resolve() : reject(new Error('copy failed')); } catch (e) { reject(e); }
      document.body.removeChild(ta);
    });
  }

  /* ----------------------------------------------------------------------
     THEME
     ---------------------------------------------------------------------- */
  function initTheme() {
    var btn = $('#themeToggle'); if (!btn) return;
    function apply(t) {
      document.documentElement.setAttribute('data-theme', t);
      btn.setAttribute('aria-pressed', t === 'dark' ? 'true' : 'false');
      var meta = $('meta[name="theme-color"]'); if (meta) meta.setAttribute('content', t === 'dark' ? '#0E1521' : '#1F3A68');
    }
    apply(document.documentElement.getAttribute('data-theme') || 'light');
    btn.addEventListener('click', function () {
      var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      apply(next);
      try { localStorage.setItem('wolo-theme', next); } catch (e) {}
    });
  }

  /* ----------------------------------------------------------------------
     NAV: sticky shadow, mobile menu, scroll-spy
     ---------------------------------------------------------------------- */
  function initNav() {
    var nav = $('#nav'), links = $('#navLinks'), burger = $('#navBurger');
    function onScroll() { nav.classList.toggle('is-scrolled', window.scrollY > 8); }
    window.addEventListener('scroll', onScroll, { passive: true }); onScroll();

    if (burger) {
      burger.addEventListener('click', function () {
        var open = links.classList.toggle('is-open');
        burger.setAttribute('aria-expanded', open ? 'true' : 'false');
      });
      $$('a', links).forEach(function (a) {
        a.addEventListener('click', function () { links.classList.remove('is-open'); burger.setAttribute('aria-expanded', 'false'); });
      });
    }

    var spyLinks = $$('a[data-spy]', links);
    var sections = spyLinks.map(function (a) { return document.getElementById(a.getAttribute('data-spy')); }).filter(Boolean);
    function spy() {
      var y = window.scrollY + window.innerHeight * 0.32, current = null;
      sections.forEach(function (s) { if (s.offsetTop <= y) current = s.id; });
      if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4 && sections.length) current = sections[sections.length - 1].id;
      spyLinks.forEach(function (a) { a.classList.toggle('is-active', a.getAttribute('data-spy') === current); });
    }
    var ticking = false;
    window.addEventListener('scroll', function () {
      if (!ticking) { ticking = true; requestAnimationFrame(function () { spy(); ticking = false; }); }
    }, { passive: true });
    window.addEventListener('resize', spy); spy();
  }

  /* ----------------------------------------------------------------------
     REVEAL ON SCROLL
     ---------------------------------------------------------------------- */
  function initReveal() {
    var els = $$('.reveal');
    if (!('IntersectionObserver' in window) || reduceMotion) { els.forEach(function (e) { e.classList.add('is-in'); }); return; }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add('is-in'); io.unobserve(en.target); } });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    els.forEach(function (e) { io.observe(e); });
  }

  /* ----------------------------------------------------------------------
     SPECIMEN STRIP
     ---------------------------------------------------------------------- */
  var AX_MIN = 1, AX_MAX = 50;
  function axPos(m) { return (Math.log10(m) - Math.log10(AX_MIN)) / (Math.log10(AX_MAX) - Math.log10(AX_MIN)) * 100; }

  function initSpecimens() {
    var grid = $('#specGrid'), axis = $('#specAxis'), note = $('#specNote');
    if (!grid) return;

    // log-correct tick positions
    var ticks = $('.axis-ticks');
    if (ticks) {
      ticks.innerHTML = '';
      ticks.style.position = 'relative'; ticks.style.height = '16px'; ticks.style.display = 'block';
      [1, 2, 5, 10, 20, 50].forEach(function (v, i, arr) {
        var s = document.createElement('span');
        s.textContent = v + (i === 0 || i === arr.length - 1 ? ' mg' : '');
        s.style.position = 'absolute'; s.style.left = axPos(v) + '%';
        s.style.transform = i === 0 ? 'none' : (i === arr.length - 1 ? 'translateX(-100%)' : 'translateX(-50%)');
        ticks.appendChild(s);
      });
    }

    var pts = [];
    for (var i = 0; i < 5; i++) {
      var t = document.createElement('span'); t.className = 'axis-pt t';
      var p = document.createElement('span'); p.className = 'axis-pt p';
      axis.appendChild(t); axis.appendChild(p); pts.push([t, p]);
    }

    function render(key) {
      var list = SPECIMENS[key];
      grid.innerHTML = list.map(function (s, i) {
        var err = (s.p - s.m) / s.m * 100;
        var errTxt = (err > 0 ? '+' : err < 0 ? '−' : '±') + Math.abs(err).toFixed(1) + '%';
        return '<figure class="spec" style="animation-delay:' + (i * 80) + 'ms; margin:0" data-i="' + i + '">' +
          '<div class="spec-img"><img src="assets/crops/' + s.f + '" alt="' + (key === 'id' ? 'MultiCamAnts' : 'Test-B') +
          ' worker, ' + s.m.toFixed(1) + ' mg" width="128" height="128" loading="eager">' +
          '<span class="spec-cls" title="' + CLASS_RANGES[s.cls - 1] + '">C' + s.cls + '</span></div>' +
          '<figcaption><div class="spec-tags">' +
          '<span class="tag true"><small>True</small><b>' + s.m.toFixed(1) + '</b> mg</span>' +
          '<span class="tag pred"><small>WOLO</small><b>' + s.p.toFixed(1) + '</b> mg</span>' +
          '</div><div class="spec-err">' + errTxt + ' · ' + CLASS_RANGES[s.cls - 1] + '</div></figcaption></figure>';
      }).join('');
      list.forEach(function (s, i) {
        pts[i][0].style.left = axPos(s.m) + '%'; pts[i][0].title = 'True ' + s.m.toFixed(1) + ' mg';
        pts[i][1].style.left = axPos(s.p) + '%'; pts[i][1].title = 'WOLO ' + s.p.toFixed(1) + ' mg';
      });
      if (note) note.innerHTML = SPEC_NOTES[key];
      $$('.spec', grid).forEach(function (card) {
        var i = +card.getAttribute('data-i');
        card.addEventListener('mouseenter', function () { pts[i].forEach(function (e) { e.style.transform = 'scale(1.5)'; }); });
        card.addEventListener('mouseleave', function () { pts[i].forEach(function (e) { e.style.transform = ''; }); });
      });
    }

    var btns = $$('[data-spec]');
    btns.forEach(function (b) {
      b.addEventListener('click', function () {
        btns.forEach(function (o) { o.setAttribute('aria-pressed', o === b ? 'true' : 'false'); });
        render(b.getAttribute('data-spec'));
      });
    });
    render('id');
  }

  /* ----------------------------------------------------------------------
     BENCHMARK EXPLORER
     ---------------------------------------------------------------------- */
  var DEX_MAX = 0.30;

  function dexBar(v, lo, hi, color) {
    if (v == null) return '<span class="muted">—</span>';
    var w = Math.min(v / DEX_MAX, 1) * 100;
    var wh = '';
    if (lo != null && hi != null) {
      var l = Math.max(lo, 0) / DEX_MAX * 100, r = Math.min(hi / DEX_MAX, 1) * 100;
      wh = '<span class="ebar-whisk" style="left:' + l + '%; width:' + Math.max(r - l, 0.6) + '%"></span>';
    }
    return '<div class="ebar" style="--c:' + color + '"><span class="ebar-track"></span><span class="ebar-fill" style="width:' + w + '%"></span>' + wh + '</div>';
  }
  function pctBar(v, sd, color) {
    if (v == null) return '<span class="muted">—</span>';
    var wh = sd != null ? '<span class="ebar-whisk" style="left:' + (v - sd) + '%; width:' + (2 * sd) + '%"></span>' : '';
    return '<div class="ebar" style="--c:' + color + '"><span class="ebar-track"></span><span class="ebar-fill" style="width:' + v + '%"></span>' + wh + '</div>';
  }
  function famColor(r) { return r.human ? '#D1493B' : (FAMILIES[r.family] || {}).color || '#2A6F97'; }

  // Column factory. dir: 'min' (lower is better), 'max', 'abs' (closest to 0), null (no highlight)
  function C(key, label, sub, get, fmt, dir, opts) {
    opts = opts || {};
    return { key: key, label: label, sub: sub, get: get, fmt: fmt, dir: dir, bar: opts.bar, sortable: opts.sortable !== false, ci: opts.ci, tip: opts.tip };
  }
  var TIPS = {
    dex: 'log₁₀MAE in decades (dex): base-10 log Mean Absolute Error. Convert via 10^dex: 0.060 dex ≈ ±15% (1.15×). Lower is better.',
    mape: 'MAPE (Mean Absolute Percentage Error): average relative percentage error across ants. Lower is better.',
    r2: 'R² on log₁₀ mass: fraction of body-mass variance explained across the 0.4–59 mg range (1.00 = analytical balance). Higher is better.',
    icc: 'ICC (Intraclass Correlation Coefficient): frame-to-frame repeatability of predictions within the same walking ant (1.00 = perfectly steady). Higher is better.',
    acc: '5-class ACC: exact match to E.O. Wilson’s 5 log-spaced worker caste mass bins. Higher is better.',
    sd: 'Cross-fold SD (Standard Deviation in dex): spread across the 5 independently trained model folds. Lower means more reliable transfer.',
    bio: 'Colony biomass error (%): relative difference between predicted and weighed total foraging biomass across all n = 153 arena foragers. Closer to 0% is better.',
    w1: 'W₁ (Wasserstein-1 distance in dex): average shift between predicted and ground-truth colony size–frequency distributions. Lower is better.'
  };
  var dex = function (v) { return fx(v, 3); };
  var pct = function (v) { return v == null ? null : fx(v, 1) + '%'; };
  var r2 = function (v) { return fx(v, 3); };
  var signedPct = function (v) { return v == null ? null : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(1) + '%'; };

  function tbOf(r, loeo) { return r.ctrl ? null : (loeo ? r.loeo_tb : r.id_tb); }

  var VIEWS = {
    all: {
      note: 'Headline overview across unseen ants (ID), unseen backgrounds (LOEO), and a dense top-down lab foraging arena (<em>Test-B</em>). Note the badges: our top foraging-arena model (<strong>ConvNeXt-D3 photo_gray</strong> — trained with lighting, white-balance, 15% greyscale &amp; mild blur jitter — 13.9% MAPE / 0.060 dex) uses <strong>Real only</strong>; <strong>ConvNeXt-D3 (+synth)</strong> mixes 35% <em>replicAnt</em> renders under standard augmentation.',
      ctrl: true, defaultSort: 'id', defaultDir: 1,
      cols: [
        C('params', 'Params', '', function (r) { return parseFloat(r.params); }, function (v, r) { return r.params; }, null, { tip: 'Trainable model parameters (millions).' }),
        C('id', 'Unseen ID', 'log₁₀MAE [dex]', function (r) { return r.id.mae; }, dex, 'min', { ci: function (r) { return r.id.ci; }, tip: 'In-distribution (unseen ants, known substrates) — ' + TIPS.dex }),
        C('idbar', 'Unseen ID · 95% CI', '0 → 0.30 dex', function (r) { return r.id.mae; }, null, null, { bar: function (r) { return dexBar(r.id.mae, r.id.ci && r.id.ci[0], r.id.ci && r.id.ci[1], famColor(r)); }, tip: '95% bootstrap confidence interval of Unseen ID log₁₀MAE (dex).' }),
        C('loeo', 'Unseen LOEO', 'log₁₀MAE [dex]', function (r) { return r.loeo.mae; }, dex, 'min', { tip: 'Leave-One-Environment-Out (unseen background substrate) — ' + TIPS.dex }),
        C('tb', 'Test-B', 'ensemble [dex]', function (r) { return r.ctrl ? r.tb.mae : r.id_tb.ens; }, dex, 'min', { tip: 'Zero-shot dense lab foraging arena (Test-B) 5-fold ensemble — ' + TIPS.dex }),
        C('tbmape', 'Test-B', 'MAPE', function (r) { return r.ctrl ? r.tb.mape : r.id_tb.ens_mape; }, pct, 'min', { tip: 'Zero-shot dense foraging arena (Test-B) — ' + TIPS.mape }),
        C('tbacc', 'Test-B', '5-class ACC', function (r) { return r.ctrl ? null : r.id_tb.ens_acc5; }, pct, 'max', { tip: 'Zero-shot dense foraging arena (Test-B) — ' + TIPS.acc })
      ],
      foot: 'Primary models report full 5-fold pooled metrics. Italic rows tagged <span class="f0">f0</span> are Fold-0 reference controls: a single ID fold, LOEO on <em>dry leaves</em>, and a single-model <em>Test-B</em> value. ★ marks the best primary model per column.'
    },
    inrig: {
      note: 'In-rig generalisation to <strong>unseen individuals</strong> (in-distribution ID 5-fold) and <strong>unseen substrates</strong> (leave-one-environment-out, LOEO). Pooled out-of-fold over all n = 100 workers, ant-median, with 95% bootstrap confidence intervals (CIs) and within-ant frame repeatability (ICC).',
      ctrl: true, defaultSort: 'id', defaultDir: 1,
      cols: [
        C('idbar', 'Unseen ID', 'log₁₀MAE · 95% CI', function (r) { return r.id.mae; }, null, null, { bar: function (r) { return dexBar(r.id.mae, r.id.ci && r.id.ci[0], r.id.ci && r.id.ci[1], famColor(r)); }, tip: 'Unseen ID 95% bootstrap CI — ' + TIPS.dex }),
        C('id', 'ID', 'log₁₀MAE [dex]', function (r) { return r.id.mae; }, dex, 'min', { ci: function (r) { return r.id.ci; }, tip: TIPS.dex }),
        C('idmape', 'ID', 'MAPE', function (r) { return r.id.mape; }, pct, 'min', { tip: TIPS.mape }),
        C('idr2', 'ID', 'R²log₁₀', function (r) { return r.id.r2; }, r2, 'max', { tip: TIPS.r2 }),
        C('idicc', 'ID', 'ICC log₁₀', function (r) { return r.ctrl ? null : r.id.icc; }, r2, 'max', { tip: TIPS.icc }),
        C('loeobar', 'Unseen LOEO', 'log₁₀MAE · 95% CI', function (r) { return r.loeo.mae; }, null, null, { bar: function (r) { return dexBar(r.loeo.mae, r.loeo.ci && r.loeo.ci[0], r.loeo.ci && r.loeo.ci[1], famColor(r)); }, tip: 'Unseen substrate (LOEO) 95% bootstrap CI — ' + TIPS.dex }),
        C('loeo', 'LOEO', 'log₁₀MAE [dex]', function (r) { return r.loeo.mae; }, dex, 'min', { ci: function (r) { return r.loeo.ci; }, tip: TIPS.dex }),
        C('loeomape', 'LOEO', 'MAPE', function (r) { return r.loeo.mape; }, pct, 'min', { tip: TIPS.mape }),
        C('loeor2', 'LOEO', 'R²log₁₀', function (r) { return r.loeo.r2; }, r2, 'max', { tip: TIPS.r2 })
      ],
      foot: 'ICC = Shrout–Fleiss intraclass correlation of per-frame log<sub>10</sub> predictions within each worker (5-fold mean). The Scratch-CNN degrades sharply on unseen substrates, and replacing its flatten bottleneck with global average pooling (Scratch-CNN (GAP)) raises unseen-ID error 2.6×.'
    },
    ood: {
      note: '<strong>Zero-shot transfer</strong> to a dense top-down laboratory foraging arena (<em>Test-B</em>, n = 153; unseen colony, camera and scene). Per-fold mean ± SD shows how stable transfer is; the 5-fold ensemble shows deployment accuracy.',
      ctrl: true, trainToggle: true, defaultSort: 'ens', defaultDir: 1,
      cols: [
        C('bar', 'Per-fold', 'mean ± SD · 0 → 0.30 dex', function (r) { var t = tbOf(r, state.loeo); return t ? t.mean : r.tb.mae; }, null, null,
          { bar: function (r) { var t = tbOf(r, state.loeo); return t ? dexBar(t.mean, t.mean - t.sd, t.mean + t.sd, famColor(r)) : dexBar(r.tb.mae, null, null, famColor(r)); }, tip: 'Per-fold mean ± standard deviation (dex) on Test-B.' }),
        C('mean', 'Per-fold', 'mean [dex]', function (r) { var t = tbOf(r, state.loeo); return t ? t.mean : r.tb.mae; }, dex, 'min', { tip: 'Mean single-fold Test-B error — ' + TIPS.dex }),
        C('sd', 'Cross-fold', 'SD [dex]', function (r) { var t = tbOf(r, state.loeo); return t ? t.sd : null; }, dex, 'min', { tip: TIPS.sd }),
        C('ens', 'Ensemble', 'log₁₀MAE [dex]', function (r) { var t = tbOf(r, state.loeo); return t ? t.ens : null; }, dex, 'min', { tip: '5-fold ensemble Test-B error — ' + TIPS.dex }),
        C('mape', 'Ensemble', 'MAPE', function (r) { var t = tbOf(r, state.loeo); return t ? t.ens_mape : r.tb.mape; }, pct, 'min', { tip: TIPS.mape }),
        C('r2', 'Ensemble', 'R²log₁₀', function (r) { var t = tbOf(r, state.loeo); return t ? t.ens_r2 : r.tb.r2; }, r2, 'max', { tip: TIPS.r2 }),
        C('acc', 'Ensemble', '5-class ACC', function (r) { var t = tbOf(r, state.loeo); return t ? t.ens_acc5 : null; }, pct, 'max', { tip: TIPS.acc }),
        C('bio', 'Colony', 'biomass error', function (r) { var t = tbOf(r, state.loeo); return t ? t.biomass : null; }, signedPct, 'abs', { tip: TIPS.bio }),
        C('w1', 'Colony', 'W₁ [dex]', function (r) { var t = tbOf(r, state.loeo); return t ? t.w1 : null; }, dex, 'min', { tip: TIPS.w1 })
      ],
      foot: 'With full real multi-substrate training (ID folds), real-only ConvNeXt-D3 (<span class="mono">photo_gray</span>) leads at 0.060 dex (≈ ±15% fold error; 13.9% MAPE, 6.7% median error, −3.9% colony biomass, W<sub>1</sub> = 0.032 dex, KS p = 0.64). Toggle <strong>Show LOEO-trained ensembles</strong> above to see where synthetic data shine: when a training substrate is missing, <strong>ConvNeXt-D3 (+synth)</strong> beats every other LOEO model in the dense foraging arena (0.065 dex, 14.4% MAPE, −6.9% biomass, p = 0.033).'
    },
    human: {
      note: 'Every value here is from a <strong>strict single frame</strong>, because human participants saw only one image per trial. The survey mix weights unseen ID, <em>Test-B</em> and <em>Test-A</em> equally, matching the 30-image survey.',
      ctrl: false, humans: true, defaultSort: 'mix', defaultDir: -1,
      cols: [
        C('mixbar', 'Survey-mix ACC', '0 → 100%', function (r) { return r.human ? r.acc : r.single.mix; }, null, null,
          { bar: function (r) { return r.human ? pctBar(r.acc, r.acc_sd, famColor(r)) : pctBar(r.single.mix, null, famColor(r)); }, tip: 'Single-frame 5-class caste accuracy across the 30-image human survey mix.' }),
        C('mix', 'Survey mix', '5-class ACC', function (r) { return r.human ? r.acc : r.single.mix; }, pct, 'max', { tip: TIPS.acc }),
        C('mmape', 'Survey mix', 'MAPE', function (r) { return r.human ? r.mape : r.single.mape_mix; }, pct, 'min', { tip: TIPS.mape }),
        C('sid', 'Unseen ID', '1-frame ACC', function (r) { return r.human ? null : r.single.id; }, pct, 'max', { tip: 'Single-frame 5-class accuracy on MultiCamAnts unseen individuals.' }),
        C('stb', 'Test-B', '1-frame ACC', function (r) { return r.human ? null : r.single.tb; }, pct, 'max', { tip: 'Single-frame 5-class accuracy in the dense foraging arena (Test-B).' }),
        C('sta', 'Test-A', '1-frame ACC', function (r) { return r.human ? null : r.single.ta; }, pct, 'max', { tip: 'Single-frame 5-class accuracy on monochrome Petri-dish imagery (Test-A).' })
      ],
      foot: '5-class edges [0, 2.15, 4.70, 10.25, 24.40, ∞) mg are exactly those used in the human survey. Human rows show survey totals; the whisker on “All humans” is ± 1 SD across participants. On a single raw frame, ConvNeXt-D3 (<span class="mono">photo_gray</span>) scores +20.1 pp above experts and +25.6 pp above all humans.'
    }
  };

  var state = { view: 'all', sort: null, dir: 1, fam: {}, ctrl: true, loeo: false };
  Object.keys(FAMILIES).forEach(function (k) { state.fam[k] = true; });

  function rowsFor(view) {
    var v = VIEWS[view], rows = MODELS.slice();
    if (v.ctrl && state.ctrl) rows = rows.concat(CONTROLS);
    rows = rows.filter(function (r) { return state.fam[r.family]; });
    if (v.humans) rows = rows.concat(HUMANS);
    return rows;
  }

  function renderBench() {
    var v = VIEWS[state.view], table = $('#benchTable');
    var thead = $('thead', table), tbody = $('tbody', table);
    var rows = rowsFor(state.view);
    var sortCol = v.cols.filter(function (c) { return c.key === state.sort; })[0] || null;

    if (sortCol) {
      rows.sort(function (a, b) {
        var x = sortCol.get(a), y = sortCol.get(b);
        if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
        if (sortCol.dir === 'abs') { x = Math.abs(x); y = Math.abs(y); }
        return (x - y) * state.dir;
      });
    } else if (state.sort === 'name') {
      rows.sort(function (a, b) { return a.name.localeCompare(b.name) * state.dir; });
    }

    // best value per column (primary models only)
    var best = {};
    v.cols.forEach(function (c) {
      if (!c.dir) return;
      var cand = rows.filter(function (r) { return !r.ctrl && !r.human; }).map(c.get).filter(function (x) { return x != null; });
      if (!cand.length) return;
      best[c.key] = c.dir === 'min' ? Math.min.apply(null, cand) : c.dir === 'max' ? Math.max.apply(null, cand)
        : cand.reduce(function (p, q) { return Math.abs(q) < Math.abs(p) ? q : p; });
    });

    function th(key, label, sub, sortable, tip) {
      var aria = state.sort === key ? (state.dir === 1 ? 'ascending' : 'descending') : 'none';
      var arr = state.sort === key ? (state.dir === 1 ? '▲' : '▼') : '↕';
      var tAttr = tip ? ' title="' + esc(tip) + '"' : '';
      return '<th scope="col"' + (sortable ? ' class="sortable" tabindex="0" data-sort="' + key + '" aria-sort="' + aria + '"' : '') + tAttr + '>' +
        esc(label) + (sortable ? '<span class="arr" aria-hidden="true">' + arr + '</span>' : '') + (sub ? '<span class="h-sub">' + sub + '</span>' : '') + '</th>';
    }
    var h = '<tr>' + th('name', 'Model', 'backbone · pretraining', true, 'Backbone architecture, pretraining recipe, and training data tag (Real only vs. Real+synth).');
    v.cols.forEach(function (c) {
      var tAttr = c.tip ? ' title="' + esc(c.tip) + '"' : '';
      if (c.bar) {
        h += '<th scope="col" class="bar-cell' + (c.sortable ? ' sortable" tabindex="0" data-sort="' + c.key + '" aria-sort="' + (state.sort === c.key ? (state.dir === 1 ? 'ascending' : 'descending') : 'none') + '"' : '"') + tAttr + '>' +
          esc(c.label) + '<span class="arr" aria-hidden="true">' + (state.sort === c.key ? (state.dir === 1 ? '▲' : '▼') : '↕') + '</span>' +
          '<span class="ebar-scale"><span>0</span><span>' + (c.sub || '') + '</span></span></th>';
      } else h += th(c.key, c.label, c.sub, c.sortable, c.tip);
    });
    thead.innerHTML = h + '</tr>';

    tbody.innerHTML = rows.map(function (r) {
      var cls = r.ctrl ? 'is-ctrl' : r.human ? 'is-human' : '';
      var tag = (r.ctrl ? ' <span class="f0">f0</span>' : '') + (r.data === 'synth' ? ' <span class="data-tag synth">Real+synth</span>' : r.data === 'real' ? ' <span class="data-tag real">Real only</span>' : '');
      var out = '<tr class="' + cls + '"><td><span class="m-name"><span class="sw" style="background:' + famColor(r) + '"></span>' + esc(r.name) + tag + '</span>' +
        '<span class="m-desc-cell">' + esc(r.desc) + '</span></td>';
      v.cols.forEach(function (c) {
        if (c.bar) { out += '<td class="bar-cell">' + c.bar(r) + '</td>'; return; }
        var val = c.get(r), txt = c.fmt ? c.fmt(val, r) : val;
        if (txt == null) { out += '<td class="num"><span class="muted">—</span></td>'; return; }
        var isBest = c.dir && best[c.key] != null && val === best[c.key] && !r.ctrl && !r.human;
        var ci = c.ci && c.ci(r) ? '<span class="ci">[' + fx(c.ci(r)[0], 3) + ', ' + fx(c.ci(r)[1], 3) + ']</span>' : '';
        out += '<td class="num' + (isBest ? ' best' : '') + '">' + txt + ci + '</td>';
      });
      return out + '</tr>';
    }).join('');

    $('#viewNote').innerHTML = v.note + (v.trainToggle ? ' Currently showing <strong>' + (state.loeo ? 'LOEO' : 'ID') + '-trained</strong> folds.' : '');
    $('#benchFoot').innerHTML = v.foot;
    $('#trainToggleWrap').hidden = !v.trainToggle;
    var ctrlBox = $('#showCtrl');
    ctrlBox.disabled = !v.ctrl; ctrlBox.parentNode.style.opacity = v.ctrl ? '' : '.45';

    $$('th.sortable', thead).forEach(function (el) {
      function go() {
        var k = el.getAttribute('data-sort');
        if (state.sort === k) state.dir = -state.dir;
        else {
          state.sort = k;
          var col = v.cols.filter(function (c) { return c.key === k; })[0];
          state.dir = col && col.dir === 'max' ? -1 : 1;
          if (k === 'idbar' || k === 'loeobar' || k === 'bar') state.dir = 1;
          if (k === 'mixbar') state.dir = -1;
        }
        renderBench();
        var again = $('th[data-sort="' + k + '"]', thead); if (again) again.focus();
      }
      el.addEventListener('click', go);
      el.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
    });
  }

  function initBench() {
    if (!$('#benchTable')) return;
    var filters = $('#benchFilters');
    Object.keys(FAMILIES).forEach(function (k) {
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'fchip'; b.setAttribute('aria-pressed', 'true');
      b.innerHTML = '<span class="sw" style="background:' + FAMILIES[k].color + '"></span>' + esc(FAMILIES[k].label);
      b.addEventListener('click', function () {
        var on = Object.keys(state.fam).filter(function (f) { return state.fam[f]; });
        if (state.fam[k] && on.length === 1) { toast('At least one family must stay visible'); return; }
        state.fam[k] = !state.fam[k];
        b.setAttribute('aria-pressed', state.fam[k] ? 'true' : 'false');
        renderBench();
      });
      filters.appendChild(b);
    });

    var tabs = $$('.bench-tabs [data-view]');
    function select(tab) {
      tabs.forEach(function (t) { t.setAttribute('aria-selected', t === tab ? 'true' : 'false'); t.tabIndex = t === tab ? 0 : -1; });
      state.view = tab.getAttribute('data-view');
      state.sort = VIEWS[state.view].defaultSort; state.dir = VIEWS[state.view].defaultDir;
      renderBench();
    }
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { select(t); });
      t.addEventListener('keydown', function (e) {
        var j = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : null;
        if (j == null) return; e.preventDefault();
        var n = tabs[(j + tabs.length) % tabs.length]; n.focus(); select(n);
      });
    });
    $('#showCtrl').addEventListener('change', function (e) { state.ctrl = e.target.checked; renderBench(); });
    $('#trainLoeo').addEventListener('change', function (e) { state.loeo = e.target.checked; renderBench(); });

    state.sort = VIEWS.all.defaultSort; state.dir = VIEWS.all.defaultDir;
    renderBench();
  }

  /* ----------------------------------------------------------------------
     HUMAN PARITY BARS
     ---------------------------------------------------------------------- */
  function initParity() {
    var accEl = $('#parityAcc'), mapeEl = $('#parityMape');
    if (!accEl) return;
    var hero = MODELS.filter(function (m) { return m.hero; })[0];
    var acc = [
      { l: 'All humans', s: 'n = 14', v: HUMANS[0].acc, c: 'human' },
      { l: 'Experts', s: 'n = 5', v: HUMANS[1].acc, c: 'human' },
      { l: 'Non-experts', s: 'n = 9', v: HUMANS[2].acc, c: 'human' },
      { l: 'WOLO · 1 frame', s: 'survey mix', v: hero.single.mix, c: 'wolo' },
      { l: 'WOLO · 1 frame', s: 'OOD Test-B', v: hero.single.tb, c: 'wolo' },
      { l: 'WOLO · track median', s: 'OOD Test-B ensemble', v: hero.id_tb.ens_acc5, c: 'wolo2' }
    ];
    var mape = [
      { l: 'All humans', s: 'n = 14', v: HUMANS[0].mape, c: 'human' },
      { l: 'Experts', s: 'n = 5', v: HUMANS[1].mape, c: 'human' },
      { l: 'Non-experts', s: 'n = 9', v: HUMANS[2].mape, c: 'human' },
      { l: 'WOLO · 1 frame', s: 'survey mix', v: hero.single.mape_mix, c: 'wolo' },
      { l: 'WOLO · track median', s: 'OOD Test-B ensemble', v: hero.id_tb.ens_mape, c: 'wolo2' }
    ];
    function bars(el, list, max) {
      list.forEach(function (d) {
        var row = document.createElement('div'); row.className = 'hbar';
        row.innerHTML = '<span class="hb-l">' + esc(d.l) + '<small>' + esc(d.s) + '</small></span>' +
          '<span class="hb-t"><span class="hb-f ' + d.c + '" data-w="' + (d.v / max * 100) + '"></span></span>' +
          '<span class="hb-v">' + d.v.toFixed(1) + '%</span>';
        el.appendChild(row);
      });
    }
    bars(accEl, acc, 100); bars(mapeEl, mape, 130);
    var fills = $$('.hb-f', $('#humans'));
    function grow() { fills.forEach(function (f) { f.style.width = f.getAttribute('data-w') + '%'; }); }
    if (!('IntersectionObserver' in window) || reduceMotion) { grow(); return; }
    var io = new IntersectionObserver(function (en) { if (en[0].isIntersecting) { grow(); io.disconnect(); } }, { threshold: 0.25 });
    io.observe($('#humans'));
  }

  /* ----------------------------------------------------------------------
     LIGHTBOX
     ---------------------------------------------------------------------- */
  function initLightbox() {
    var lb = $('#lightbox'); if (!lb) return;
    var thumbs = $$('.fig-thumb[data-fig]');
    var figs = thumbs.map(function (b) {
      var card = b.closest('.fig-card'), img = $('img', b);
      return { src: img.getAttribute('src'), alt: img.getAttribute('alt'),
        num: $('.fig-num', card).textContent, title: $('h3', card).innerHTML, desc: $('p', card).innerHTML };
    });
    var idx = 0, lastFocus = null;
    var img = $('#lbImg'), wrap = $('#lbWrap');

    function show(i) {
      idx = (i + figs.length) % figs.length;
      var f = figs[idx];
      wrap.classList.remove('zoomed');
      img.src = f.src; img.alt = f.alt;
      $('#lbTitle').innerHTML = f.title; $('#lbDesc').innerHTML = f.desc;
      $('#lbCount').textContent = f.num + ' · ' + (idx + 1) + ' / ' + figs.length;
      $('#lbOpen').href = f.src;
    }
    function open(i) {
      lastFocus = document.activeElement;
      show(i); lb.classList.add('is-open'); lb.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden'; $('#lbClose').focus();
    }
    function close() {
      lb.classList.remove('is-open'); lb.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = ''; if (lastFocus) lastFocus.focus();
    }
    thumbs.forEach(function (b) { b.addEventListener('click', function () { open(+b.getAttribute('data-fig')); }); });
    $('#lbClose').addEventListener('click', close);
    $('#lbPrev').addEventListener('click', function () { show(idx - 1); });
    $('#lbNext').addEventListener('click', function () { show(idx + 1); });
    img.addEventListener('click', function (e) { e.stopPropagation(); wrap.classList.toggle('zoomed'); });
    lb.addEventListener('click', function (e) { if (e.target === lb || e.target === wrap) close(); });
    document.addEventListener('keydown', function (e) {
      if (!lb.classList.contains('is-open')) return;
      if (e.key === 'Escape') { e.preventDefault(); close(); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); show(idx - 1); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); show(idx + 1); }
      else if (e.key === 'Tab') {
        var f = $$('button, a[href]', lb).filter(function (el) { return el.offsetParent !== null; });
        if (!f.length) return;
        var first = f[0], last = f[f.length - 1];
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
      }
    });
  }

  /* ----------------------------------------------------------------------
     QUICKSTART TABS + COPY BUTTONS
     ---------------------------------------------------------------------- */
  function initQuickstart() {
    var tabs = $$('#quickstart .code-tabs [role="tab"]');
    var lang = $('#qsLang');
    function select(t) {
      tabs.forEach(function (o) {
        var on = o === t;
        o.setAttribute('aria-selected', on ? 'true' : 'false'); o.tabIndex = on ? 0 : -1;
        var p = document.getElementById(o.getAttribute('aria-controls'));
        if (p) { p.hidden = !on; if (on && lang) lang.textContent = p.getAttribute('data-lang') || ''; }
      });
    }
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { select(t); });
      t.addEventListener('keydown', function (e) {
        var j = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : null;
        if (j == null) return; e.preventDefault();
        var n = tabs[(j + tabs.length) % tabs.length]; n.focus(); select(n);
      });
    });

    $$('.copy-btn[data-copy]').forEach(function (btn) {
      var label = $('span', btn), orig = label ? label.textContent : 'Copy';
      btn.addEventListener('click', function () {
        var panel = document.getElementById(btn.getAttribute('data-copy'));
        var code = panel && $('pre', panel); if (!code) return;
        var text = code.textContent.replace(/\s+$/, '') + '\n';
        copyText(text).then(function () {
          btn.classList.add('ok'); if (label) label.textContent = 'Copied!';
          toast(btn.id === 'copyBib' ? 'BibTeX copied to clipboard' : 'Copied to clipboard');
          setTimeout(function () { btn.classList.remove('ok'); if (label) label.textContent = orig; }, 1800);
        }, function () { toast('Copy failed: please select the text manually'); });
      });
    });
  }

  /* ----------------------------------------------------------------------
     BOOT
     ---------------------------------------------------------------------- */
  function boot() {
    initTheme(); initNav(); initSpecimens(); initBench(); initParity(); initLightbox(); initQuickstart(); initReveal();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
