'use strict';

const $ = id => document.getElementById(id);
const byId = id => document.getElementById(id);
const all = (sel, root = document) => [...root.querySelectorAll(sel)];
const readOnly = Boolean(window.EMBODIQ_DEMO?.read_only);

let viewer;
const themeSelect = $('theme-select');
function applyTheme(theme) {
  themeSelect.value = theme;
  if (!themeSelect.value) themeSelect.value = 'blueprint';
  document.documentElement.dataset.theme = themeSelect.value;
  viewer?.syncTheme();
}

// Storage may be disabled in a private window or a file:// demo.
try { applyTheme(localStorage.getItem('embodiq_theme')); }
catch { applyTheme('blueprint'); }
themeSelect.onchange = () => {
  applyTheme(themeSelect.value);
  try { localStorage.setItem('embodiq_theme', themeSelect.value); } catch { /* Session only. */ }
};
window.addEventListener('storage', e => {
  if (e.key === 'embodiq_theme' || e.key === null) applyTheme(e.newValue);
});

const esc = value => String(value ?? '-').replaceAll('&', '&amp;').replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');
const num = (n, digits = 1) => Number.isFinite(n)
  ? n.toLocaleString('en-US', {minimumFractionDigits: digits, maximumFractionDigits: digits})
  : '-';
const pct = (v, digits = 1) => Number.isFinite(v) ? `${num(v * 100, digits)}%` : '-';
const signedPp = (v, digits = 1) => {
  if (!Number.isFinite(v)) return '-';
  const pts = v * 100;
  return `${pts > 0 ? '+' : ''}${num(pts, digits)}`;
};
const empty = msg => `<p class="empty">${esc(msg)}</p>`;
const unique = list => [...new Set(list)];

const METHOD_NAMES = {
  fp16:'FP16', fp_fp:'FP16', bf16:'BF16', rtn:'RTN', rtn_uniform:'RTN',
  rtn_mixed:'RTN-Mixed', rtn_fine_5pct:'RTN-Mixed', rtn_isolated_5pct:'RTN-Mixed · 单层孤立',
  gptq:'GPTQ', gptq_512:'GPTQ', awq:'AWQ', awq_512:'AWQ', fp8:'FP8',
  smoothquant:'SmoothQuant', smoothquant_guarded_512:'SmoothQuant',
  quantvla:'QuantVLA', qvla:'QVLA', eaqvla:'EaqVLA', quarot:'QuaRot', nf4:'NF4', hqq:'HQQ',
  smoothquant_fine_5pct:'SmoothQuant · 交互 5%',
  rtn_tinygemm:'RTN · TinyGEMM', rtn_triton:'RTN · Triton',
  smoothquant_int8:'SmoothQuant', fp8_e4m3fn:'FP8'
};

const CATEGORY_LABELS = {
  baseline:'全精度基线', vla_native:'具身专用 (VLA)', llm_ptq:'通用 PTQ', industrial:'工业基线', custom:'自定义'
};

function categoryBadge(row) {
  return row.method_category === 'vla_native'
    ? '<span class="vla-badge" title="具身专用量化方案" aria-label="具身专用">VLA</span>' : '';
}

const TIER_LABELS = {
  datacenter_ref: '数据中心参考显卡（非端侧芯片）',
  edge: '端侧边缘计算芯片',
  unknown: '未标注硬件级别'
};

const PHASE_LABELS = {
  complete: '已完成',
  running: '评测运行中',
  starting: '正在启动',
  planned: '排队等待',
  stopped: '已停止',
  failed: '运行失败',
  interrupted: '连接中断',
  waiting_for_gpu: '等待空闲显卡',
  blocked: '资源受阻'
};

const SCENE_LABELS = {
  long_fp: 'LIBERO-Long 闭环采样帧',
  liberoplus_fp: 'LIBERO-Plus 扰动闭环采样帧',
  openvla_long_fp: 'OpenVLA-7B 闭环采样帧',
  fp_rollout_12steps: '闭环 12 步连续推理采样',
  calibration: '离线校准集',
  heldout: '独立验证集'
};

function prettyMethod(id, fallback) {
  return METHOD_NAMES[id] || fallback || id?.replaceAll('_', ' ') || '—';
}

function shortMethod(row) {
  return prettyMethod(row?.method_id, row?.short_label || row?.method_label);
}

function prettyScene(id) {
  if (!id) return '默认采样场景';
  if (SCENE_LABELS[id]) return SCENE_LABELS[id];
  const m = id.match(/rollout_(\d+)steps/);
  return m ? `闭环 ${m[1]} 步采样` : id;
}

function shortLayer(name) {
  return String(name || '')
    .replace(/^(?:model\.)?language_model\.model\.layers\.(\d+)\.(?:self_attn|mlp)\./, 'L$1.')
    .replace(/^model\.layers\.(\d+)\.(?:self_attn|mlp)\./, 'L$1.')
    .replace(/^vision_backbone\.featurizer\.blocks\.(\d+)\./, 'V$1.')
    .replace(/_proj$/, '');
}

/* Statistical and pairing helpers */
function binomCdf(k, n, p) {
  if (p <= 0) return 1;
  if (p >= 1) return k >= n ? 1 : 0;
  const lp = Math.log(p), lq = Math.log(1 - p);
  let logChoose = 0, total = 0;
  for (let i = 0; i <= k; i++) {
    total += Math.exp(logChoose + i * lp + (n - i) * lq);
    logChoose += Math.log((n-i)/(i+1));
  }
  return Math.min(1, total);
}

function clopperPearsonUcb95(k, n) {
  if (!(n > 0)) return null;
  if (k >= n) return 1;
  if (k <= 0) return +(1 - Math.pow(0.05, 1 / n)).toFixed(4);
  let lo = k / n, hi = 1;
  for (let i = 0; i < 50; i++) {
    const mid = 0.5 * (lo + hi);
    if (binomCdf(k, n, mid) > 0.05) lo = mid;
    else hi = mid;
  }
  return +hi.toFixed(4);
}

function exactMcnemarP(n10, n01) {
  const d = n10 + n01;
  if (d <= 0) return 1;
  return Math.min(1, 2 * binomCdf(Math.min(n10, n01), d, 0.5));
}

function pairedDeltaCi95(n10, n01, n) {
  if (!(n > 0)) return null;
  const delta = (n01 - n10) / n;
  const v = Math.max(0, ((n01 + n10) - Math.pow(n01 - n10, 2) / n)) / (n * n);
  const half = 1.959963984540054 * Math.sqrt(v);
  return [Math.max(-1, delta - half), Math.min(1, delta + half)];
}

function evaluateGate(row, limit) {
  if (row.is_baseline) return {status: 'baseline', label: '全精度基线', icon: '·', tone: '', tip: '原版全精度对照基线'};
  const p = row.paired;
  if (!p || row.provenance?.validation_status === 'INVALID' || p.gate?.status === 'invalid') {
    return {status: 'invalid', label: '未配对', icon: '!', tone: 'warn', tip: '缺少有效的同初态逐局配对记录'};
  }
  const {n10} = p;
  const nFpOk = (p.n11 ?? 0) + (n10 ?? 0);
  if (n10 == null || nFpOk <= 0) {
    return {
      status:'insufficient', crr:null, ucb:null, nFpOk, label:'基线 0 胜局',
      icon:'?', tone:'warn', tip:'FP16 基线无成功局，无法计算退化率'
    };
  }
  const crr = n10 / nFpOk, failed = crr > limit;
  const ucb = p.gate?.ucb95 ?? clopperPearsonUcb95(n10, nFpOk);
  const limPct = Math.round(limit * 100);
  const status = failed ? 'fail' : 'pass';
  return {
    status, crr, ucb, nFpOk, tone:status, icon:failed ? '✕' : '✓',
    label:failed ? `退化超 ${limPct}%` : '通过',
    tip:`退化 ${n10}/${nFpOk} (${pct(crr,1)})${failed ? '，超出' : ' ≤'} ${limPct}% 上限（95% 单侧上界 ${pct(ucb,1)}）`
  };
}

/* ---------- State & API ---------- */
let caps = null;
let boardData = null;
const reportCache = new Map();
const doctorCache = new Map();
let activeReportId = '';
let riskLimit = 0.05;
let searchTerm = '', matrixMetric = 'sr';
let filterCategory = '';
let filterBits = '';
let filterCalib = '';
let filterMaxVramGib = null;
let filterMaxLatMs = null;
let showCi = false;
let sortField = '';
let sortDir = -1;

let h2hA = 'fp16';
let h2hB = '';
let h2hBucket = 'n10';
let paretoAxis = 'peak_vram';
let fragilitySort = 'drop';
let kernelModelFamily = '';

let integrateMode = 'report';
let activeContractIdx = 0;
let lastScannedModels = [];
let savedRecipePreselect = null;
let createPrefill = null;
let gpuPollTimer = null;
let latestGpuMems = new Map();
let routeRevision = 0;
let reportTimer;

async function api(path, body, signal) {
  const opts = body === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Embodiq-Token': caps?.csrf_token || ''},
    body: JSON.stringify(body)
  };
  const res = await fetch('/api/' + path, {...opts, signal});
  if (res.status === 0) throw new TypeError('网络连接中断');
  if (res.ok) return res.json();
  const data = await res.json().catch(() => ({}));
  throw new Error(data.error || `请求失败 (${res.status})`);
}

function notice(msg = '') {
  const el = $('notice');
  el.textContent = msg;
  el.hidden = !msg;
}

// Check the small report index, fetching a full board only after publication.
function watchReports(rev, reports, redraw) {
  if (readOnly) return;
  clearTimeout(reportTimer);
  async function poll() {
    if (rev !== routeRevision) return;
    try {
      if (document.hidden || !$('create').hidden) return;
      const {reports: latest} = await api('reports');
      if (rev !== routeRevision || JSON.stringify(latest) === JSON.stringify(reports)) return;
      reportCache.clear();
      doctorCache.clear();
      replayIndex = null;
      await redraw(latest);
      reports = latest;
    } catch (err) {
      if (rev === routeRevision) notice(err.message);
    } finally {
      if (rev === routeRevision) reportTimer = setTimeout(poll, 5000);
    }
  }
  reportTimer = setTimeout(poll, 5000);
}

async function getReportDetail(reportId, signal) {
  if (!reportId) return null;
  if (reportCache.has(reportId)) return reportCache.get(reportId);
  const rep = await api('reports/' + encodeURIComponent(reportId), undefined, signal);
  reportCache.set(reportId, rep);
  return rep;
}

async function getDoctor(reportId) {
  const key = reportId || '__all__';
  if (doctorCache.has(key)) return doctorCache.get(key);
  const doc = await api('doctor' + (reportId ? '?report=' + encodeURIComponent(reportId) : ''));
  doctorCache.set(key, doc);
  return doc;
}

/* ---------- Exact Client+Server Method-A vs Method-B Pairing ---------- */
function compareMethodsLocal(rep, methodA, methodB) {
  if (!rep || !methodA || !methodB || methodA === methodB) return null;
  const manifest = rep.episodes_manifest || [];
  const outcomes = rep.method_outcomes || {};
  const entries = rep.entries || [];
  const ea = entries.find(e => e.method_id === methodA);
  const eb = entries.find(e => e.method_id === methodB);
  const outA = outcomes[methodA];
  const outB = outcomes[methodB];

  if (!ea || !eb) return null;
  if (manifest.length && Object.keys(outA || {}).length && Object.keys(outB || {}).length) {
    const buckets = {n11: [], n10: [], n01: [], n00: []};
    for (const item of manifest) {
      const ra = outA[item.sample_id], rb = outB[item.sample_id];
      if (!ra || !rb) continue;
      if (ra.ok && rb.ok) buckets.n11.push(item);
      else if (ra.ok && !rb.ok) buckets.n10.push(item);
      else if (!ra.ok && rb.ok) buckets.n01.push(item);
      else buckets.n00.push(item);
    }
    const n11 = buckets.n11.length, n10 = buckets.n10.length, n01 = buckets.n01.length, n00 = buckets.n00.length;
    const n = n11 + n10 + n01 + n00;
    return {
      exact: true,
      a: methodA, b: methodB,
      ea, eb,
      n, n11, n10, n01, n00,
      aOk: n11 + n10,
      bOk: n11 + n01,
      deltaSr: n > 0 ? (n01 - n10) / n : null,
      deltaCi95: pairedDeltaCi95(n10, n01, n),
      pValue: exactMcnemarP(n10, n01),
      buckets
    };
  }

  // Summary-only fallback when one side is FP16 baseline
  if (ea?.is_baseline && eb?.paired) {
    const p = eb.paired;
    return {
      exact: false, a: methodA, b: methodB, ea, eb,
      n: p.n, n11: p.n11, n10: p.n10, n01: p.n01, n00: p.n00,
      aOk: p.n11 + p.n10, bOk: p.n11 + p.n01,
      deltaSr: p.delta_sr, deltaCi95: p.delta_ci95, pValue: p.p_value,
      buckets: {n11: [], n10: [], n01: [], n00: []}
    };
  }
  if (eb?.is_baseline && ea?.paired) {
    const p = ea.paired;
    return {
      exact: false, a: methodA, b: methodB, ea, eb,
      n: p.n, n11: p.n11, n10: p.n01, n01: p.n10, n00: p.n00,
      aOk: p.n11 + p.n01, bOk: p.n11 + p.n10,
      deltaSr: p.delta_sr != null ? -p.delta_sr : null,
      deltaCi95: p.delta_ci95 ? [-p.delta_ci95[1], -p.delta_ci95[0]] : null,
      pValue: p.p_value,
      buckets: {n11: [], n10: [], n01: [], n00: []}
    };
  }
  return null;
}

function precisionLattice(host) {
  const loader = $('precision-lattice').content.firstElementChild.cloneNode(true);
  host.querySelector('.lattice-loader, .empty')?.remove();
  host.append(loader);
  return loader;
}

function replayProgress(stage) {
  const loader = precisionLattice(stage);
  loader.insertAdjacentHTML('beforeend', `<div class="load-steps">
    <span>场景描述</span> → <span>几何模型</span> → <span>材质纹理</span> → <span>闭环轨迹</span> · <b>0%</b>
    </div><progress max="100" value="0" aria-label="三维回放加载进度"></progress>`);
  const steps = all('span',loader), bar = loader.querySelector('progress'), label = loader.querySelector('b');
  function update(percent) {
    bar.value = percent;
    label.textContent = percent + '%';
    steps.forEach((step,i) => step.classList.toggle('current', i === Math.floor(percent / 25)));
  }
  update(0);
  return update;
}

/* MuJoCo pose replay. The two routes share one WebGL context and three cached worlds. */
const FEATURED_REPORT = 'closed_loop_vla_adapter_long_n100_v1';
const FPS = 20;
const replayFiles = new Map();
const offlineVideos = location.protocol === 'file:' && window.EMBODIQ_DEMO?.video_replays;
let replayIndex;
function recordedReports() {
  if (readOnly) return Promise.resolve([]);
  return replayIndex ??= api('replays').then(data => data.replays || []).catch(err => {
    replayIndex = null;
    throw err;
  });
}

async function reportReplayFile(reportId, name, signal) {
  if (reportId === FEATURED_REPORT) return replayFile(name).catch(() => null);
  if (readOnly || !/^[A-Za-z0-9_-]{1,100}$/.test(reportId) || !/^[A-Za-z0-9_.-]+\.json$/.test(name)) return null;
  const res = await fetch(`/replays/${encodeURIComponent(reportId)}/${encodeURIComponent(name)}`, {signal});
  return res.ok ? res.json() : null;
}

function replayFile(name) {
  if (offlineVideos?.[name]) return Promise.resolve(offlineVideos[name]);
  if (!replayFiles.has(name)) {
    const request = fetch('./replays3d/' + name).then(res => {
      if (!res.ok) throw new Error(`无法读取 ${name}`);
      return name.endsWith('.bin') ? res.arrayBuffer() : res.json();
    });
    replayFiles.set(name, request);
    request.catch(() => replayFiles.delete(name));
  }
  return replayFiles.get(name);
}

// [label, polar, azimuth, radius]. The free view sits ~12% closer; any closer clips the raised elbow.
const cameras = {
  orbit: ['自由视角', 1.02, .72, 1.3], front: ['正视', 1.24, Math.PI / 2, 1.48],
  side: ['侧视', 1.24, 0, 1.48], top: ['俯视', .001, 0, 1.48]
};
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const turnAt = (track, step) => track.turns.find(t => step <= t.step_end) || track.turns.at(-1);

class MujocoReplayViewer {
  constructor() {
    const T = window.THREE;
    const renderer = this.renderer = new T.WebGLRenderer({antialias: true, alpha: false});
    renderer.outputColorSpace = T.SRGBColorSpace;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.88;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFSoftShadowMap;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const scene = this.scene = new T.Scene();
    scene.background = new T.Color();
    this.syncTheme();
    // Soft contact plane: only receives shadows, so objects read as grounded.
    const contact = new T.Mesh(new T.PlaneGeometry(2.6, 2.6), new T.ShadowMaterial({color: 0x0F172A, opacity: .14}));
    contact.rotation.x = -Math.PI / 2;
    contact.position.y = 0.001;
    contact.receiveShadow = true;
    const key = new T.DirectionalLight(0xfffbeb, 0.95);
    key.position.set(1.6, 2.6, 1.8);
    key.target.position.y = .8;
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    Object.assign(key.shadow.camera, {left:-1.2, right:1.2, top:1.2, bottom:-1.2, near:.1, far:6});
    key.shadow.camera.updateProjectionMatrix();
    key.shadow.normalBias = .002;
    const rim = new T.DirectionalLight(0xbfdbfe, 0.35);
    rim.position.set(-1.8, 1.5, -1.2);
    scene.add(contact, new T.HemisphereLight(0xf8fafc, 0x64748b, 0.78), key, key.target, rim);
    this.camera = new T.PerspectiveCamera(43, 1, .01, 20);
    this.sphere = new T.Spherical();
    this.point = new T.Vector3();
    this.rotation = new T.Quaternion();
    this.worlds = new Map();
    this.observer = new ResizeObserver(() => this.resize());
    this.orbitControls(renderer.domElement);
  }

  syncTheme() {
    const css = getComputedStyle(document.documentElement);
    const color = name => css.getPropertyValue(name).trim();
    this.scene.background.set(color('--scene-bg'));
    if (this.floor) {
      this.scene.remove(this.floor);
      this.floor.dispose();
    }
    this.floor = new window.THREE.GridHelper(2.6, 26, color('--scene-axis'), color('--scene-grid'));
    this.floor.position.y = .002;
    this.scene.add(this.floor);
    this.draw();
  }

  async createWorld(name, progress) {
    const T = window.THREE, data = await replayFile(name);
    progress(25);
    const buffer = await replayFile(data.bin_file);
    progress(50);
    const loader = new T.TextureLoader();
    let loaded = 0;
    const textures = await Promise.all(data.textures.map(async file => {
      const map = await loader.loadAsync('./replays3d/' + file);
      progress(50 + Math.floor(25 * ++loaded / data.textures.length));
      return map;
    }));
    for (const map of textures) {
      map.colorSpace = T.SRGBColorSpace;
      map.wrapS = map.wrapT = T.RepeatWrapping;
      map.anisotropy = 4;
    }
    const worldGroup = new T.Group(), meshes = new Map();
    worldGroup.rotation.x = -Math.PI / 2;
    for (const g of data.geoms) {
      const geo = new T.BufferGeometry();
      const attr = (off, size) => new T.BufferAttribute(new Float32Array(buffer, off, g.v_cnt * size), size);
      geo.setAttribute('position', attr(g.v_off, 3));
      geo.setAttribute('normal', attr(g.n_off, 3));
      if (g.uv_off != null) geo.setAttribute('uv', attr(g.uv_off, 2));
      geo.setIndex(new T.BufferAttribute(new Uint32Array(buffer, g.f_off, g.f_cnt), 1));
      const table = g.body.includes('table') && g.tex != null;
      const robot = /robot0|gripper0|mount0/.test(g.body);
      const material = new T.MeshStandardMaterial({
        map: textures[g.tex] || null,
        color: table ? new T.Color(0.92, 0.88, 0.82) : new T.Color().fromArray(g.rgba),
        roughness: table ? 0.72 : robot ? 0.42 : .6, metalness: robot ? 0.16 : .02,
        transparent: g.rgba[3] < 1, opacity: g.rgba[3], side: T.DoubleSide
      });
      const mesh = new T.Mesh(geo, material);
      mesh.position.fromArray(g.pos);
      mesh.quaternion.fromArray(g.quat).normalize();
      mesh.castShadow = !table;
      mesh.receiveShadow = true;
      meshes.set(g.gid, mesh);
      worldGroup.add(mesh);
    }
    const [tx, ty, tz] = data.target;
    const target = new T.Vector3(tx - 0.14, tz + 0.08, -ty);
    // Task 0 uses the low living-room table, but its export has the high table's camera target.
    if (data.task_id === 0) target.y -= .39;
    return {worldGroup, meshes, target};
  }

  mount(stage, controls, world) {
    if (this.world) this.scene.remove(this.world.worldGroup);
    this.world = world;
    this.scene.add(world.worldGroup);
    this.stage = stage;
    this.controls = controls;
    controls.innerHTML = Object.entries(cameras).map(([id, [label]]) =>
      `<button type="button" data-cam="${id}">${label}</button>`).join('');
    controls.onclick = e => {
      if (e.target.dataset.cam) this.preset(e.target.dataset.cam);
    };
    stage.replaceChildren(this.renderer.domElement);
    this.observer.disconnect();
    this.observer.observe(stage);
    this.preset('orbit');
  }

  detach() {
    this.observer.disconnect();
    this.renderer.domElement.remove();
    this.stage = null;
  }

  resize() {
    if (!this.stage?.clientWidth) return;
    const {clientWidth:w, clientHeight:h} = this.stage;
    this.renderer.setSize(w, h, false);
    // Leave space above the end effector for the elbow through its full range of motion.
    const low = this.world.target.y < 1;
    const tilt = Math.min(1, this.sphere.phi);
    this.camera.fov = Math.max(low ? 44 : 43, 2 * Math.atan(.5 * h/w) * 180 / Math.PI);
    this.camera.setViewOffset(w, h, -w*.1*(1-tilt), -h*(low ? .065 : .25)*tilt, w, h);
    this.draw();
  }

  preset(id) {
    const [, polar, azimuth, radius] = cameras[id];
    this.sphere.set(radius, polar, azimuth);
    this.positionCamera(id);
    this.resize();
  }

  positionCamera(id) {
    activate('#' + this.controls.id + ' button', 'cam', id);
    this.camera.position.setFromSpherical(this.sphere).add(this.world.target);
    this.camera.lookAt(this.world.target);
    this.draw();
  }

  orbitControls(canvas) {
    let drag;
    canvas.addEventListener('pointerdown', e => {
      if (e.button !== 0 || drag) return;
      drag = e;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', e => {
      if (drag?.pointerId !== e.pointerId) return;
      this.sphere.theta -= (e.clientX - drag.clientX) * .009;
      this.sphere.phi = clamp(this.sphere.phi - (e.clientY - drag.clientY) * .009, .001, 1.72);
      drag = e;
      this.positionCamera('orbit');
    });
    const release = e => { if (drag?.pointerId === e.pointerId) drag = null; };
    for (const event of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(event, release);
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      this.sphere.radius = clamp(this.sphere.radius * Math.exp(e.deltaY * .001), .42, 3.8);
      this.positionCamera('orbit');
    }, {passive:false});
  }

  pose(track, step) {
    if (!this.stage?.clientWidth || document.hidden) return;
    const {frames, frame_steps:times, stride, dynamic_geoms:ids} = track;
    step = Math.min(track.total_steps, step);
    const i = Math.min(Math.floor(step / stride), frames.length - 2);
    const a = frames[i], b = frames[i + 1], t = (step - times[i]) / (times[i + 1] - times[i]);
    for (let j = 0; j < ids.length; j++) {
      const mesh = this.world.meshes.get(ids[j]), k = j * 7;
      mesh.position.fromArray(a, k).lerp(this.point.fromArray(b, k), t);
      mesh.quaternion.fromArray(a, k+3).normalize().slerp(this.rotation.fromArray(b, k+3).normalize(), t);
    }
    this.draw();
  }

  draw() {
    if (this.stage?.clientWidth && !document.hidden) this.renderer.render(this.scene, this.camera);
  }
}

async function prepareWorld(name, progress) {
  try {
    viewer ??= new MujocoReplayViewer();
    if (!viewer.worlds.has(name)) {
      const request = viewer.createWorld(name, progress);
      viewer.worlds.set(name, request);
      request.catch(() => viewer.worlds.delete(name));
    }
    const world = await viewer.worlds.get(name);
    progress(75);
    return world;
  } catch (error) {
    return {error: error.message.includes('WebGL')
      ? '浏览器未启用 WebGL，可查看双机位视频。' : '三维场景载入失败，请检查回放文件。'};
  }
}

// Fetch poses in parallel with the scene. Only swap the canvas once both are ready.
async function loadRecording(sample, progress, reportId = FEATURED_REPORT, signal) {
  const [doc, world] = await Promise.all([
    reportReplayFile(reportId, sample.file, signal),
    offlineVideos || !sample.scene || reportId !== FEATURED_REPORT ? null : prepareWorld(sample.scene, progress)
  ]);
  if (!doc || doc.sample_id !== sample.sample_id || (doc.report_id && doc.report_id !== reportId)) {
    throw new Error('回放记录与样例不一致');
  }
  return {doc, world};
}

function mountViewer(stage, controls, world) {
  if (world.error) {
    stage.innerHTML = empty(world.error);
    return false;
  }
  viewer.mount(stage, controls, world);
  return true;
}

/* Shared step clock. Scrubbing always selects a single environment step, including step zero. */
class StepPlayer {
  constructor(button, range, render, onPlay = () => {}) {
    this.button = button;
    this.range = range;
    this.render = render;
    this.onPlay = onPlay;
    this.speed = 1;
    this.step = 0;
    this.loop = false;
    button.disabled = range.disabled = false;
    button.textContent = '▶ 播放';
    button.onclick = () => this.play(!this.playing);
    range.oninput = () => this.seek(+range.value);
  }
  seek(step) {
    if (this.playing) this.play(false);
    this.step = clamp(step, 0, +this.range.max);
    this.range.value = this.step;
    this.render(this.step, true);
  }
  play(playing) {
    cancelAnimationFrame(this.frame);
    if (playing && this.step >= +this.range.max) this.seek(0);
    this.playing = playing;
    this.button.textContent = playing ? '❚❚ 暂停' : '▶ 播放';
    this.onPlay(playing, this.speed);
    if (!playing) return;
    let time = performance.now(), position = this.step;
    const tick = now => {
      position += Math.max(0, now-time) * FPS * this.speed / 1000;
      time = now;
      const step = Math.min(Math.floor(position), +this.range.max);
      if (step !== this.step) {
        this.step = step;
        this.range.value = step;
        this.render(step, false);
      }
      if (step >= +this.range.max && !this.loop) return this.play(false);
      if (this.loop && position >= +this.range.max + FPS) position = 0;
      this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }
}

let heroSample, heroMethod = 'fp16', heroPlayer, replayPlayer;
let heroAutoplay = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let heroVisible = false;
function syncHeroPlayback() {
  if (!heroPlayer) return;
  const play = heroAutoplay && heroVisible && !$('hero-body').hidden && !document.hidden && !$('leaderboard').hidden && $('create').hidden;
  if (play !== heroPlayer.playing) heroPlayer.play(play);
}
// Generous margin: the stage is warm and playing before it scrolls into view on phones.
new IntersectionObserver(([item]) => {
  heroVisible = item.isIntersecting;
  syncHeroPlayback();
}, {rootMargin: '600px 0px'}).observe($('hero-3d-stage'));
document.addEventListener('visibilitychange', () => {
  if (document.hidden) replayPlayer?.play(false);
  syncHeroPlayback();
});

$('hero-toggle').onclick = () => {
  const body = $('hero-body'), button = $('hero-toggle');
  body.hidden = !body.hidden;
  button.setAttribute('aria-expanded', String(!body.hidden));
  button.textContent = body.hidden ? '展开回放 ▼' : '收起回放 ▲';
  if (!body.hidden && heroPlayer) {
    viewer?.resize();
    heroPlayer.render(heroPlayer.step);
  }
  syncHeroPlayback();
};

async function showHero(rev) {
  const available = boardData.reports.some(r => r.report_id === FEATURED_REPORT);
  $('hero-sim').hidden = !available;
  if (!available) return;
  const stage = $('hero-3d-stage');
  const initial = !offlineVideos && replayProgress(stage);
  const manifest = await replayFile('manifest.json').catch(() => null);
  if (rev !== routeRevision) return;
  if (!manifest) {
    $('hero-sim').hidden = true;
    return;
  }
  const samples = [3,0,9].map(t => manifest.episodes.find(ep => ep.task_id === t));
  heroSample ??= manifest.default_sample;
  const pills = $('hero-sample-pills');
  pills.innerHTML = samples.map(s =>
    `<button data-sample="${esc(s.sample_id)}" title="${esc(s.task_description)}">Task ${s.task_id} · Ep ${s.episode_idx}</button>`).join('');
  const cards = $('hero-method-cards');
  const scrub = $('hero-3d-scrub'), button = $('hero-3d-play'), speed = $('hero-3d-speed');
  const cameraBar = $('hero-cam-pills');
  let doc, video, selection;
  if (offlineVideos) {
    video = document.createElement('video');
    video.muted = video.playsInline = true;
    video.setAttribute('aria-label','全局相机与腕部相机');
    stage.replaceChildren(video);
    cameraBar.parentElement.hidden = true;
  }
  function render(step) {
    const track = doc.methods[heroMethod], turn = turnAt(track, step);
    if (video) {
      if (video.readyState && !video.seeking && Math.abs(video.currentTime-step/FPS) > .04) video.currentTime = step/FPS;
    } else viewer.pose(track, step);
    $('hero-3d-step-label').textContent = `Step ${step}/${track.total_steps} · Turn ${turn.turn}/${track.turns.length} · 夹爪 ${turn.gripper_cmd}`;
  }
  function chooseMethod(mid) {
    heroMethod = mid;
    const track = doc.methods[mid];
    activate('#hero-method-cards button','method',mid);
    scrub.max = track.total_steps;
    if (video) video.src = '.' + track.video;
    heroPlayer.seek(0);
    syncHeroPlayback();
  }
  async function select(sample, progress = !video && replayProgress(stage)) {
    const current = selection = Symbol();
    heroSample = sample.sample_id;
    heroPlayer?.play(false);
    heroPlayer = null;
    button.disabled = scrub.disabled = speed.disabled = true;
    cards.inert = true;
    $('hero-3d-step-label').textContent = '';
    $('hero-sim-title').textContent = sample.task_description;
    $('hero-open-replay').href = recordingUrl(heroSample);
    activate('#hero-sample-pills button', 'sample', heroSample);
    const recording = await loadRecording(sample, progress).catch(() => null);
    if (rev !== routeRevision || current !== selection) return;
    if (!recording) {
      stage.innerHTML = empty('轨迹载入失败，请重新选择样例。');
      cards.replaceChildren();
      return;
    }
    doc = recording.doc;
    cards.inert = false;
    cards.innerHTML = Object.entries(doc.methods).map(([mid, m]) => `
      <button data-method="${mid}" class="method-card">
        <strong>${mid === 'fp16' ? 'FP16' : 'RTN W4'}</strong>
        <span class="gate-badge ${m.success ? 'pass' : 'fail'}">${m.success ? '成功' : '超时退化'}</span>
        <small>${m.total_steps} 步 · ${m.turns.length} 个动作块</small>
      </button>`).join('');
    if (!video) {
      progress(100);
      if (!mountViewer(stage, cameraBar, recording.world)) return;
    }
    heroPlayer = new StepPlayer(button, scrub, render);
    heroPlayer.loop = true;
    button.onclick = () => { heroAutoplay = !heroPlayer.playing; syncHeroPlayback(); };
    scrub.oninput = () => { heroAutoplay = false; heroPlayer.seek(+scrub.value); };
    speed.disabled = false;
    speed.textContent = '1×';
    chooseMethod(heroMethod);
  }
  speed.onclick = () => {
    heroPlayer.speed = heroPlayer.speed === 1 ? 2 : 1;
    speed.textContent = heroPlayer.speed + '×';
  };
  cards.onclick = e => {
    const card = e.target.closest('[data-method]');
    if (card && heroPlayer) chooseMethod(card.dataset.method);
  };
  pills.onclick = e => {
    const id = e.target.closest('[data-sample]')?.dataset.sample;
    if (id && (id !== heroSample || !heroPlayer)) select(samples.find(s => s.sample_id === id));
  };
  await select(samples.find(s => s.sample_id === heroSample), initial);
}


/* ---------- Topbar GPU Status Pill ---------- */
function gpuBarSvg(usedPct, level = 'ok') {
  const fill = level === 'high' ? 'var(--s-bad)' : level === 'mid' ? 'var(--s-warn)' : 'var(--s-good)';
  const w = Math.max(0, Math.min(200, (usedPct / 100) * 200));
  return `<svg class="gpu-svg" viewBox="0 0 200 6" aria-hidden="true">
    <rect x="0" y="0" width="200" height="6" rx="3" fill="var(--sunken)"/>
    ${w > 0.5 ? `<rect x="0" y="0" width="${w.toFixed(1)}" height="6" rx="3" fill="${fill}"/>` : ''}
  </svg>`;
}

// Finished shards drop out of workers. Older queues only have static task assignments.
function batchDevices(job) {
  if (job.workers) return unique(job.workers.map(worker => Number(worker.gpu)));
  const assigned = job.gpus ?? job.gpu;
  if (assigned != null) return String(assigned).split(',').filter(id => id.trim()).map(Number);
  return Object.keys(job).filter(k => /^tasks_g\d+$/.test(k) && job[k]?.length).map(k => Number(k.slice(7)));
}

function renderGpuStatus(devices, samples, queue) {
  const pill = $('gpu-pill');
  const pop = $('gpu-popover');
  const ids = devices.gpus;
  if (!ids?.length) {
    const unavailable = devices.status === 'unavailable';
    pill.innerHTML = `<span class="status-dot readonly-dot"></span>${unavailable ? '算力未知' : '无可用 GPU'}`;
    pill.title = '';
    pill.removeAttribute('aria-label');
    pop.textContent = unavailable ? '暂无法读取显卡状态' : '未检测到 NVIDIA GPU';
    return;
  }
  const assigned = new Set((queue?.jobs || []).filter(j => j.status === 'running').flatMap(batchDevices));
  const utilization = [];
  let busy = 0, unknown = 0;
  const rows = ids.map((id, i) => {
    const {memory:m, utilization_pct:util} = samples[i] || {};
    latestGpuMems.set(id, m);
    const running = assigned.has(id) || m?.used_gib >= 2 || util >= 10;
    if (running) {
      busy++;
      if (Number.isFinite(util)) utilization.push(util);
    } else if (!m) unknown++;
    const used = m ? 100 * m.used_gib / m.total_gib : 0;
    return `<div class="gpu-pop-row">
      <div class="gpu-pop-top">
        <strong>GPU ${id}</strong>
        <span>${running ? '运行中' : m ? '空闲' : '未读取'}</span>
        <b class="tnum">利用率 ${Number.isFinite(util) ? num(util,0)+'%' : '—'}</b>
      </div>
      ${gpuBarSvg(used, used > 88 ? 'high' : used > 65 ? 'mid' : 'ok')}
      <small class="tnum">显存 ${m ? `${num(m.used_gib)} / ${num(m.total_gib,0)} GiB` : '未读取'}</small>
    </div>`;
  }).join('');
  const average = utilization.length ? num(utilization.reduce((a,b) => a+b) / utilization.length,0)+'%' : '';
  const count = busy || unknown ? `${busy || unknown}/${ids.length}` : ids.length;
  const status = busy ? '卡运行中' : unknown ? '卡未读取' : '卡空闲';
  const label = `${count} ${status}`;
  pill.title = label + (average ? ' · 运行卡平均利用率 ' + average : '');
  pill.setAttribute('aria-label', '显卡状态 · ' + pill.title);
  const text = average ? `${count}<span class="gpu-activity"> ${status}</span> · ${average}` : label;
  pill.innerHTML = `<span class="status-dot${busy ? ' busy' : unknown ? ' readonly-dot' : ''}"></span><span>${text}</span>`;
  pop.innerHTML = `<div class="pop-head">显卡实时状态</div>${rows}`;
}

let gpuStatusTimer, gpuStatusRequest = 0;
async function refreshTopGpuStatus(queue) {
  if (readOnly) return;
  clearTimeout(gpuStatusTimer);
  const request = ++gpuStatusRequest;
  if (document.hidden) return;
  const devices = await api('gpus').catch(() => ({status:'unavailable'}));
  const [samples, batch] = await Promise.all([
    Promise.all((devices.gpus || []).map(id => api(`gpu-memory?gpu=${id}`).catch(() => null))),
    queue ?? api('batch').catch(() => null)
  ]);
  if (request !== gpuStatusRequest) return;
  renderGpuStatus(devices, samples, batch);
  gpuStatusTimer = setTimeout(refreshTopGpuStatus, 5000);
}

document.addEventListener('visibilitychange', () => refreshTopGpuStatus());
$('gpu-pill').onclick = e => {
  e.stopPropagation();
  const pop = $('gpu-popover');
  pop.hidden = !pop.hidden;
  $('gpu-pill').setAttribute('aria-expanded', String(!pop.hidden));
  if (!pop.hidden) refreshTopGpuStatus();
};
$('gpu-pill').onkeydown = e => {
  if (e.key === 'Escape' && !$('gpu-popover').hidden) $('gpu-pill').click();
};

function toggleFilters(open) {
  $('filter-popover').hidden = !open;
  $('filter-btn').setAttribute('aria-expanded', String(open));
}
$('filter-btn').onclick = () => toggleFilters($('filter-popover').hidden);

document.addEventListener('click', e => {
  if (!e.target.closest('.gpu-pill-wrap')) {
    $('gpu-popover').hidden = true;
    $('gpu-pill').setAttribute('aria-expanded', 'false');
  }
  if (!e.target.closest('.pop-wrap')) toggleFilters(false);
});
$('filter-popover').parentElement.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    toggleFilters(false);
    $('filter-btn').focus();
  }
});

function rowMatchesFilters(r) {
  if (searchTerm && ![r.model,r.method_label,r.canonical_id].some(v => v.toLowerCase().includes(searchTerm.toLowerCase()))) return false;
  if (filterCategory && r.method_category !== filterCategory) return false;
  const mixed = r.canonical_id === 'qvla' || r.budget_bf16 > 0 || r.precision.includes('+');
  if (filterBits === 'mixed' ? !mixed : filterBits && (mixed || r.weight_bits !== +filterBits)) return false;
  if (filterCalib && r.calibration_kind !== filterCalib) return false;
  if (filterMaxVramGib != null && !(r.peak_vram_mib != null && r.peak_vram_mib <= filterMaxVramGib * 1024)) return false;
  if (filterMaxLatMs != null && !(r.latency_p95_ms != null && r.latency_p95_ms <= filterMaxLatMs)) return false;
  return true;
}

let bench, view, model, taskSet, matrixSuite, analysisReport;
const groups = {
  n11: ['都成功', 'var(--o-both)'], n10: ['退化', 'var(--o-lost)'],
  n01: ['新增成功', 'var(--o-gain)'], n00: ['都失败', 'var(--o-none)']
};
const tones = {baseline:'var(--ink-2)', pass:'var(--s-good)', insufficient:'var(--s-warn)', fail:'var(--s-bad)', invalid:'var(--ink-3)'};
const link = (page, params) => `#${page}?${new URLSearchParams(params)}`;
const methodUrl = (e, extra = {}) => link('method', {report:e.detail_report_id || e.report_id, method:e.detail_method_id || e.method_id, tol:riskLimit, ...extra});
const replayUrl = (r, sample, a, b, bucket) => link('replay', {report:r.report_id, sample, a, b, bucket, tol:riskLimit});
const shared = r => r.kernel_match === 'reference' ? '†' : '';
const costs = {
  peak_vram: r => (r.kernel?.peak_vram_mib ?? r.peak_vram_mib) / 1024 || null,
  kernel_p95: r => r.kernel?.p95_ms ?? r.latency_p95_ms ?? r.query_p95_ms,
  weights: r => r.weights_mib == null ? null : r.weights_mib / 1024,
  query_p50: r => r.query_p50_ms
};
const sortValues = {...costs, kernel_p95:r => r.efficiency?.per_action_ms ?? costs.kernel_p95(r),
  sr:r => r.primary_sr ?? r.sr, delta:r => r.paired?.delta_sr, lost:r => gateFor(r).crr};
const gateFor = r => evaluateGate(r, riskLimit);
function pairTitle(r) {
  const p = r.paired;
  return [gateFor(r).tip, p && Object.entries(groups).map(([key,[label]]) =>
    `${key} ${label} ${p[key]}`).join(' · ')].filter(Boolean).join('\n');
}
function conclusion(r, compact = false) {
  const g = gateFor(r);
  if (compact && r.is_baseline) return `<span class="muted-txt" title="${esc(g.tip)}">基线</span>`;
  return `<span class="gate-badge ${g.status}" title="${esc(g.tip)}">${g.label}</span>`;
}
function pairedBar(p, full = false) {
  if (!p?.n) return '';
  let start = 0;
  const bars = Object.entries(groups).map(([key,[label,color]]) => {
    const x = start;
    start += p[key];
    return `<rect x="${x}" width="${p[key]}" height="8" fill="${color}"><title>${label} ${key} · ${p[key]} 局</title></rect>`;
  }).join('');
  const limit = Math.floor(riskLimit * (p.n11+p.n10));
  const tick = 100 * Math.min(p.n, p.n11 + limit) / p.n;
  return `<svg class="${full ? 'paired-full' : 'micro'}" aria-label="逐局结果" height="${full ? 37 : 8}">
    <svg class="outcome-track" y="${full ? 4 : 0}" height="8" width="100%" viewBox="0 0 ${p.n} 8" preserveAspectRatio="none" shape-rendering="crispEdges">${bars}</svg>
    ${full ? `<line x1="${tick}%" x2="${tick}%" y1="0" y2="17" stroke="var(--ink)"/>
      <text x="${Math.max(5,Math.min(95,tick))}%" text-anchor="middle" y="31">上限 ${limit} 局</text>` : ''}
  </svg>`;
}
function activate(selector, key, value) {
  for (const el of all(selector)) {
    const on = el.dataset[key] === String(value);
    el.classList.toggle('active', on);
    el.setAttribute('aria-pressed', String(on));
  }
}
function syncLeaderboardUrl() {
  // A report or resize can finish between a link click and its hashchange event.
  if ($('leaderboard').hidden || /^#(method|replay|runs|assets|create)\b/.test(location.hash)) return;
  const params = {bench:bench.id, view, tol:riskLimit};
  if (searchTerm) params.q = searchTerm;
  if (matrixMetric !== 'sr') params.metric = matrixMetric;
  if (overviewPage) params.page = overviewPage + 1;
  if (bench.task_sets?.length > 1) params.task_set = taskSet;
  for (const [key,val] of Object.entries({report:activeReportId, models:model, suite:matrixSuite, category:filterCategory, bits:filterBits,
    calib:filterCalib, vram:filterMaxVramGib, lat:filterMaxLatMs, a:h2hA, b:h2hB, bucket:h2hBucket,
    sort:sortField, dir:sortDir, axis:paretoAxis})) {
    if (val !== '' && val != null) params[key] = val;
  }
  history.replaceState(null, '', link('leaderboard', params));
}

function renderIntro() {
  const {tabs, summary} = boardData.suite_catalog;
  const measured = tabs.filter(t => t.rows.length);
  const methods = unique(measured.flatMap(t => t.rows.filter(r => !r.is_baseline).map(r => r.canonical_id)));
  $('scale').innerHTML = [
    [summary.n_models,'基座具身模型'], [measured.length,'实测评测基准'],
    [methods.length,'标准量化方案'], [summary.total_paired_episodes,'同初态配对局']
  ].map(([n,label]) => `<span class="stat"><b>${num(n,0)}</b> ${label}</span>`).join('');
  $('scale').title = `${tabs.length-measured.length} 个开放接入基准。量化方案按实测方法去重，不含 FP16。配对局数按模型、基准和方案累计，含基线与消融实验。`;
  for (const button of all('[data-category]', $('category-pills'))) {
    const subset = boardData.suite_catalog.methods.filter(m => m.method_category === button.dataset.category);
    button.title = subset.length ? subset.map(m => m.label).join('、') : '显示全部方案';
  }
  const date = boardData.reports.map(r => r.date).sort().at(-1);
  $('generated').textContent = date ? '更新于 ' + date : '';
}

function compareRows(a,b) {
  if (a.is_baseline !== b.is_baseline) return a.is_baseline ? -1 : 1;
  const get = sortValues[sortField || 'sr'];
  const x = get(a), y = get(b);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return Number.isFinite(y) - Number.isFinite(x);
  return (x-y) * sortDir;
}

function boardTable(headers, rows) {
  $('scores').tHead.innerHTML = `<tr>${headers.map(h => `<th scope="col">${h}</th>`).join('')}</tr>`;
  $('scores').tBodies[0].innerHTML = rows || `<tr class="no-results"><td colspan="${headers.length}">没有匹配的评测记录。
    <button class="link-btn" data-clear>清空筛选</button> <a href="#assets">提交结果 →</a></td></tr>`;
}

const precisionLabels = {fp16:'FP16', eight:'8-bit', native:'VLA / 混合精度', ptq:'通用 4-bit PTQ'};
const plotLabels = {smoothquant:'SQ', rtn_mixed:'RTN-M', quantvla:'Q-VLA', eaqvla:'Eaq', quarot:'QRot'};
function precisionOf(r) {
  if (r.is_baseline || r.kernel_id === 'fp16') return 'fp16';
  if (r.weight_bits === 8 || ['smoothquant_int8','fp8_e4m3fn'].includes(r.kernel_id)) return 'eight';
  return r.method_category === 'vla_native' ? 'native' : 'ptq';
}
let overviewRows = [], overviewPage = 0, overviewWidth = 0;

const longOnly = row => bench.id === 'libero' && row.avg_sr == null &&
  Object.keys(row.suite_scores).length === 1 && row.suite_scores.libero_10 != null;

function overviewPanel(name, items, width) {
  const fp = bench.rows.find(r => r.model === name && r.is_baseline && inTaskSet(r));
  const ref = view === 'matrix' && matrixSuite ? fp?.suite_scores[matrixSuite]?.sr : fp?.primary_sr;
  const slot = width / items.length, bar = Math.min(52, slot * 0.52);
  const y = sr => 92 - 74 * sr;
  const refY = Number.isFinite(ref) ? y(ref) : null;
  const stagger = slot < 44;
  const labelWidth = slot * (stagger ? 2 : 1);
  const labelLimit = Math.max(3, Math.floor((labelWidth-3)/6.6));
  const label = r => {
    const suffix = longOnly(r) ? '*' : '';
    const max = labelLimit - suffix.length;
    if (r.method_label.length <= max) return r.method_label + suffix;
    return (plotLabels[r.canonical_id] || r.method_label.slice(0,max-1)+'…') + suffix;
  };
  return `<section class="overview-panel">
    <header><button class="plot-name" data-model="${esc(name)}" title="筛选 ${esc(name)}">${esc(name)}</button></header>
    <div class="plot-scroll"><svg width="${width}" viewBox="0 0 ${width} ${stagger ? 128 : 114}"
      class="overview-plot" role="group" aria-label="${esc(name)} 成功率与退化率">
      <defs>
        <pattern id="ptq-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="5" height="5" fill="var(--hatch-base)"/>
          <path d="M.5 0V5" stroke="var(--hatch-line)" stroke-width="1"/>
        </pattern>
      </defs>
      <path d="M0 18H${width}M0 55H${width}" stroke="var(--plot-grid)"/>
      <line x2="100%" y1="92" y2="92" stroke="var(--plot-axis)"/>
      ${refY == null ? '' : `<line x2="100%" y1="${refY}" y2="${refY}" class="plot-ref"/>`}
      ${items.map((r,i) => {
        const x = (i+.5)*slot, top = y(r.primary_sr);
        const g = gateFor(r), loss = !r.is_baseline ? g.crr : null;
        let title = `${name} · ${r.method_label} · ${r.primary_label} ${pct(r.primary_sr,2)} · 成功 ${r.success}/${r.primary_n} 局`;
        const guides = refY == null ? [] : [refY];
        let marker = '', valueY = top - 5;
        if (Number.isFinite(loss)) {
          const lossY = y(clamp(loss, 0, 1));
          const line = `x1="${x - bar/2 - 2}" x2="${x + bar/2 + 2}" y1="${lossY}" y2="${lossY}"`;
          marker = `<g class="plot-loss-group">
            <line class="plot-loss-halo" ${line}/><line class="plot-loss" ${line}/>
            <circle class="plot-loss-point" cx="${x}" cy="${lossY}" r="3.5"/>
            <line class="plot-loss-hit" ${line} stroke="transparent" stroke-width="14"/>
          </g>`;
          title += ` · 退化率 ${pct(loss, 1)} (${r.paired.n10}/${g.nFpOk})`;
          guides.push(lossY);
        }
        // Lift the label above any intersecting marker, working from the bottom up.
        for (const guide of guides.sort((a,b) => b-a)) {
          if (guide > valueY-13 && guide < valueY+5) valueY = guide-5;
        }
        const labelX = clamp(x, labelWidth*.45, width-labelWidth*.45);
        return `<a class="overview-col precision-${precisionOf(r)}" href="${methodUrl(r)}" aria-label="${esc(title)}">
          <rect class="plot-bar" rx="2" x="${x-bar/2}" width="${bar}" y="${top}" height="${92-top}"/>
          ${marker}
          <text x="${x}" y="${valueY}" class="plot-val">${num(100*r.primary_sr,slot < 36 ? 0 : 1)}</text>
          <text x="${labelX}" y="${106+(stagger && i%2 ? 14 : 0)}" class="plot-lab">${esc(label(r))}</text></a>`;
      }).join('')}
    </svg></div>
  </section>`;
}

// Keep the tooltip outside the horizontally scrollable SVG and off its pointer targets.
const tipSheet = new CSSStyleSheet();
tipSheet.insertRule('#overview-tooltip {}');
document.adoptedStyleSheets.push(tipSheet);

function bindOverviewTooltip(host, items) {
  const tip = host.querySelector('#overview-tooltip');
  const hide = () => { tip.hidden = true; };
  all('.overview-col',host).forEach((col,i) => {
    const row = items[i];
    function show(event) {
      const gate = gateFor(row);
      const loss = Number.isFinite(gate.crr) && !row.is_baseline
        ? `<div class="tip-loss">退化率 <b>${pct(gate.crr)}</b>（退化 ${row.paired.n10} / ${gate.nFpOk} 局）</div>` : '';
      tip.innerHTML = `<strong>${esc(row.model)} · ${esc(row.method_label)}</strong>${loss}
        <div class="tip-sr">${esc(row.primary_label)} <b>${pct(row.primary_sr)}</b>（${row.success}/${row.primary_n} 局）</div>`;
      tip.hidden = false;
      const anchor = event.target.closest('.plot-loss-group') || col.querySelector('.plot-val');
      const rect = anchor.getBoundingClientRect(), box = host.getBoundingClientRect();
      const left = clamp(rect.left + (rect.width-tip.offsetWidth)/2 - box.left, 8, box.width-tip.offsetWidth-8);
      const above = rect.top-tip.offsetHeight-10;
      const top = above >= $('topbar').getBoundingClientRect().bottom ? above : rect.bottom+10;
      tipSheet.cssRules[0].style.translate = `${left}px ${top-box.top}px`;
    }
    col.onpointerover = col.onfocus = show;
    col.onpointerleave = hide;
    col.addEventListener('focusout',hide);
  });
  host.querySelector('.plot-scroll').onscroll = hide;
}

function renderOverview(rows) {
  const host = $('board-overview-chart');
  overviewRows = rows;
  host.hidden = !rows.length;
  if (!rows.length) {
    overviewPage = 0;
    host.replaceChildren();
    return;
  }
  overviewWidth = host.clientWidth;
  const names = unique(rows.map(r => r.model));
  overviewPage = clamp(overviewPage, 0, names.length - 1);
  const name = names[overviewPage], items = rows.filter(r => r.model === name);
  host.tabIndex = names.length > 1 ? 0 : -1;
  const pager = names.length > 1 ? `<nav class="overview-pager" aria-label="模型分页">
    <button data-page="${overviewPage-1}" aria-label="上一页" ${overviewPage ? '' : 'disabled'}>‹</button>
    ${names.map((model,i) => `<button data-page="${i}" title="${esc(model)}"
      aria-label="第 ${i+1} 页 · ${esc(model)}" aria-current="${i === overviewPage ? 'page' : 'false'}">${i === overviewPage ? '●' : '○'}</button>`).join('')}
    <button data-page="${overviewPage+1}" aria-label="下一页" ${overviewPage===names.length-1 ? 'disabled' : ''}>›</button></nav>` : '';
  host.innerHTML = `<div class="overview-head"><div class="legend-inline">
    <strong>成功率 (%)</strong>
    ${Object.entries(precisionLabels).map(([k,label]) => `<span><i class="sq precision-${k}"></i>${label}</span>`).join('')}
    <span><i class="loss-line"></i>退化率 (n10 / FP16 成功)</span>
    <span><i class="ref-line"></i>FP16 参考线</span>
    ${items.some(longOnly) ? '<span title="LIBERO 全集共 40 个任务（Spatial / Object / Goal / Long 各 10 个）；标 * 方案当前为难度最高的 Long 10 任务实测，其余 30 个任务正在后台队列补齐">* 仅测 Long (10 任务)</span>' : ''}
    </div></div><div class="overview-plots" aria-live="polite"></div>${pager}
    <div class="overview-tooltip" id="overview-tooltip" role="tooltip" hidden></div>`;
  const plots = host.querySelector('.overview-plots');
  // Keep three-digit values legible on narrow screens with many methods.
  const width = Math.max(plots.clientWidth, items.length * 24);
  plots.innerHTML = overviewPanel(name, items, width);
  bindOverviewTooltip(host,items);
}

function changePage(page) {
  overviewPage = page;
  renderOverview(overviewRows);
  syncLeaderboardUrl();
  $('board-overview-chart').querySelector('[aria-current="page"]')?.focus({preventScroll:true});
}

$('board-overview-chart').addEventListener('keydown', event => {
  if (event.key === 'Escape') byId('overview-tooltip').hidden = true;
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  const next = overviewPage + (event.key === 'ArrowRight' ? 1 : -1);
  const pages = all('.overview-pager [aria-current]').length;
  if (!pages) return;
  event.preventDefault();
  if (next >= 0 && next < pages) changePage(next);
});

new ResizeObserver(() => {
  const host = $('board-overview-chart');
  if (overviewRows.length && host.clientWidth && host.clientWidth !== overviewWidth) {
    renderOverview(overviewRows);
    syncLeaderboardUrl();
  }
}).observe($('board-overview-chart'));

function scoreCell(r, key) {
  const s = r.suite_scores[key];
  if (s?.sr == null) return '<td class="unmeasured">—</td>';
  const note = s.source ? `${s.source} · ${s.n_tasks} 任务参考值，不参与配对判定` :
    s.success == null || s.n == null ? `成功率 ${pct(s.sr,2)}` :
    `成功 ${s.success}/${s.n}${s.n10 == null ? '' : ' · 退化 '+s.n10+'/'+s.fp_ok}`;
  return `<td title="${esc(note)}">${pct(s.sr)}${s.source ? '<sup>*</sup>' : ''}</td>`;
}

function renderRanking(rows) {
  const plus = bench.id === 'libero_plus', clean = bench.id === 'libero';
  const sort = (k,label) => `<button data-field="${k}">${label} ${(sortField || 'sr') === k ? (sortDir > 0 ? '↑' : '↓') : '↕'}</button>`;
  const dimension = c => {
    const [label, sub] = c.label.split(' (');
    return sub ? `${esc(label)}<small> (${esc(sub)}</small>` : esc(label);
  };
  const headers = ['排名','基座模型','量化方案','位宽 / 校准',sort('sr','成功率'),
    ...bench.columns.map(dimension),sort('lost','退化率'),'判定'];
  const memoryColumn = clean || (!plus && bench.rows.some(r => costs.peak_vram(r) != null));
  const latencyColumn = clean || (!plus && bench.rows.some(r => r.latency_p95_ms != null));
  if (memoryColumn) headers.push(sort('peak_vram','显存'));
  if (latencyColumn) headers.push(sort('kernel_p95','单步延迟'));
  const html = unique(rows.map(r => r.model)).map(name => {
    let rank = 0;
    const group = model ? '' : `<tr class="group-tr"><th colspan="${headers.length}">${esc(name)} · 同初态配对组</th></tr>`;
    return group + rows.filter(r => r.model === name).sort(compareRows).map(r => {
      const g = gateFor(r), p = r.paired, mem = costs.peak_vram(r), latency = r.latency_p95_ms;
      const calibration = {none:'无需校准', calibrated:'需校准数据'}[r.calibration_kind] || '未注明';
      const precision = r.is_baseline ? '16-bit' : r.budget_bf16 ? 'W4+BF16' :
        r.precision.split(' · ')[0].replace(/ (?:Hadamard|\(Lp=.*\))$/, '');
      const bits = r.budget_bf16 ? `W4 + ${pct(r.budget_bf16,0)} BF16` : r.precision;
      const hardware = r.hardware + (r.provenance.source === 'local' ? ' · 本地导入' : '');
      const ref = r.robustness_reference;
      const scope = clean && r.avg_sr != null && r.primary_n === 2000 ? '（40 任务 × 50 种初态 = 2,000 局）' : '';
      const detail = `${r.primary_label}${scope} · 成功 ${r.success} / ${r.primary_n} 局` +
        (ref ? ` · ${ref.n_tasks} 任务参考 ${pct(ref.sr)}` : '');
      const ci = showCi && r.ci95 ? ` <span class="score-ci">(${r.ci95.map(v => pct(v)).join(' – ')})</span>` : '';
      const loss = !r.is_baseline && g.crr != null
        ? `${p.n10} / ${g.nFpOk} <span class="loss-rate">(${pct(g.crr)})</span>` : '—';
      const latencyLabel = r.efficiency || r.kernel_match === 'missing' ? '查询 P95' : '算子 P95';
      const latencyTip = latency == null ? '未实测' : `${latencyLabel} ${num(latency,1)} ms`;
      return `<tr class="clickable-row ${r.is_baseline ? 'baseline-row' : ''}" data-row="${esc(r.row_id)}">
        <td>${r.is_baseline ? '—' : ++rank}</td>
        <td title="${esc(hardware)}">${esc(name)}</td>
        <td><a href="${methodUrl(r)}" title="${esc(r.protocol_note)}">${esc(r.method_label)}</a>${categoryBadge(r)}</td>
        <td title="${esc(bits)} · ${calibration}">${esc(precision)}</td>
        <td title="${esc(detail)}"><strong>${pct(r.primary_sr,clean && r.avg_sr != null ? 2 : 1)}</strong>${ci}</td>
        ${bench.columns.map(c => scoreCell(r,c.key)).join('')}
        <td title="${esc(pairTitle(r))}">${loss}</td>
        <td>${conclusion(r,true)}</td>
        ${memoryColumn ? `<td title="${r.efficiency ? 'NVML 稳态' : '峰值显存'}">${mem == null ? '—' : num(mem,2)+' GiB'+shared(r)}</td>` : ''}
        ${latencyColumn ? `<td title="${latencyTip}">${r.efficiency ? num(r.efficiency.per_action_ms,2)+' ms' : latency == null ? '—' : num(latency,1)+' ms'+shared(r)}</td>` : ''}
      </tr>`;
    }).join('');
  }).join('');
  boardTable(headers,html);
  $('count').textContent = `共 ${rows.length} 条记录 · 按基座模型分别排名`;
}

function matrixRow(r) {
  if (bench.id !== 'libero') return r;
  if (!matrixSuite) return r.avg_sr != null ? r : (r.primary_sr != null ? {...r, _partial: true} : null);
  const score = r.suite_scores[matrixSuite];
  if (score?.sr == null) return null;
  const label = bench.columns.find(c => c.key === matrixSuite).label;
  return {...r, primary_sr:score.sr, primary_n:score.n, success:score.success,
    primary_label:`LIBERO-${label} (10 任务)`, paired:score.gate ? score : null,
    detail_report_id:score.detail_report_id || r.detail_report_id, detail_method_id:score.detail_method_id || r.detail_method_id};
}

function matrixCell(r) {
  if (!r) return '<td class="unmeasured">—</td>';
  const p = r.paired, gate = gateFor(r);
  const delta = gate.status !== 'invalid' ? p?.delta_sr : null;
  const loss = r.is_baseline && p?.n11 ? 0 : gate.crr;
  let value = pct(r.primary_sr,2), tint = '';
  if (matrixMetric === 'delta') {
    value = delta == null ? null : signedPp(delta,2) + ' pp';
    tint = delta > 0 ? 'gain' : delta < 0 ? 'loss' : '';
  } else if (matrixMetric === 'lost') {
    value = loss == null ? null : pct(loss,2);
    tint = r.is_baseline ? '' : loss > riskLimit ? 'loss' : 'pass';
  } else if (matrixMetric === 'peak_vram' || matrixMetric === 'kernel_p95') {
    const cost = costs[matrixMetric](r);
    value = cost == null ? null : num(cost,2) + (matrixMetric === 'peak_vram' ? ' GiB' : ' ms') + shared(r);
  }
  if (value == null) return '<td class="unmeasured">—</td>';
  const mark = r._partial ? '<span class="partial-mark" title="仅测 Long (10 任务)">*</span>' : '';
  const scopeNote = r._partial ? '（仅测 Long 10 任务）' : '';
  const title = `${r.model} · ${r.method_label}${scopeNote} · 成功率 ${pct(r.primary_sr,2)} · n=${r.primary_n} · ${pairTitle(r)}`;
  return `<td class="${tint}" title="${esc(title)}"><a class="matrix-link" href="${methodUrl(r)}">${value}${mark}</a></td>`;
}

function renderMatrix(rows, names) {
  const clean = bench.id === 'libero';
  $('matrix-suites').hidden = !clean;
  $('matrix-suites').innerHTML = [{key:'',label:'均值'},...bench.columns].map(c =>
    `<button data-suite="${esc(c.key)}">${esc(c.label)}</button>`).join('');
  activate('#matrix-suites button','suite',matrixSuite);
  activate('#matrix-metrics button','metric',matrixMetric);
  let hasPartial = false;
  const activeNames = names.filter(name => rows.some(r => r.model === name));
  const html = boardData.suite_catalog.methods.map(method => {
    const measured = rows.filter(r => r.canonical_id === method.id);
    if (filterCategory && method.method_category !== filterCategory) return '';
    if (!measured.length) return '';
    if (measured.some(e => e._partial)) hasPartial = true;
    const cells = activeNames.map(name => matrixCell(measured.find(e => e.model === name)));
    return `<tr><td title="${esc(method.protocol_note)}">${esc(method.label)}${categoryBadge(method)}</td>${cells.join('')}</tr>`;
  }).join('');
  boardTable(['量化方案',...activeNames.map(esc)], html);
  $('count').textContent = (clean && !matrixSuite && hasPartial ? '* 仅测 Long (10 任务)，其余 3 子集（Spatial / Object / Goal）补跑中；' : '') +
    ({kernel_p95:'延迟为 P95。',peak_vram:'显存含 NVML 稳态值。',lost:'退化率以同批次 FP16 成功局数为分母。',delta:'Δ 为相对同批次 FP16 的成功率差。'}[matrixMetric] || '— 表示该方案未测。');
}

function renderBenchmarkTabs(tabs) {
  const measured = tabs.filter(t => t.rows.length), open = tabs.filter(t => !t.rows.length);
  const scopes = {libero:'40 任务', libero_plus:'7 类扰动', robocasa:'4 厨房任务',
    simpler:'WidowX 4 任务', maniskill3:'4 桌面任务'};
  const buttons = measured.map(tab => {
    const total = num(tab.total_paired_episodes,0);
    const scope = scopes[tab.id] || (tab.paired_sample_size ? num(tab.paired_sample_size,0)+' 局/方案' : total+' 配对局');
    return `<button type="button" class="ctx-tab" data-bench="${esc(tab.id)}" title="${esc(tab.subtitle)} · 累计同初态配对记录 ${total} 局">
      ${esc(tab.label)}<small>${scope}</small></button>`;
  });
  $('context-tabs').innerHTML = buttons.join('') + (open.length ? `
    <span class="select-chip"><select id="open-benchmarks" aria-label="开放接入">
      <option value="" disabled>开放接入 (${open.length})</option>
      ${open.map(t => `<option value="${esc(t.id)}">${esc(t.label)}</option>`).join('')}
    </select></span>` : '');
}

const suiteHint = tab => tab.template_hint ||
  (tab.id === 'libero' ? tab.columns.map(c => c.key).join(' / ') : 'libero_plus');

function onboarding() {
  return `<div class="open-panel">
    <div class="open-copy">
      <h2>${esc(bench.label)} · 开放接入</h2>
      <p>${esc(bench.subtitle)}</p>
      <p class="open-suites">任务集 <code>${esc(suiteHint(bench))}</code></p>
    </div>
    <div class="open-actions">
      <button type="button" class="primary-btn" data-template>
        <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6">
          <path d="M8 1v9m-4-4 4 4 4-4M2 10v4h12v-4"/></svg>下载 JSON 模板
      </button>
      <a class="ghost-btn" href="#assets">导入并预览结果 →</a>
    </div>
    <p class="open-guide"><strong>评测维度</strong>在 <code>suite_scores</code> 中填写各项成功率（0–1），未测项保留 <code>null</code>。提交前请替换示例计数。</p>
  </div>`;
}

function downloadBenchmarkTemplate() {
  const template = JSON.parse(TEMPLATES.report[1]);
  template.benchmark = bench.label;
  template.task_suite = suiteHint(bench).split(' / ')[0];
  for (const row of Object.values(template.groups)) {
    row.suite_scores = Object.fromEntries(bench.columns.map(c => [c.key, null]));
  }
  for (const pair of Object.values(template.paired_comparisons)) {
    pair.validation = {status:'SUMMARY_ONLY'};
  }
  downloadTextFile(`closed_loop_${bench.id}_template.json`, JSON.stringify(template, null, 2) + '\n');
}

function analysisOptions() {
  const list = [], catalog = boardData.suite_catalog;
  const reports = new Map(boardData.reports.map(r => [r.report_id,r]));
  for (const tab of catalog.tabs) {
    const seen = new Set();
    for (const row of tab.rows) {
      const ids = [row.detail_report_id,row.baseline_report_id];
      if (tab.group !== 'populated') {
        for (const score of Object.values(row.suite_scores)) ids.push(score.detail_report_id);
      }
      for (const id of ids) {
        if (!id || seen.has(id)) continue;
        seen.add(id);
        const report = reports.get(id);
        const title = report ? `${report.benchmark} · ${report.n_entries} 方案` : `全 40 任务 · ${num(row.primary_n,0)} 局`;
        const label = tab.group === 'populated' ? title : `${report?.task_set || row.task_set} · ${report?.n_entries || 1} 方案`;
        list.push({id, label: `${row.model} (${label})`, bench:tab.id, model:row.model, taskSet:row.task_set});
      }
    }
  }
  return list;
}

const inTaskSet = r => !taskSet || r.task_set === taskSet;
const scopeLabels = {robodojo_sim42:'仿真 42', robodojo_realeval18:'真机 18', rlbench_18:'18 任务', rlbench_100:'100 任务'};
const activeOptions = () => analysisOptions().filter(o => o.bench === bench.id && (!taskSet || taskSet === o.taskSet));

function renderBoard() {
  const {models} = boardData.suite_catalog;
  const available = models.filter(name => bench.rows.some(r => inTaskSet(r) && r.model === name));
  const open = !bench.rows.length;
  const dropdown = byId('open-benchmarks');
  if (dropdown) {
    dropdown.value = open ? bench.id : '';
    dropdown.classList.toggle('active',open);
  }
  $('scope-filter').hidden = !(bench.task_sets?.length > 1);
  $('scope-select').replaceChildren(...(bench.task_sets || []).map(s => new Option(scopeLabels[s] || s,s)));
  $('scope-select').value = taskSet;
  $('model-select').replaceChildren(new Option('全部',''), ...available.map(m => new Option(m,m)));
  $('model-select').value = model;
  $('model-select').title = model || '全部';
  const options = activeOptions();
  $('analysis-pills').innerHTML = options.map(o => `<button data-report="${esc(o.id)}">${esc(o.label)}</button>`).join('');
  for (const [id,key,value] of [['context-tabs','bench',bench.id],['view-pills','view',view],
    ['analysis-pills','report',activeReportId],['bit-pills','bits',filterBits],['category-pills','category',filterCategory],
    ['calib-pills','calib',filterCalib],['gate-pills','limit',riskLimit]]) activate('#'+id+' button',key,value);
  const count = [filterBits,filterCalib,filterCategory,filterMaxLatMs,filterMaxVramGib].filter(v => v !== '' && v != null).length;
  $('filter-count').hidden = !count;
  $('filter-count').textContent = count ? `(${count})` : '';
  const matrix = view === 'matrix' && !open;
  const filtered = bench.rows.filter(r => inTaskSet(r) && (!model || r.model === model) && rowMatchesFilters(r));
  const rows = matrix ? filtered.map(matrixRow).filter(Boolean) : filtered;
  const names = model ? [model] : searchTerm ? unique(filtered.map(r => r.model)) : models;
  for (const el of all('#analysis-model,#h2h-section,#pareto-section,#fragility-section,#kernel-section')) el.hidden = open || !options.length;
  document.querySelector('.board-card > .toolbar').hidden = open;
  $('board-onboarding').hidden = !open;
  $('board-onboarding').innerHTML = open ? onboarding() : '';
  document.querySelector('.board-foot').hidden = open;
  $('scores').classList.toggle('matrix-mode',matrix);
  $('scores').classList.toggle('schema-mode',open);
  $('matrix-controls').hidden = !matrix;
  $('toggle-ci').parentElement.hidden = matrix;
  $('shared-note').textContent = bench.id === 'libero_plus' && rows.some(r => r.robustness_reference)
    ? '* 传感器噪声来自 833 任务参考集。判定仅使用 6 类扰动的 72 局配对。'
    : [rows.some(r => r.efficiency) && '全 40 任务显存为 L40 稳态值，单任务集为单帧峰值。',
      rows.some(shared) && '† 与 RTN 共用 TinyGEMM 算子参考值。'].filter(Boolean).join(' ');
  renderOverview(rows.filter(r => Number.isFinite(r.primary_sr)));
  if (open) {
    $('scores').tHead.innerHTML = `<tr>${bench.columns.map(c =>
      `<th scope="col">${esc(c.label)}<small><code>${esc(c.key)}</code></small></th>`).join('')}</tr>`;
    $('scores').tBodies[0].replaceChildren();
  } else if (matrix) renderMatrix(rows,names);
  else renderRanking(rows);
  syncLeaderboardUrl();
}

/* The table may span reports. Every chart below uses just one manifest. */
function renderHeadToHead(rep) {
  const entries = rep.entries, fp = entries.find(e => e.is_baseline) || entries[0];
  const options = entries.map(e => `<option value="${esc(e.method_id)}">${esc(shortMethod(e))}</option>`).join('');
  for (const [id,val] of [['h2h-a',h2hA],['h2h-b',h2hB]]) {
    byId(id).innerHTML = options;
    byId(id).value = val;
  }
  $('h2h-presets').innerHTML = entries.filter(e => e !== fp).map(e =>
    `<button class="quick-chip ${h2hA === fp.method_id && h2hB === e.method_id ? 'active' : ''}" data-pair="${esc(e.method_id)}">FP16 / ${esc(shortMethod(e))}</button>`).join('');
  const c = compareMethodsLocal(rep,h2hA,h2hB);
  const host = $('h2h-card');
  if (!c?.n) {
    host.innerHTML = empty('请选择有配对数据的方案。仅有汇总时可与 FP16 对比。');
    return;
  }
  const delta = (c.bOk-c.aOk)/c.n;
  const p = c.pValue ?? exactMcnemarP(c.n10,c.n01);
  const status = rep.episodes_suite ? `LIBERO-Long · ${c.n} 局配对` :
    !c.exact ? `${c.n} 局汇总` : `${c.n}/${rep.episodes_manifest.length} 局配对`;
  const list = c.buckets[h2hBucket];
  host.innerHTML = `<div class="h2h-summary">
    <strong>Δ ${signedPp(delta)} pp</strong> · <span>退化 ${c.n10} 局</span> · <span>新增 ${c.n01} 局</span> ·
    <span>McNemar p ${p < 0.001 ? '&lt; 0.001' : '= '+num(p,3)}</span><small>${status}</small>
    </div><div class="h2h-bar-wrap">
    <div class="pair-rates"><span><b>A</b>${esc(shortMethod(c.ea))}<strong>${pct(c.aOk/c.n)}</strong>${c.aOk}/${c.n}</span>
    <span><b>B</b>${esc(shortMethod(c.eb))}<strong>${pct(c.bOk/c.n)}</strong>${c.bOk}/${c.n}</span></div>
    ${pairedBar(c,true)}
    <div class="buckets">${['n10','n01','n00','n11'].map(k =>
      `<button data-bucket="${k}" aria-pressed="${k===h2hBucket}"><i class="sq sq-${({n10:'lost',n01:'gain',n00:'none',n11:'both'})[k]}"></i>
       ${groups[k][0]} <strong>${c[k]} 局</strong></button>`).join('')}</div>
    </div><div class="pair-episodes">${list.map(ep => {
      const recorded = [h2hA,h2hB].every(id => rep.method_outcomes[id][ep.sample_id].video);
      const square = method => `<i class="sq ${rep.method_outcomes[method][ep.sample_id].ok ? 'sq-both' : 'sq-none'}"></i>`;
      return `<a href="${replayUrl(rep,ep.sample_id,h2hA,h2hB,h2hBucket)}"><strong>任务 ${ep.task_id} · 第 ${ep.episode_idx} 局</strong>
        <span>${esc(ep.task_description)}</span><span>A ${square(h2hA)} <span class="nowrap">B ${square(h2hB)}</span></span>
        <span>${recorded ? (rep.report_id === FEATURED_REPORT ? '▶ 3D 与录像' : '▶ 录像与动作序列') : '查看详情 →'}</span></a>`;
    }).join('') || empty(c.exact ? '这一组没有记录。' : '报告未附逐局明细。')}</div>`;
}

function niceTicks(min, max, count = 5) {
  const step = (max-min)/count;
  const unit = 10 ** Math.floor(Math.log10(step || 1));
  const gap = [1,2,5,10].map(v => v*unit).find(v => v >= step);
  const first = Math.floor(min/gap);
  return Array.from({length: Math.ceil(max/gap)-first+1},(_,i) => +((i+first)*gap).toPrecision(10));
}
function renderCostPareto(rep) {
  activate('#pareto-axis button','axis',paretoAxis);
  const full = Boolean(rep.episodes_suite);
  const titles = {
    peak_vram:full ? '稳态显存 (GiB)' : '峰值显存 (GiB)',
    kernel_p95:full ? '单次查询 P95 (ms)' : '每步延迟 P95 (ms)',
    weights:'静态权重体积 (GiB)', query_p50:full ? '平均查询耗时 (ms)' : '闭环查询耗时 P50 (ms)'
  };
  for (const item of all('#pareto-axis button')) item.textContent = titles[item.dataset.axis];
  const cost = costs[paretoAxis], rows = rep.entries.filter(e => Number.isFinite(cost(e)) && Number.isFinite(e.sr));
  const host = $('pareto-svg-host'), note = $('pareto-unmeasured');
  note.hidden = true;
  if (!rows.length) {
    host.innerHTML = empty('这个模型还没有该项实测数据。');
    return;
  }
  const ticks = niceTicks(0,Math.max(...rows.map(cost)) || 1);
  const yTicks = niceTicks(Math.max(0,Math.min(...rows.map(e => e.sr*100))-4),100);
  const R = 774, PW = R-55, minGap = 34;
  const bottom = Math.max(302, 50 + (rows.length-1)*minGap);
  const X = e => 55 + cost(e)/ticks.at(-1)*PW;
  const Y = v => 30 + (100-v)/(100-yTicks[0])*(bottom-30);
  const fp = rows.find(e => e.is_baseline);
  const frontier = [];
  for (const r of [...rows].sort((a,b) => cost(a)-cost(b) || b.sr-a.sr)) {
    if (['pass','baseline'].includes(gateFor(r).status) && r.sr > (frontier.at(-1)?.sr ?? -1)) frontier.push(r);
  }
  const stairs = frontier.length ? `M${X(frontier[0])} ${Y(frontier[0].sr*100)}${frontier.slice(1).map(e => ` H${X(e)} V${Y(e.sr*100)}`).join('')} H${R}` : '';

  // Keep the frontier at its measured coordinates. Fan out colliding markers first
  // along the cost axis to preserve success rates wherever possible.
  const points = [];
  for (const e of unique([...frontier,...rows])) {
    const x = X(e), y = Y(e.sr*100);
    const free = ([cx,cy]) => cx >= 55 && cx <= R && cy >= 24 && cy <= bottom &&
      points.every(p => Math.hypot(cx-p.x,cy-p.y) >= 17);
    let pos = [x,y];
    for (let d = 18; !free(pos); d += 18) {
      pos = [[x+d,y],[x-d,y],[x,y-d],[x,y+d]].find(free) || pos;
    }
    points.push({e,x:pos[0],y:pos[1]});
  }
  points.sort((a,b) => a.y-b.y || b.x-a.x);
  let last = 30-minGap;
  for (const p of points) last = p.labelY = Math.max(p.y,last+minGap);
  last = bottom+minGap;
  for (const p of [...points].reverse()) last = p.labelY = Math.min(p.labelY,last-minGap);

  const unit = ['weights','peak_vram'].includes(paretoAxis) ? 'GiB' : 'ms';
  const missing = rep.entries.filter(e => !rows.includes(e)).map(shortMethod);
  const references = rows.filter(r => shared(r) && ['peak_vram','kernel_p95'].includes(paretoAxis));
  const limit = Math.round(riskLimit*100);
  const legend = [['baseline','FP16'],['pass',`通过 (≤${limit}%)`],['fail',`退化超 ${limit}%`]];
  if (rows.some(r => gateFor(r).status === 'insufficient')) legend.push(['insufficient','基线 0 胜局']);
  note.hidden = !missing.length && !references.length;
  note.textContent = [missing.length ? '未实测：'+missing.join('、') : '', references.length ? '† 共用 RTN W4 算子实测：'+references.map(shortMethod).join('、') : ''].filter(Boolean).join('　');
  host.innerHTML = `<svg class="story-svg pareto-chart" viewBox="0 0 1050 ${bottom+60}" role="group" aria-label="资源—成功率 Pareto 前沿">
    ${yTicks.filter(t => t<=100).map(t => `<path d="M55 ${Y(t)}h${PW}" stroke="var(--divider)"/><text class="ax" x="45" y="${Y(t)+4}" text-anchor="end">${t}%</text>`).join('')}
    <path d="M55 ${bottom}h${PW}" stroke="var(--ink)"/>
    ${ticks.map(t => `<path d="M${55+PW*t/ticks.at(-1)} ${bottom}v5" stroke="var(--ink)"/><text class="ax" x="${55+PW*t/ticks.at(-1)}" y="${bottom+21}" text-anchor="middle">${t}</text>`).join('')}
    <text class="ax" x="${R}" y="${bottom+45}" text-anchor="end">${titles[paretoAxis]} →</text>
    <text class="ax" x="55" y="16">成功率 ↑</text>
    ${fp ? `<path d="M55 ${Y(fp.sr*100)}h${PW}" stroke="var(--ink-3)" stroke-dasharray="5 4"/>` : ''}
    ${stairs ? `<path d="${stairs} V${bottom} H${X(frontier[0])} Z" fill="var(--s-good)" fill-opacity=".05"/>
      <path class="frontier" d="${stairs}" stroke="var(--s-good)" fill="none" stroke-width="2.25" stroke-linejoin="round"/>` : ''}
    <defs><mask id="leader-clearance" maskUnits="userSpaceOnUse" x="0" y="0" width="1050" height="${bottom+60}">
      <rect width="100%" height="100%" fill="white"/>
      ${stairs ? `<path d="${stairs}" stroke="black" stroke-width="7" fill="none"/>` : ''}
      ${points.map(p => `<circle cx="${p.x}" cy="${p.y}" r="9"/>`).join('')}
    </mask></defs>
    ${points.map(({e,x,y,labelY},i) => {
      const gate = gateFor(e);
      const elbow = x + 16 + i%6*4;
      const above = points[i+1]?.y === y || labelY < y || y > bottom-16;
      const bend = y + (above ? -1 : 1) * (11 + i%3*2);
      const label = esc(shortMethod(e)) + (references.includes(e) ? ' †' : '');
      const values = `${num(cost(e),2)} ${unit} · ${pct(e.sr,2)}`;
      return `<a class="pareto-item" href="${methodUrl(e)}">
        <title>${label} · ${values} · ${gate.label} · ${esc(gate.tip)}</title>
        <polyline class="leader" points="${x},${y} ${elbow},${bend} 832,${labelY}" mask="url(#leader-clearance)"/>
        <circle class="pareto-point" cx="${x}" cy="${y}" r="${frontier.includes(e) ? 6.5 : 5.5}" fill="${tones[gate.status]}"/>
        <text class="lab" x="840" y="${labelY-2}">${label}</text>
        <text class="sub" x="840" y="${labelY+12}">${values}</text></a>`;
    }).join('')}
    </svg><div class="legend-inline">${legend.map(([k,v]) =>
      `<span class="decision ${k}"><i></i>${v}</span>`).join('')}</div>`;
}

function renderFragility(rep) {
  const base = rep.entries.find(e => e.is_baseline);
  const variant = h2hB === base?.method_id ? h2hA : h2hB;
  const rows = [...rep.task_breakdown || []].filter(t => t.methods[variant] && t.fp_sr != null);
  const lost = t => t.methods[variant].n10;
  rows.sort((a,b) => fragilitySort === 'fp' ? a.fp_sr-b.fp_sr : lost(b)-lost(a));
  const host = $('fragility-host');
  const group = rows[0]?.group_by;
  $('fragility-title').textContent = group === 'suite' ? '各任务集退化分布' : group === 'perturbation' ? '环境扰动鲁棒性' : '分任务退化分布';
  $('fragility-sub').innerHTML = `<span class="chart-legend"><span class="lg"><i class="lg-ring"></i>FP16</span>
    <span class="lg"><i class="lg-dot"></i>${esc(shortMethod(rep.entries.find(e => e.method_id === variant)))}</span>
    <span class="lg"><i class="lg-tick"></i>其他方案</span><span>▶ 退化回放</span></span>`;
  activate('#fragility-sort button','sort',fragilitySort);
  if (!rows.length || !base) {
    host.innerHTML = empty('暂无逐局配对记录。');
    return;
  }
  const ticks = [0,25,50,75,100];
  host.innerHTML = `<div class="frag-row"><strong>${group === 'suite' ? '任务集' : group === 'perturbation' ? '环境扰动' : '任务'}</strong>
    <div class="axis-labels">${ticks.map(x => `<span>${x}%</span>`).join('')}</div><span>FP16 · 退化</span></div>`+
    rows.map(t => {
      const r = t.methods[variant], x = 100*t.fp_sr+'%', y = 100*r.sr+'%';
      const same = Math.abs(r.sr - t.fp_sr) < 1e-9;
      const color = same ? 'var(--ink-2)' : r.sr < t.fp_sr ? groups.n10[1] : groups.n01[1];
      const sid = r.n10_sample_ids?.[0];
      return `<div class="frag-row"><div>${esc(t.label)} <small>${esc(t.subtitle || '')}</small></div>
        <svg width="100%" height="44" overflow="visible">
        ${ticks.map(tick => `<line x1="${tick}%" x2="${tick}%" y1="2" y2="42" stroke="${tick === 0 ? 'var(--line)' : 'var(--divider)'}"/>`).join('')}
        ${Object.entries(t.methods).filter(([id]) => id!==variant && id!==base.method_id).map(([id,m]) =>
          `<rect x="${100*m.sr}%" y="17" width="1.5" height="10" fill="var(--plot-axis)"><title>${esc(prettyMethod(id))} ${pct(m.sr)}</title></rect>`).join('')}
        <line x1="${x}" x2="${y}" y1="22" y2="22" stroke-width="2.5" stroke="${color}" stroke-opacity=".55"/>
        <circle cx="${y}" cy="22" r="5" fill="${color}" stroke="var(--card)" stroke-width="1.25"><title>${pct(r.sr)}</title></circle>
        <circle cx="${x}" cy="22" r="5" stroke="var(--ink-2)" stroke-width="1.75" fill="${same ? 'none' : 'var(--card)'}"><title>FP16 ${pct(t.fp_sr)}${same ? ' · 与量化方案相同' : ''}</title></circle>
        ${same ? `<circle cx="${x}" cy="22" r="2.25" fill="${color}"/>` : ''}</svg>
        <span title="FP16 成功 ${t.fp_ok} 局，量化后其中 ${r.n10} 局失败">FP16 ${pct(t.fp_sr,0)} · 退化 ${r.n10}/${t.fp_ok}</span>
        <span>${sid ? `<a title="查看退化" href="${replayUrl(rep,sid,base.method_id,variant,'n10')}">▶</a>` : ''}</span></div>`;
    }).join('');
}

function renderKernelBreakdown() {
  const kernels = boardData.kernels.filter(k => k.batch_size === 1);
  const baseline = boardData.suite_catalog.tabs[0].rows.filter(r => r.efficiency);
  const options = new Map(kernels.map(k => [k.model_family,k.model+' · 单帧']));
  for (const r of baseline) options.set(r.baseline_report_id,r.model+' · 全 40 任务');
  $('kernel-model-tabs').innerHTML = [...options].map(([k,name]) =>
    `<button data-kernel="${esc(k)}">${esc(name)}</button>`).join('');
  activate('#kernel-model-tabs button','kernel',kernelModelFamily);
  const full = baseline.filter(r => r.baseline_report_id === kernelModelFamily);
  const rows = full.length ? full : kernels.filter(k => k.model_family === kernelModelFamily);
  const base = rows.find(k => k.is_baseline || k.kernel_id === 'fp16');
  const host = $('kernel-host');
  const latency = r => r.efficiency?.query_ms ?? r.p50_ms;
  const p95 = r => r.efficiency?.query_p95_ms ?? r.p95_ms;
  const memory = r => r.peak_vram_mib / 1024;
  if (!base) {
    $('kernel-sub').textContent = '';
    host.innerHTML = empty('当前模型没有可比较的推理实测。');
    return;
  }
  $('kernel-sub').textContent = full.length
    ? `${base.hardware} · 全 40 任务（2,000 局）· 单次查询延迟与稳态显存`
    : `${base.device} · 单帧推理 (batch = 1) · 每步延迟与峰值显存`;
  const ms = niceTicks(0, Math.max(...rows.map(r => p95(r) || latency(r))) || 1);
  const mem = niceTicks(0, Math.max(...rows.map(memory)) || 1);
  const axis = (x,ticks,label) => `<text class="ttl" x="${x}" y="21">${label}</text>${ticks.map(t =>
    `<text class="ax" x="${x+t/ticks.at(-1)*265}" y="49" text-anchor="middle">${t}</text>
     <path d="M${x+t/ticks.at(-1)*265} 58 v${rows.length*53}" stroke="${t ? 'var(--divider)' : 'var(--plot-axis)'}"/>`).join('')}`;
  const w = n => 265*n/ms.at(-1), g = n => 265*n/mem.at(-1);
  const note = full.length ? '平均查询延迟 · 细线 P95 · NVML 稳态显存' : '延迟 P50 · 细线 P95 · 深色为权重显存';
  host.innerHTML = `<svg class="story-svg" viewBox="0 0 1100 ${rows.length*53+76}" role="img" aria-label="推理延迟与显存">
    ${axis(160,ms,full.length?'单次查询 (ms)':'每步延迟 (ms)')}${axis(695,mem,full.length?'稳态显存 (GiB)':'峰值显存 (GiB)')}
    ${rows.map((k,i) => {
      const ratio = latency(k)/latency(base);
      const label = ratio === 1 ? '' : `　${ratio>1?'慢':'快'} ${num(Math.max(ratio,1/ratio),2)}×`;
      const end = 160 + w(latency(k)), tip = 160 + w(p95(k));
      return `<g class="precision-${precisionOf(k)}" transform="translate(0 ${i*53+83})"><text class="lab" y="4">${esc(k.method_label || prettyMethod(k.kernel_id))}</text>
        <rect x="160" width="${w(latency(k))}" y="-6" height="12" rx="2" fill="var(--fill)"/>
        ${p95(k) == null ? '' : `<path d="M${end} 0 H${tip} M${tip} -5 v10" stroke="var(--ink)" stroke-width="1.25"><title>P95 ${num(p95(k))} ms</title></path>`}
        <text class="lab" x="443" y="4">${num(latency(k),1)} ms<tspan fill="${ratio>1?'var(--s-bad)':'var(--s-good)'}">${label}</tspan></text>
        <rect x="695" y="-6" width="${g(memory(k))}" height="12" rx="2" fill="${full.length ? 'var(--fill)' : 'var(--plot-axis)'}"/>
        ${k.weights_mib ? `<rect x="695" y="-6" width="${g(k.weights_mib/1024)}" height="12" rx="2" fill="var(--stroke)"><title>权重 ${num(k.weights_mib/1024,2)} GiB</title></rect>` : ''}
        <text class="lab" x="978" y="4">${num(memory(k),2)} GiB</text></g>`;
    }).join('')}
    <path d="M${160+w(latency(base))} 58 v${rows.length*53}" stroke="var(--ink-3)" stroke-dasharray="4 3"/>
    </svg><p>${note} · 虚线为 FP16 基线</p>`;
}

function drawAnalysis() {
  if (!analysisReport) return;
  renderHeadToHead(analysisReport);
  renderFragility(analysisReport);
  renderCostPareto(analysisReport);
  renderKernelBreakdown();
  syncLeaderboardUrl();
}
async function selectReport(id, query = new URLSearchParams()) {
  activeReportId = id;
  analysisReport = null;
  const rep = await getReportDetail(id);
  if (id !== activeReportId || $('leaderboard').hidden || !rep?.entries.length) return;
  const pick = key => rep.entries.find(e => e.method_id === query.get(key))?.method_id;
  h2hA = pick('a') || rep.entries.find(e => e.is_baseline)?.method_id || rep.entries[0]?.method_id;
  h2hB = pick('b') || rep.entries.find(e => ['rtn','rtn_uniform'].includes(e.canonical_id))?.method_id;
  if (!h2hB || h2hA === h2hB) h2hB = rep.entries.find(e => e.method_id !== h2hA)?.method_id || '';
  h2hBucket = Object.hasOwn(groups,query.get('bucket')) ? query.get('bucket') : 'n10';
  kernelModelFamily = rep.episodes_suite ? rep.report_id : rep.entries[0]?.model_family;
  analysisReport = rep;
  renderBoard();
  drawAnalysis();
}
async function loadLeaderboardView(query, rev) {
  const card = $('board-card-root'), loading = $('board-loading');
  card.setAttribute('aria-busy','true');
  loading.replaceChildren();
  const timer = setTimeout(() => {
    if (rev === routeRevision) precisionLattice(loading).append('正在载入评测数据…');
  }, 120);
  try {
    const data = await api('leaderboard');
    if (rev !== routeRevision) return;
    boardData = data;
    if (!readOnly) {
      reportCache.clear();
      doctorCache.clear();
    }
  } finally {
    clearTimeout(timer);
    if (rev === routeRevision) {
      loading.replaceChildren();
      card.setAttribute('aria-busy','false');
    }
  }
  const {tabs, models} = boardData.suite_catalog;
  const context = boardData.contexts.find(c => c.context_id === query.get('ctx'));
  const reportId = query.get('report') || context?.report_id;
  const requested = analysisOptions().find(o => o.id === reportId);
  const id = query.get('bench');
  bench = tabs.find(b => b.id === (id === 'libero_long' ? 'libero' : id)) ||
    tabs.find(b => b.id === requested?.bench) || tabs.find(b => b.rows.length) || tabs[0];
  view = query.get('view') === 'matrix' ? 'matrix' : 'table';
  $('board-search').value = searchTerm = query.get('q') || '';
  matrixMetric = all('#matrix-metrics button').find(b => b.dataset.metric === query.get('metric'))?.dataset.metric || 'sr';
  overviewPage = Math.max(0,(parseInt(query.get('page'),10) || 1) - 1);
  const scopes = bench.task_sets || [];
  const preferred = query.get('task_set') || requested?.taskSet;
  taskSet = scopes.includes(preferred) ? preferred : scopes[0] || '';
  model = models.find(name => name === query.get('models') && bench.rows.some(r => r.model === name && inTaskSet(r))) || '';
  const current = activeOptions().filter(o => !model || model === o.model);
  activeReportId = (current.find(o => o.id === reportId) || current[0])?.id;
  analysisReport = null;
  matrixSuite = bench.id === 'libero' && bench.columns.some(c => c.key === query.get('suite')) ? query.get('suite') : '';
  const category = query.get('category');
  filterCategory = all('#category-pills button').some(b => b.dataset.category === category) ? category : '';
  filterBits = query.get('bits') || '';
  filterCalib = query.get('calib') || '';
  filterMaxVramGib = query.has('vram') ? +query.get('vram') : null;
  filterMaxLatMs = query.has('lat') ? +query.get('lat') : null;
  $('filter-vram-gib').value = filterMaxVramGib ?? '';
  $('filter-lat-ms').value = filterMaxLatMs ?? '';
  sortField = Object.hasOwn(sortValues,query.get('sort')) ? query.get('sort') : '';
  sortDir = Number(query.get('dir')) === 1 ? 1 : -1;
  paretoAxis = Object.hasOwn(costs,query.get('axis')) ? query.get('axis') : 'peak_vram';
  renderIntro();
  renderBenchmarkTabs(tabs);
  showHero(rev).catch(e => { if (rev === routeRevision) notice(e.message); });
  renderBoard();
  if (activeReportId) await selectReport(activeReportId,query);
  if (rev !== routeRevision) return;
  watchReports(rev, boardData.reports, async () => {
    const data = await api('leaderboard');
    if (rev !== routeRevision) return;
    boardData = data;
    bench = data.suite_catalog.tabs.find(t => t.id === bench.id);
    renderIntro();
    renderBenchmarkTabs(data.suite_catalog.tabs);
    renderBoard();
    const options = activeOptions().filter(o => !model || o.model === model);
    const current = options.find(o => o.id === activeReportId) || options[0];
    if (current) await selectReport(current.id, new URLSearchParams(location.hash.split('?')[1]));
  });
  const focus = query.get('focus');
  if (rev === routeRevision && focus) (focus === 'matrix' ? $('context-tabs') : byId(focus+'-section'))?.scrollIntoView();
}

function chooseContext({bench:benchmark, scope, model:base}) {
  if (benchmark) {
    bench = boardData.suite_catalog.tabs.find(b => b.id === benchmark);
    taskSet = bench.task_sets?.[0] || '';
    matrixSuite = '';
    $('scores').parentElement.scrollLeft = 0;
  }
  if (scope) taskSet = scope;
  if (base != null) model = base;
  if (model && bench.rows.length && !bench.rows.some(r => inTaskSet(r) && r.model === model)) model = '';
  const next = activeOptions().find(o => !model || o.model === model)?.id;
  if (next !== activeReportId) {
    if (next) selectReport(next).catch(e => notice(e.message));
    else {
      activeReportId = '';
      analysisReport = null;
    }
  }
  overviewPage = 0;
  renderBoard();
}
$('context-tabs').onchange = e => chooseContext({bench:e.target.value});
$('scope-select').onchange = e => chooseContext({scope:e.target.value});
$('model-select').onchange = e => chooseContext({model:e.target.value});
$('board-search').oninput = e => {
  searchTerm = e.target.value.trim();
  overviewPage = 0;
  renderBoard();
};

$('leaderboard').addEventListener('click', event => {
  const target = event.target;
  const row = target.closest('.clickable-row');
  if (row && !target.closest('a')) location.hash = row.querySelector('a').hash;
  const button = target.closest('button');
  if (!button) return;
  const d = button.dataset;
  if (d.bench || 'model' in d) return chooseContext(d);
  if ('page' in d) return changePage(+d.page);
  if (d.report) return selectReport(d.report).catch(e => notice(e.message));
  if (d.view) view = d.view;
  else if (d.metric) matrixMetric = d.metric;
  else if ('suite' in d) matrixSuite = d.suite;
  else if ('category' in d) filterCategory = d.category;
  else if ('bits' in d) filterBits = d.bits;
  else if ('calib' in d) filterCalib = d.calib;
  else if (d.limit) {
    riskLimit = Number(d.limit);
    if (heroSample) $('hero-open-replay').href = recordingUrl(heroSample);
  } else if ('clear' in d) {
    $('board-search').value = searchTerm = model = '';
    return resetFilters();
  } else if ('template' in d) return downloadBenchmarkTemplate();
  else if (d.field) {
    sortDir = (sortField || 'sr') === d.field ? -sortDir : ['sr','delta'].includes(d.field) ? -1 : 1;
    sortField = d.field;
  } else if (d.axis) paretoAxis = d.axis;
  else if (d.sort) fragilitySort = d.sort;
  else if (d.kernel) kernelModelFamily = d.kernel;
  else if (d.bucket) h2hBucket = d.bucket;
  else if (d.pair) {
    h2hA = analysisReport.entries.find(e => e.is_baseline)?.method_id || analysisReport.entries[0].method_id;
    h2hB = d.pair;
    h2hBucket = 'n10';
  } else if (button.id === 'h2h-swap') [h2hA,h2hB] = [h2hB,h2hA];
  else return;
  if ('category' in d || 'bits' in d || 'calib' in d || 'suite' in d) overviewPage = 0;
  if (!button.closest('.story-section')) renderBoard();
  if (button.closest('.story-section') || d.limit) drawAnalysis();
});

$('h2h-a').onchange = $('h2h-b').onchange = e => {
  if ($('h2h-a').value === $('h2h-b').value) [h2hA,h2hB] = [h2hB,h2hA];
  else if (e.target.id === 'h2h-a') h2hA = e.target.value;
  else h2hB = e.target.value;
  h2hBucket = 'n10';
  drawAnalysis();
};
function updateBudgetFilter() {
  overviewPage = 0;
  filterMaxVramGib = $('filter-vram-gib').value === '' ? null : +$('filter-vram-gib').value;
  filterMaxLatMs = $('filter-lat-ms').value === '' ? null : +$('filter-lat-ms').value;
  renderBoard();
}
$('filter-vram-gib').oninput = $('filter-lat-ms').oninput = updateBudgetFilter;
function resetFilters() {
  filterBits = filterCalib = filterCategory = '';
  $('filter-vram-gib').value = $('filter-lat-ms').value = '';
  updateBudgetFilter();
}
$('filter-reset').onclick = resetFilters;
$('toggle-ci').onchange = e => {showCi = e.target.checked; renderBoard();};
$('export-csv').onclick = () => {
  const csv = all('tr:not(.no-results, .group-tr)',$('scores')).map(row => [...row.cells].map(cell => {
    // Category badges explain the method visually and must not alter its CSV name.
    const label = cell.querySelector('a')?.textContent ?? (cell.querySelector('.vla-badge') ? cell.firstChild.textContent : cell.innerText);
    const value = label.replace(/[↑↓↕]/g,'').trim().replaceAll('"','""');
    return '"' + (/^[=+@-]/.test(value) ? "'" : '') + value + '"';
  }).join(',')).join('\r\n');
  downloadTextFile('embodiq-'+bench.benchmark_id+'.csv','\ufeff'+csv,'text/csv');
};


/* Method diagnostics */
function renderRankSlopeSvg(isoRank,resRank) {
  const names = unique([...isoRank.keys(),...resRank.keys()]);
  if (!names.length) return empty('暂无排名记录。');
  const y = rank => 34+rank*22;
  const shift = n => (resRank.get(n) ?? isoRank.get(n)) - (isoRank.get(n) ?? resRank.get(n));
  const height = y(Math.max(...isoRank.values(),...resRank.values()))+22;
  return `<div class="table-wrap"><svg class="layer-svg" width="820" height="${height}" viewBox="0 0 820 ${height}" role="img" aria-label="单层排名与恢复收益排名对比">
    <text class="ttl" x="250" y="18" text-anchor="end">单层量化误差排名</text><text class="ttl" x="570" y="18">全部量化后的恢复收益排名</text>
    ${names.sort((a,b) => Math.abs(shift(a))-Math.abs(shift(b))).map(n => {
      const ir = isoRank.get(n), rr = resRank.get(n), d = shift(n);
      const major = Math.abs(d)>=6, color = major ? (d>0 ? 'var(--s-bad)' : 'var(--o-gain)') : 'var(--line)';
      return `<g class="slope-choice" data-rank-layer="${esc(n)}" tabindex="0" role="button" aria-label="切换 ${esc(shortLayer(n))} BF16 保留"><title>${esc(n)} · #${ir ?? '—'} → #${rr ?? '—'}</title>
        ${ir && rr ? `<line x1="262" x2="558" y1="${y(ir)}" y2="${y(rr)}" stroke="${color}" stroke-width="${major?2:1}" stroke-linecap="round"/>` : ''}
        ${ir ? `<text x="250" y="${y(ir)+4}" text-anchor="end"${major ? ' class="lab"' : ''}>${esc(shortLayer(n))}<tspan class="ax" dx="8">#${ir}</tspan></text>` : ''}
        ${rr ? `<text x="570" y="${y(rr)+4}"${major ? ' class="lab"' : ''}><tspan class="ax">#${rr}</tspan><tspan dx="8">${esc(shortLayer(n))}</tspan>${major ? `<tspan dx="6" fill="${color}" font-weight="600">${d>0?'↓':'↑'}${Math.abs(d)}</tspan>` : ''}</text>` : ''}</g>`;
    }).join('')}</svg></div><p class="chart-legend"><span class="lg"><span class="dot-q">●</span>被高估，可以量化</span><span class="lg"><span class="dot-fp">●</span>被低估，建议保留</span><span class="lg">灰线：排名变化不到 6 位</span></p>`;
}
function renderInteractionHeatmapSvg(sel) {
  const matrix = Object.values(sel.diagnostics?.scenes || {})[0]?.interactions || {};
  const names = sel.diagnostics?.top_k || Object.keys(matrix);
  const cells = [];
  names.forEach((a,i) => names.slice(0,i).forEach((b,j) => {
    const value = matrix[a]?.[b] ?? matrix[b]?.[a];
    if (Number.isFinite(value)) cells.push({i,j,value});
  }));
  if (!cells.length) return empty('暂无交互记录。');
  const max = Math.max(...cells.map(c => Math.abs(c.value)));
  const neg = cells.filter(c => c.value<0).length, pos = cells.filter(c => c.value>0).length;
  const caption = neg === cells.length && neg === names.length*(names.length-1)/2
    ? `Top-${names.length} 高敏层两两之间都是负交互（蓝色）：一起量化时，误差会部分抵消。`
    : `实测 ${cells.length} 对层：${neg} 对负交互（蓝色），${pos} 对正交互（红色），${cells.length-neg-pos} 对为零。`;
  const size = 60*names.length+132;
  return `<div class="table-wrap"><svg class="layer-svg heatmap" width="${size+48}" height="${size+50}" viewBox="0 0 ${size+48} ${size+50}" role="img" aria-label="跨层交互热力图">
    <defs><linearGradient id="heat-scale"><stop stop-color="var(--heat-low)"/><stop offset=".5" stop-color="var(--heat-center)"/><stop offset="1" stop-color="var(--heat-high)"/></linearGradient></defs>
    ${names.map((n,i) => `<text x="101" y="${127+i*60}" text-anchor="end">${esc(shortLayer(n))}</text>
      <text class="ax" transform="translate(${138+i*60} 86) rotate(-45)">${esc(shortLayer(n))}</text>
      <rect x="${111+i*60}" y="${94+i*60}" width="58" height="58" rx="4" fill="none" stroke="var(--line)" stroke-dasharray="3 3"/>`).join('')}
    ${cells.map(({i,j,value}) => {
      const t = Math.abs(value)/(max || 1);
      return `<g transform="translate(${111+j*60} ${94+i*60})">
        <rect width="58" height="58" rx="4" fill="var(--heat-center)"/>
        <rect width="58" height="58" rx="4" fill="${value<0?'var(--heat-low)':'var(--heat-high)'}" opacity="${t}"/>
        <text x="29" y="33" text-anchor="middle" fill="${t>.8?'var(--heat-strong-ink)':'var(--heat-ink)'}" font-weight="500">${num(value,2)}</text></g>`;
    }).join('')}
    <g transform="translate(${size/2-80} ${size-10})"><rect width="160" height="8" rx="4" fill="url(#heat-scale)"/>
      <text class="ax" y="26">−${num(max,2)}</text><text class="ax" x="80" y="26" text-anchor="middle">0</text><text class="ax" x="160" y="26" text-anchor="end">+${num(max,2)}</text></g>
    </svg></div><p>${caption}</p>`;
}
function renderDriftDumbbellSvg(sel) {
  for (const [method,data] of Object.entries(sel.methods || {})) {
    for (const [scene,values] of Object.entries(data.drift || {})) {
      const fp = sel.fp_drift?.[scene] || sel.fp_drift?.[scene.replace(method+'_','fp_')];
      if (!fp) continue;
      const rows = Object.entries(values).map(([name,v]) => ({name,fp:fp[name]?.max_ratio,q:v.max_ratio}))
        .filter(r => Number.isFinite(r.fp) && Number.isFinite(r.q))
        .sort((a,b) => Math.max(b.fp,b.q)-Math.max(a.fp,a.q)).slice(0,12);
      if (!rows.length) continue;
      const ticks = niceTicks(0,Math.max(1,...rows.map(r => Math.max(r.fp,r.q))));
      const X = v => 150+v/ticks.at(-1)*420;
      const high = rows.find(r => r.fp>=r.q && r.fp>1);
      const qName = prettyMethod(method);
      const h = 56+rows.length*30;
      return `<h3>${rows.some(r => r.fp>1) ? 'FP16 本身也会超出校准范围。' : '闭环激活范围'}</h3>
        <p>闭环运行时的激活最大值 ÷ 校准集最大值 · ${esc(prettyScene(scene))}</p>
        <p class="chart-legend"><span class="lg"><i class="lg-ring"></i>FP16</span><span class="lg"><i class="lg-dot ink"></i>${esc(qName)} 量化后</span><span class="lg"><i class="lg-dash"></i>1.0× = 校准集最大值</span></p>
        <div class="table-wrap"><svg class="layer-svg" width="820" height="${h}" viewBox="0 0 820 ${h}" role="img" aria-label="闭环激活范围">
        ${ticks.map(t => `<text class="ax" x="${X(t)}" y="18" text-anchor="middle">${num(t)}×</text><path d="M${X(t)} 28 v${rows.length*30}" stroke="var(--divider)"/>`).join('')}
        <text class="ttl" x="680" y="18" text-anchor="end">FP16</text><text class="ttl" x="800" y="18" text-anchor="end">量化后</text>
        <path d="M${X(1)} 28 v${rows.length*30}" stroke="var(--ink-3)" stroke-dasharray="4 3"/>
        ${rows.map((r,i) => `<g transform="translate(0 ${46+i*30})"><title>${esc(r.name)}</title>
          <text y="4">${esc(shortLayer(r.name))}</text>
          <line x1="${X(r.fp)}" x2="${X(r.q)}" stroke="var(--line)" stroke-width="2"/>
          <circle cx="${X(r.q)}" r="4.5" fill="var(--ink-2)"/><circle cx="${X(r.fp)}" r="4.5" fill="var(--card)" stroke="var(--ink-2)" stroke-width="1.75"/>
          <text x="680" y="4" text-anchor="end"${r.fp>=r.q ? ' class="lab" font-weight="600"' : ''}>${num(r.fp,2)}×</text>
          <text x="800" y="4" text-anchor="end"${r.q>r.fp ? ' class="lab" font-weight="600"' : ''}>${num(r.q,2)}×</text></g>`).join('')}
        </svg></div>${high ? `<p>${esc(shortLayer(high.name))} 的 FP16 本身就达到校准最大值的 ${num(high.fp,2)}×，量化后并没有更高。</p>` : ''}`;
    }
  }
  return empty('暂无同一场景的闭环激活记录。');
}

function detailTitle(e) {
  const name = shortMethod(e);
  if (e.is_baseline) return name + ' 全精度基线';
  if (e.method_id === 'rtn_isolated_5pct') return 'RTN-Mixed 单层孤立选层';
  if (name === 'RTN-Mixed') return 'RTN-Mixed 混合精度';
  if (name === 'FP8') return 'FP8 (E4M3)';
  return e.precision === 'custom' ? name : `${name} (${e.precision})`;
}

function suiteSummary(rep, entry) {
  const tab = boardData.suite_catalog.tabs.find(t => t.id === 'libero');
  const row = tab.rows.find(r => r.model === entry.model && r.baseline_report_id &&
    (r.baseline_report_id === rep.report_id ? r.method_id === entry.method_id :
      r.detail_report_id === rep.report_id && r.detail_method_id === entry.method_id));
  if (!row) return '';
  const full = Boolean(rep.episodes_suite);
  const target = full ? methodUrl(row) : link('method', {report:row.baseline_report_id, method:row.method_id, tol:riskLimit});
  const scope = row.primary_n % 40 === 0 ? `40 任务 × ${row.primary_n/40} 初态（共 ${num(row.primary_n,0)} 局）` : `${num(row.primary_n,0)} 局`;
  return `<section class="surface-card suite-strip">
    <div><strong>LIBERO 全 40 任务均值 · ${pct(row.avg_sr,2)}</strong>
      <small>${esc(row.hardware)} · ${scope}${row.budget_bf16 ? ' · '+pct(row.budget_bf16,0)+' BF16' : ''}</small>
      ${!full || row.detail_report_id !== rep.report_id ? `<a href="${target}">${full ? '查看 Long 10 任务与逐层分析' : '查看全 40 任务完整报告'} →</a>` : ''}
    </div>
    ${tab.columns.map(c => {
      const s = row.suite_scores[c.key];
      return `<div><span>${esc(c.label)}</span> <b>${pct(s.sr)}</b><small>成功 ${s.success}/${s.n}${entry.is_baseline ? '' : ' · 退化 '+s.n10}</small></div>`;
    }).join('')}
  </section>`;
}

function selectorComparison(rep, entry) {
  if (!['rtn_fine_5pct','rtn_isolated_5pct'].includes(entry.method_id)) return '';
  const pair = rep.selector_ablation;
  if (!pair && !rep.attached_selector) return '';
  const c = pair?.comparison;
  const diffUrl = pair && methodUrl({report_id:rep.report_id,method_id:pair.fine.method_id},
    {vs:pair.isolated.method_id, sq:'diff', focus:'episodes'});
  return `<article class="surface-card ablation-card">
    <h3>RTN-Mixed 选层策略对比</h3>
    <p>两种策略均保留 5% 的 BF16 参数。单层选层按独立量化误差排序，交互选层按恢复 BF16 后的动作误差降幅排序并校正层间影响。</p>
    ${pair ? `<div class="ablation-grid">${[pair.isolated,pair.fine].map((e,i) =>
      `<a href="${methodUrl({...e,report_id:rep.report_id},{focus:'layers'})}" class="${entry.method_id === e.method_id ? 'chosen' : ''}">
        <strong>${i ? '跨层交互选层' : '单层孤立选层'} 5%</strong>
        <b>${pct(e.sr)} <small>成功率</small></b>
        <span>相对 FP16　退化 n10 <b>${e.n10 ?? '—'}</b>　新增 n01 <b>${e.n01 ?? '—'}</b></span>
      </a>`).join('')}</div>` : ''}
    ${c?.n ? `<div class="ablation-diff"><span>单层 → 交互 · ${c.n} 局中新增 ${c.n01} 局、退化 ${c.n10} 局，净变化 ${signedPp(c.delta_sr)} pp（p = ${num(c.p_value,4)}）。</span>
      <a href="${diffUrl}">查看 ${c.n10+c.n01} 局差异 →</a></div>` : '<p>报告未提供两种选层策略的逐局配对数据。</p>'}
  </article>`;
}

// The frozen baseline has four-suite measurements but no activation probes from that protocol.
function baselineDiagnostics(rep, e) {
  const fp = rep.entries.find(r => r.is_baseline);
  const p = e.paired, res = e.efficiency, ref = fp.efficiency, gate = gateFor(e);
  const low = rep.task_breakdown.reduce((a,b) => a.methods[e.method_id].sr < b.methods[e.method_id].sr ? a : b);
  return {checks:[
    {title:'同初态配对完整性',status:p.n === e.n && gate.status !== 'invalid' ? 'PASS' : 'FAIL',
     evidence:`${p.n} / ${e.n} 局按任务集、任务、局号和完整初态哈希配对。`,fp16_ref:`成功 ${fp.success} / ${fp.n} 局`,
     recommendation:'全 40 任务均值涵盖 4 类任务集共 2,000 局评测；下方逐局矩阵和两两对比展示 Long（10 个长程任务）。'},
    {title:'退化率',status:({pass:'PASS',fail:'FAIL',insufficient:'WARN',invalid:'FAIL'})[gate.status] || 'SKIP',
     evidence:e.is_baseline ? 'FP16 为参照基线。' : gate.tip,fp16_ref:`${fp.success} 局成功，作为退化率的分母。`,
     recommendation:'新增成功与退化分开统计，避免净成功率掩盖单局变化。'},
    {title:'成功率最低的任务集',status:'INFO',
     evidence:`${low.label} 成功率为 ${pct(low.methods[e.method_id].sr)}。`,fp16_ref:`同任务集成功率 ${pct(low.fp_sr)}`,
     recommendation:'在同一任务集内比较各方案的成功率和退化局数，再判断差异是否集中在特定任务。'},
    {title:'推理延迟与显存占用',status:'INFO',
     evidence:`稳态显存 ${num(res.steady_nvml_gib,2)} GiB，平均每个动作 ${num(res.per_action_ms,2)} ms。`,
     fp16_ref:`${num(ref.steady_nvml_gib,2)} GiB · ${num(ref.per_action_ms,2)} ms / 动作`,
     recommendation:`一次查询可以返回多个动作。本方案单次查询平均 ${num(res.query_ms,2)} ms，P95 为 ${num(res.query_p95_ms,2)} ms。`}
  ]};
}


async function loadMethodView(query, rev) {
  if (!boardData) boardData = await api('leaderboard');
  const reportId = query.get('report') || boardData.primary_report_id || boardData.reports?.[0]?.report_id;
  const tolParam = Number(query.get('tol'));
  if ([0.02, 0.05, 0.10].includes(tolParam)) riskLimit = tolParam;

  const [rep, checks] = await Promise.all([getReportDetail(reportId),
    reportId?.startsWith('baseline_') ? null : getDoctor(reportId).catch(() => null)]);
  if (rev !== routeRevision) return;
  if (!rep || !rep.entries?.length) {
    $('method-detail-root').innerHTML = empty('未找到对应实验报告。');
    return;
  }

  const entries = rep.entries;
  const videoBaseline = entries.find(e => e.is_baseline)?.method_id || 'fp16';
  const videoHint = !rep.sample_videos?.length ? '' : rep.report_id === FEATURED_REPORT
    ? '黑框标记有 FP16 与 RTN 三维回放和双机位原片的局。' : '黑框标记已保存同初态相机录像与动作序列的局。';
  const methodId = query.get('method') || entries.find(e => !e.is_baseline)?.method_id || entries[0].method_id;
  const entryIdx = Math.max(0, entries.findIndex(e => e.method_id === methodId));
  const entry = entries[entryIdx];
  const doc = rep.episodes_suite ? baselineDiagnostics(rep, entry) : checks;
  const prevEntry = entries[(entryIdx - 1 + entries.length) % entries.length];
  const nextEntry = entries[(entryIdx + 1) % entries.length];

  const alternatives = entries.filter(e => e !== entry);
  let vsMethod = (alternatives.find(e => e.method_id === query.get('vs')) ||
    alternatives.find(e => e.is_baseline) || alternatives.find(e => ['rtn','rtn_uniform'].includes(e.method_id)) || alternatives[0] || entry).method_id;
  let sqFilter = query.get('sq') || 'all';
  let layerTab = query.get('ltab') || 'slope';
  let showAllLayers = false, recipeState;

  const gate = evaluateGate(entry, riskLimit);
  const passChecks = (doc?.checks || []).filter(c => c.status === 'PASS').length;
  const totalChecks = (doc?.checks || []).length;
  const failed = doc?.overall === 'FAIL' || doc?.checks?.some(c => c.status === 'FAIL');
  const passed = totalChecks > 0 && passChecks === totalChecks && doc?.overall !== 'WARN';
  const doctorLabel = failed ? '✕ 未通过' : !totalChecks ? '未检查' :
    `${passed ? '✓' : '注意 ·'} ${passChecks}/${totalChecks} 通过`;

  const sel = rep.attached_selector;
  const root = $('method-detail-root');

  function renderFullMethodPage() {
    const [aId,bId] = entry.is_baseline ? [entry.method_id,vsMethod] : [vsMethod,entry.method_id];
    const cmp = compareMethodsLocal(rep, aId, bId);
    const manifest = rep.episodes_manifest || [];
    const outVs = rep.method_outcomes?.[aId] || {};
    const outCur = rep.method_outcomes?.[bId] || {};

    // Group episodes into matrix rows
    const rowMap = new Map();
    for (const item of manifest) {
      const rk = item.row_key;
      if (!rowMap.has(rk)) {
        const label = item.category ? (item.category_label || item.category) : `任务 ${String(item.task_id).padStart(2, '0')}`;
        const sub = item.category ? item.category : item.task_description;
        rowMap.set(rk, {label, sub, items: []});
      }
      rowMap.get(rk).items.push(item);
    }

    const matrixHtml = !manifest.length || !Object.keys(outCur).length
      ? empty('该报告未附带逐局明细 JSON，无法展开单局方格矩阵。')
      : `<div class="matrix-rows">
          <div class="matrix-row matrix-index">
            <strong>初始状态</strong>
            <div class="matrix-cells">${Array.from({length: Math.max(...[...rowMap.values()].map(r => r.items.length))},(_,i) => `<span>${i}</span>`).join('')}</div>
            <span class="matrix-row-rate">成功局数</span>
          </div>
          ${[...rowMap.values()].map(r => {
            let succ = 0;
            const cells = r.items.map(ep => {
              const a = outVs[ep.sample_id], b = outCur[ep.sample_id];
              if ((entry.is_baseline ? a : b)?.ok) succ++;
              if (!a || !b) return '<span class="missing-ep" title="未配对">—</span>';
              const bucket = `n${+a.ok}${+b.ok}`;
              const sqCls = {n11: 'sq-both', n10: 'sq-lost', n01: 'sq-gain', n00: 'sq-none'}[bucket];
              const show = sqFilter === 'all' || sqFilter === bucket || (sqFilter === 'diff' && a.ok !== b.ok);
              const dimmed = show ? '' : 'dimmed';
              const hasVid = Boolean(rep.method_outcomes[videoBaseline]?.[ep.sample_id]?.video);
              const videoTag = rep.report_id === FEATURED_REPORT ? '3D + 双机位回放' : '录像与动作序列';
              const tip = `${ep.category ? `${ep.category_label} · ` : ''}任务 ${ep.task_id} 第 ${ep.episode_idx} 局\n${ep.task_description}\n参照 A (${prettyMethod(aId)}): ${a?.ok ? '成功' : '失败'}${a?.steps ? ` (${a.steps}步)` : ''}\n方案 B (${prettyMethod(bId)}): ${b?.ok ? '成功' : '失败'}${b?.steps ? ` (${b.steps}步)` : ''}${hasVid ? '\n['+videoTag+']' : ''}`;
              return `<button type="button" class="ep-sq ${sqCls} ${dimmed} ${hasVid ? 'has-vid' : ''}" data-sample="${esc(ep.sample_id)}" data-bucket="${bucket}" title="${esc(tip)}" aria-label="${esc(tip)}"></button>`;
            }).join('');
            return `<div class="matrix-row">
              <div class="matrix-row-label" title="${esc(r.sub)}"><strong>${esc(r.label)}</strong>${esc(r.sub)}</div>
              <div class="matrix-cells">${cells}</div>
              <div class="matrix-row-rate tnum">${succ} / ${r.items.length} (${pct(succ / r.items.length, 0)})</div>
            </div>`;
          }).join('')}
        </div>`;

    const raw = rep.raw || {};
    const vramMib = entry.kernel?.peak_vram_mib ?? entry.peak_vram_mib;
    const p95Ms = costs.kernel_p95(entry);
    const effBits = entry.weight_bits === 16 ? 16 : (entry.weight_bits || 4) + (16 - (entry.weight_bits || 4)) * (entry.budget_bf16 || 0);

    root.innerHTML = `
      <div class="breadcrumb-bar">
        <div>
          <a href="#leaderboard?report=${encodeURIComponent(rep.report_id)}&tol=${riskLimit}&focus=matrix">评测榜单</a>
          <span> › </span>${esc(entry.benchmark)}<span> › </span>${esc(entry.model)}
          <span> › </span><strong>${esc(shortMethod(entry))}</strong>
        </div>
        ${entries.length > 1 ? `<div>
          <a href="${methodUrl(prevEntry)}">← ${esc(shortMethod(prevEntry))}</a>
          <span class="crumb-sep">|</span>
          <a href="${methodUrl(nextEntry)}">${esc(shortMethod(nextEntry))} →</a>
        </div>` : ''}
      </div>
      <header class="detail-header">
        <div>
          <div class="tag-row context-tags">
            <span class="neutral-tag">基座模型：${esc(entry.model)}</span>
            <span class="neutral-tag">评测基准：${esc(entry.benchmark)} · ${entry.n} 局${entry.paired ? '同初态配对' : ''}</span>
            <span class="neutral-tag">硬件：${esc(entry.hardware)}</span>
          </div>
          <h1>${esc(entry.model)} · ${esc(detailTitle(entry))}（${esc(entry.benchmark)}）</h1>
          <div class="tag-row">
            <span class="neutral-tag">${esc(entry.precision)}${entry.budget_bf16 ? ` · 平均 ${num(effBits)} bit` : ''}</span>
            <span class="neutral-tag">${entry.calibration_kind === 'calibrated' ? '需校准数据' : entry.calibration_kind === 'none' ? '无需校准' : '校准信息未提供'}</span>
            <button type="button" id="scroll-to-doctor" class="link-btn">
              评测诊断摘要 ${rep.episodes_suite ? '' : `<span class="gate-icon ${failed ? 'fail' : passed ? 'pass' : 'warn'}">${doctorLabel}</span>`} ↓
            </button>
          </div>
        </div>
        <div class="detail-actions">
          <button type="button" id="detail-launch-eval" class="primary-btn">用这组配置跑评测</button>
        </div>
      </header>


      <details class="disclosure-box">
        <summary>评测协议与溯源信息：同初态配对 (${entry.n} 局) · seed=${esc(raw.seed)} · 来源 ${esc(entry.provenance?.file)} · 数据更新于 ${esc(entry.provenance?.date)}</summary>
        <div class="disclosure-grid">
          <div><strong>模型与基准：</strong>${esc(entry.model)} · ${esc(entry.benchmark)} (${esc(entry.task_set)})</div>
          <div><strong>方案说明：</strong>${esc(entry.protocol_note || entry.method_label)}</div>
          <div><strong>配对校验状态：</strong>${esc(entry.provenance?.validation_status)}</div>
          <div><strong>硬件级别：</strong>${esc(TIER_LABELS[entry.provenance?.hardware_tier] || entry.provenance?.hardware_tier)}</div>
          ${!readOnly && sel?.checkpoint ? `<div><strong>权重路径：</strong><code>${esc(sel.checkpoint)}</code></div>` : ''}
          ${sel?.candidate_layers ? `<div><strong>量化候选范围：</strong>${sel.candidate_layers} 个线性层 (${num((sel.candidate_params || 0) / 1e9, 2)}B 参数)</div>` : ''}
        </div>
      </details>

      <section class="kpi-strip" aria-label="核心评测指标">
        <div class="kpi-card kpi-cell">
          <div class="kpi-label">成功率</div><div class="kpi-val">${pct(entry.sr, rep.episodes_suite ? 2 : 1)}</div>
          <div class="kpi-sub">${entry.success} / ${entry.n} 局</div>
        </div>
        <div class="kpi-card kpi-cell">
          <div class="kpi-label">相对 FP16</div><div class="kpi-val">${entry.is_baseline || !entry.paired ? '—' : signedPp(entry.paired.delta_sr)+' pp'}</div>
          <div class="kpi-sub">${entry.is_baseline || !entry.paired ? '' : `新增成功 ${entry.paired.n01} 局`}</div>
        </div>
        <div class="kpi-card kpi-cell click-ptr" id="kpi-filter-n10" title="${esc(pairTitle(entry))}">
          <div class="kpi-label">退化率</div><div class="kpi-val">${gate.crr == null ? '—' : pct(gate.crr)}</div>
          <div class="kpi-sub">${gate.ucb == null ? '' : `${entry.paired.n10}/${gate.nFpOk} · 95% 单侧上界 ${pct(gate.ucb)}`}</div>
        </div>
        <div class="kpi-card kpi-cell">
          <div class="kpi-label">判定</div><div class="kpi-val">${conclusion(entry)}</div>
          <div class="kpi-sub">退化上限 ${pct(riskLimit,0)}</div>
        </div>
        <div class="kpi-card kpi-cell">
          <div class="kpi-label">${entry.efficiency ? 'NVML 稳态显存' : '峰值显存'}</div><div class="kpi-val">${vramMib == null ? '未实测' : num(vramMib/1024,2)+' GiB'+shared(entry)}</div>
        </div>
        <div class="kpi-card kpi-cell">
          <div class="kpi-label">${entry.efficiency ? '单次查询 P95' : '单步延迟 P95'}</div><div class="kpi-val">${p95Ms == null ? '未实测' : num(p95Ms,0)+' ms'+shared(entry)}</div>
        </div>
      </section>

      ${suiteSummary(rep, entry)}
      ${shared(entry) ? '<p class="muted-txt">† 与同模型 RTN W4 共用 TinyGEMM 算子实测</p>' : ''}
      <section class="story-section" id="episodes-section">
        <div class="section-head">
          <div>
            <small>每局结果${rep.episodes_suite ? ' · LIBERO-Long 500 局' : ''}</small><h2>一格一局</h2>
            <p>${esc(prettyMethod(aId))} → ${esc(prettyMethod(bId))}。点击格子查看成败和步数。${videoHint}</p>
          </div>
          <div class="h2h-controls">
            <label>对照方案
              <select id="matrix-vs-select">
                ${entries.filter(e => e.method_id !== entry.method_id).map(e =>
                  `<option value="${esc(e.method_id)}" ${e.method_id === vsMethod ? 'selected' : ''}>${esc(shortMethod(e))}</option>`
                ).join('')}
              </select>
            </label>
            <div class="seg-group" id="matrix-filter-group">
              ${[
                ['all', `全部 (${cmp?.n ?? entry.n})`],
                ['diff', `有差异 (${cmp ? cmp.n10 + cmp.n01 : 0})`],
                ['n10', `退化 (${cmp?.n10 ?? 0})`],
                ['n01', `新增成功 (${cmp?.n01 ?? 0})`],
                ['n11', `都成功 (${cmp?.n11 ?? 0})`],
                ['n00', `都失败 (${cmp?.n00 ?? 0})`]
              ].map(([k, lbl]) => `<button type="button" data-sq="${k}" class="${sqFilter === k ? 'active' : ''}">${esc(lbl)}</button>`).join('')}
            </div>
          </div>
        </div>
        <div class="surface-card matrix-card ${rep.episodes_suite ? 'long-grid' : ''}">${matrixHtml}</div>
      </section>

      <!-- Layer Sensitivity & 0-100% Sticky Recipe Builder -->
      <section class="story-section" id="layer-section">
        ${selectorComparison(rep,entry)}
        <div class="section-head">
          <div>
            <h2>逐层敏感度与 BF16 选层</h2>
            <p>${sel ? `共扫描 ${Object.keys(sel.params || {}).length} 层，其中 ${Object.keys(sel.diagnostics?.ranks || {}).length} 层有双向排名。点击排名线或勾选表格，可调整保留配方。` : '这份报告没有逐层分析数据。'}</p>
          </div>
          ${sel ? `<div class="seg-group" id="layer-subtabs">
            <button type="button" data-ltab="slope" class="${layerTab === 'slope' ? 'active' : ''}">双向排名与选层</button>
            <button type="button" data-ltab="interact" class="${layerTab === 'interact' ? 'active' : ''}">跨层交互热力图</button>
            <button type="button" data-ltab="drift" class="${layerTab === 'drift' ? 'active' : ''}">闭环激活范围</button>
          </div>` : ''}
        </div>
        <div id="layer-workbench-host"></div>
      </section>

      <!-- Implementation Doctor 4-Column Cards -->
      <section class="story-section" id="doctor-anchor">
        <div class="section-head">
          <div>
            <h2>评测诊断摘要</h2>
            <p>${rep.episodes_suite ? '核对同初态配对、退化风险、任务集表现和推理开销。' : '检查整份报告的激活平滑、校准样本、算子开销和闭环激活范围。'}</p>
          </div>
        </div>
        <div class="doctor-grid">
          ${(doc?.checks || []).map(c => {
            const st = {INFO: ['·','','实测'], PASS: ['✓', 'pass', '通过'], WARN: ['?', 'warn', '注意'], FAIL: ['✕', 'fail', '未通过'], SKIP: ['·', '', '不适用或未采集']}[c.status] || ['·', '', c.status];
            const codeify = text => esc(text).replace(/([\w.\/-]+\.(?:jsonl?|py|pt|safetensors))/g, '<code>$1</code>');
            return `<article class="doctor-card">
              <div class="doctor-head">
                <strong>${esc(String(c.title || '').replace(/^\d+\.\s*/, ''))}</strong>
                <span class="gate-status ${st[1]}"><span class="gate-icon ${st[1]}">${st[0]}</span>${esc(st[2])}</span>
              </div>
              <dl class="doctor-kv">
                <div><dt>实测证据</dt><dd>${codeify(c.evidence)}</dd></div>
                <div><dt>FP16 参照</dt><dd>${codeify(c.fp16_ref)}</dd></div>
              </dl>
              <details><summary>查看建议</summary><p>${codeify(c.recommendation)}</p></details>
            </article>`;
          }).join('')}
        </div>
      </section>

      <!-- Horizontal Sibling Method Switcher -->
      <div class="sibling-bar">
        <span class="ink2-txt">同一基准的其他方案</span>
        ${entries.map(e => {
          const g = evaluateGate(e, riskLimit);
          const cur = e.method_id === entry.method_id;
          return `<a class="pill-btn ${cur ? 'pill-selected' : ''}" href="#method?report=${encodeURIComponent(rep.report_id)}&method=${encodeURIComponent(e.method_id)}&tol=${riskLimit}">
            ${esc(shortMethod(e))} <span class="tnum ink2-txt">${pct(e.sr, 0)}</span>
            ${e.is_baseline ? '' : `<span class="gate-icon ${g.tone}">${g.icon}</span>`}
          </a>`;
        }).join('')}
      </div>
    `;

    // Bind matrix controls
    const vsSel = byId('matrix-vs-select');
    if (vsSel) {
      vsSel.onchange = () => {
        vsMethod = vsSel.value;
        renderFullMethodPage();
      };
    }
    for (const b of all('#matrix-filter-group button', root)) {
      b.onclick = () => {
        sqFilter = b.dataset.sq;
        renderFullMethodPage();
      };
    }
    const kpiN10 = byId('kpi-filter-n10');
    if (kpiN10 && !entry.is_baseline) {
      kpiN10.onclick = () => {
        sqFilter = sqFilter === 'n10' ? 'all' : 'n10';
        renderFullMethodPage();
      };
    }
    for (const sq of all('.ep-sq', root)) {
      sq.onclick = () => {
        location.hash = replayUrl(rep, sq.dataset.sample, aId, bId, sq.dataset.bucket);
      };
    }
    const docBtn = byId('scroll-to-doctor');
    if (docBtn) docBtn.onclick = () => byId('doctor-anchor')?.scrollIntoView({behavior: 'smooth'});
    byId('detail-launch-eval').onclick = () => {
      openCreateDrawer({
        model: entry.model_family,
        method: entry.method_id.startsWith('rtn_') && entry.budget_bf16 > 0 ? 'rtn_mixed' : entry.method_id.replace(/_512$|_guarded_512$|_uniform$/, ''),
        suite: entry.task_set
      });
    };

    if (sel) {
      for (const b of all('#layer-subtabs button', root)) {
        b.onclick = () => {
          layerTab = b.dataset.ltab;
          renderFullMethodPage();
        };
      }
      mountLayerRecipeWorkbench(byId('layer-workbench-host'), rep, entry, sel, layerTab);
    } else {
      byId('layer-section').hidden = !rep.selector_ablation;
    }
  }

  function mountLayerRecipeWorkbench(host, repObj, curEntry, raw, subTab) {
    const params = raw.params || {};
    const fineSet = new Set((raw.keep_fine || raw).keep_bf16 || []);
    const isoSet = new Set(raw.keep_isolated?.keep_bf16 || []);
    const density = raw.taylor_density || raw.taylor || {};
    const sceneObj = Object.values(raw.diagnostics?.scenes || {})[0] || {};
    const isoMap = sceneObj.isolated || {};
    const resMap = sceneObj.restore_gain || {};

    const isoSorted = Object.keys(isoMap).sort((a, b) => (isoMap[b] / (params[b] || 1)) - (isoMap[a] / (params[a] || 1)));
    const resSorted = Object.keys(resMap).sort((a, b) => (resMap[b] / (params[b] || 1)) - (resMap[a] / (params[a] || 1)));
    const isoRank = new Map(isoSorted.map((n, i) => [n, i + 1]));
    const resRank = new Map(resSorted.map((n, i) => [n, i + 1]));

    for (const [name,rank] of Object.entries(raw.diagnostics?.ranks || {})) {
      if (rank.isolated) isoRank.set(name,rank.isolated);
      if (rank.restore) resRank.set(name,rank.restore);
    }
    const priorityScore = name => {
      const p = params[name] || 1;
      if (fineSet.has(name)) return 1e9 + ((resMap[name] ?? density[name] ?? 0) / p);
      if (name in resMap) return 1e6 + (resMap[name] / p);
      return density[name] ?? 0;
    };
    const layers = Object.keys(params).sort((a, b) => priorityScore(b) - priorityScore(a));
    const totalParams = raw.candidate_params ?? Object.values(params).reduce((a, b) => a + b, 0);
    const baseBits = Number.isFinite(raw.weight_bits)
      ? raw.weight_bits
      : (/^(?:fp8|w8|int8)/i.test(String(raw.format || '')) ? 8 : 4);

    const defaultBudgetFrac = raw.budget ?? 0.05;
    const initialSet = curEntry.method_id === 'rtn_isolated_5pct' && isoSet.size ? isoSet : fineSet;
    const selected = recipeState?.selected ?? new Set(initialSet);
    const budgetPct = Math.round(defaultBudgetFrac * 1000) / 10;

    let leftContent = '';
    if (subTab === 'interact') {
      leftContent = `<div class="surface-card chart-card">${renderInteractionHeatmapSvg(raw)}</div>`;
    } else if (subTab === 'drift') {
      leftContent = `<div class="surface-card chart-card">${renderDriftDumbbellSvg(raw)}</div>`;
    } else {
      const visibleLayers = showAllLayers ? layers : layers.slice(0, 24);
      leftContent = `
        <div class="surface-card chart-card mb-16">
          ${renderRankSlopeSvg(isoRank, resRank)}
        </div>
        <div class="surface-card">
          <div class="table-wrap">
            <table class="data-table" id="layer-check-table">
              <thead>
                <tr>
                  <th>保留 BF16</th>
                  <th>线性层路径</th>
                  <th class="num">参数量</th>
                  <th class="num">单层排名</th>
                  <th class="num">全量化恢复排名</th>
                  <th>交互诊断</th>
                </tr>
              </thead>
              <tbody>
                ${visibleLayers.map(name => {
                  const ir = isoRank.get(name), rr = resRank.get(name);
                  const promoted = ir - rr >= 6;
                  const dropped = rr - ir >= 6;
                  const note = promoted
                    ? '<span class="dot-fp">被低估，建议保留</span>'
                    : dropped
                    ? '<span class="dot-q">被高估，可以量化</span>'
                    : fineSet.has(name)
                    ? '<span class="good-txt">两边都靠前</span>'
                    : (rr != null ? '候选' : '<span class="muted-txt">低敏层</span>');
                  return `<tr>
                    <td><input type="checkbox" data-layer="${esc(name)}" ${selected.has(name) ? 'checked' : ''}></td>
                    <td><code title="${esc(name)}">${esc(shortLayer(name))}</code></td>
                    <td class="num">${num((params[name] || 0) / 1e6, 2)}M</td>
                    <td class="num">${ir ? `#${ir}` : '-'}</td>
                    <td class="num">${rr ? `<strong>#${rr}</strong>` : '-'}</td>
                    <td>${note}</td>
                  </tr>`;
                }).join('')}
              </tbody>
            </table>
          </div>
          ${layers.length > 24 ? `<div class="board-foot">
            <span>当前显示前 ${visibleLayers.length} / ${layers.length} 个候选线性层</span>
            <button type="button" id="toggle-all-layers" class="link-btn">${showAllLayers ? '收起为前 24 层' : `展开全部 ${layers.length} 层`}</button>
          </div>` : ''}
        </div>
      `;
    }

    host.innerHTML = `
      <div class="layer-workbench">
        <div>${leftContent}</div>
        <aside class="surface-card recipe-sticky">
          <h3>保留为 BF16 的参数比例</h3>
          <p class="recipe-note">0% = 全部 ${baseBits}-bit，100% = 不量化</p>
          <div class="budget-readout">
            <span class="ink2-txt">目标比例</span>
            <span id="recipe-pct-out" class="budget-big tnum">${num(budgetPct, 1)}%</span>
          </div>
          <input type="range" id="recipe-slider" min="0" max="100" step="0.5" value="${recipeState?.pct ?? budgetPct}" aria-label="BF16 参数保留预算百分比">
          <div class="seg-group preset-row">
            ${[0, 5, 10, 25, 50, 100].map(p => `<button type="button" data-bpreset="${p}">${p}%</button>`).join('')}
          </div>
          <div class="recipe-links">
            <button type="button" class="link-btn" id="recipe-restore-btn">恢复默认配方</button>
          </div>
          <div class="recipe-kv" id="recipe-kv-box"></div>
          <div class="recipe-actions">
            <button type="button" id="recipe-save-run" class="primary-btn full-btn" ${readOnly ? 'disabled' : ''}>用这组配置跑评测</button>
            <button type="button" id="recipe-download" class="ghost-btn full-btn">下载 keep_bf16.json</button>
          </div>
          <p id="recipe-msg" class="recipe-msg">${readOnly ? '可下载这组配方，在本地运行评测。' : ''}</p>
        </aside>
      </div>
    `;

    const slider = byId('recipe-slider');
    const kvBox = byId('recipe-kv-box');
    const pctOut = byId('recipe-pct-out');

    function syncBoxesAndReadout() {
      let keptParams = 0;
      for (const n of selected) keptParams += (params[n] || 0);
      const ratio = totalParams > 0 ? keptParams / totalParams : 0;
      const effB = baseBits + (16 - baseBits) * ratio;
      const fpMib = (totalParams * 2) / (1024 * 1024);
      const qMib = (keptParams * 2 + (totalParams - keptParams) * (baseBits / 8) * 1.04) / (1024 * 1024);
      recipeState = {selected, pct: Number(slider.value)};
      activate('#layer-workbench-host [data-bpreset]', 'bpreset', recipeState.pct);
      pctOut.textContent = `${num(Number(slider.value), 1)}%`;
      kvBox.innerHTML = `
        <div><span>保留 BF16 层数</span><strong class="tnum">${selected.size} / ${layers.length} 层</strong></div>
        <div><span>实际保留参数占比</span><strong class="tnum">${num(ratio * 100, 2)}% (${num(keptParams / 1e6, 1)}M)</strong></div>
        <div><span>平均位宽</span><strong class="tnum">${num(effB, 2)} bit</strong></div>
        <div><span>权重大小（量化后 / 原始）</span><strong class="tnum">${num(qMib / 1024, 2)} / ${num(fpMib / 1024, 2)} GiB</strong></div>
      `;
      for (const g of all('[data-rank-layer]', host)) {
        g.setAttribute('aria-pressed', selected.has(g.dataset.rankLayer));
      }
      for (const box of all('#layer-check-table input[data-layer]', host)) {
        box.checked = selected.has(box.dataset.layer);
      }
    }

    function applyBudgetPct(val) {
      const pctNum = Number(val);
      slider.value = String(pctNum);
      selected.clear();
      if (pctNum > 0) {
        let rem = totalParams * (pctNum / 100);
        for (const n of layers) {
          const p = params[n] || 0;
          if (p <= rem) {
            selected.add(n);
            rem -= p;
          }
        }
      }
      syncBoxesAndReadout();
    }

    slider.oninput = () => applyBudgetPct(slider.value);
    for (const b of all('[data-bpreset]', host)) {
      b.onclick = () => applyBudgetPct(Number(b.dataset.bpreset));
    }
    byId('recipe-restore-btn').onclick = () => {
      slider.value = String(budgetPct);
      selected.clear();
      for (const n of initialSet) selected.add(n);
      syncBoxesAndReadout();
    };
    const expandBtn = byId('toggle-all-layers');
    if (expandBtn) {
      expandBtn.onclick = () => {
        showAllLayers = !showAllLayers;
        mountLayerRecipeWorkbench(host, repObj, curEntry, raw, subTab);
      };
    }
    function toggleLayer(name) {
      if (selected.has(name)) selected.delete(name);
      else selected.add(name);
      const kept = [...selected].reduce((n, key) => n + params[key], 0);
      slider.value = Math.round(kept / totalParams * 200) / 2;
      syncBoxesAndReadout();
    }
    for (const box of all('#layer-check-table input[data-layer]', host)) {
      box.onchange = () => toggleLayer(box.dataset.layer);
      box.setAttribute('aria-label', '保留 '+shortLayer(box.dataset.layer)+' 为 BF16');
    }
    for (const g of all('[data-rank-layer]', host)) {
      g.onclick = () => toggleLayer(g.dataset.rankLayer);
      g.onkeydown = e => {
        if (['Enter',' '].includes(e.key)) { e.preventDefault(); g.onclick(); }
      };
    }

    const buildRecipePayload = () => {
      let kept = 0;
      for (const n of selected) kept += (params[n] || 0);
      return {
        schema: 'embodiq/keep_bf16/1',
        keep_bf16: [...selected],
        budget: Number(slider.value) / 100,
        kept_params: kept,
        source: repObj.report_id,
        checkpoint: raw.checkpoint
      };
    };

    byId('recipe-download').onclick = () => {
      downloadTextFile('keep_bf16.json', JSON.stringify(buildRecipePayload(), null, 2) + '\n');
    };

    byId('recipe-save-run').onclick = async () => {
      if (readOnly) return;
      const btn = byId('recipe-save-run');
      const msg = byId('recipe-msg');
      btn.disabled = true;
      try {
        const payload = buildRecipePayload();
        const saved = await api('recipes', {
          ...payload,
          name: `${repObj.report_id}_keep_${Math.round(Number(slider.value))}pct_${Date.now()}.json`
        });
        savedRecipePreselect = saved.path;
        openCreateDrawer({
          model: curEntry.model_family,
          method: 'rtn_mixed',
          suite: curEntry.task_set,
          recipe: saved.path
        });
      } catch (err) {
        msg.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    };

    syncBoxesAndReadout();
  }

  renderFullMethodPage();
  const focus = query.get('focus');
  if (focus === 'layers' || focus === 'episodes') byId(focus === 'layers' ? 'layer-section' : 'episodes-section').scrollIntoView();
}

/* Episode replay and action-chunk inspector */
const longTasksZh = [
  '把字母汤罐和番茄酱罐都放进篮子。', '把奶油奶酪盒和黄油都放进篮子。',
  '打开炉灶，把摩卡壶放到炉灶上。', '把黑碗放进柜子最下层的抽屉，然后关上抽屉。',
  '把白色马克杯放在左边的盘子上，把黄白相间的马克杯放在右边的盘子上。',
  '拿起书，放进收纳架后面的隔层。', '把白色马克杯放在盘子上，把巧克力布丁放在盘子右边。',
  '把字母汤罐和奶油奶酪盒都放进篮子。', '把两个摩卡壶都放到炉灶上。',
  '把黄白相间的马克杯放进微波炉，然后关上微波炉门。'
];
const xyz = values => values.map(v => num(v,2)).join('  ');
const trackName = (mid, doc) => prettyMethod(mid, doc?.methods?.[mid]?.label);
const videoSrc = path => path.startsWith('/videos/') ? '.' + path : path;
const cameraCaption = (track, doc) => track.cameras_caption || doc.cameras_caption ||
  '左：全局相机 Agent View · 右：腕部相机 Wrist View · 各 256×256';
const recordingUrl = (sample, report=FEATURED_REPORT, b='rtn_uniform') =>
  link('replay', {report,sample,a:'fp16',b,tol:riskLimit});

function replaySwitcher(reports, reportId, recordings, sid) {
  const reportLinks = reports.length > 1 || reports.some(r => r.report_id !== reportId)
    ? `<nav class="replay-switcher-row replay-reports" aria-label="已录制的评测报告">
      <strong>回放报告</strong>${reports.map(item => `<a class="recording-link${item.report_id === reportId ? ' active' : ''}"
        ${item.report_id === reportId ? 'aria-current="page"' : ''}
        href="${recordingUrl(item.default_sample,item.report_id,item.quant_method)}">${esc(item.model)} · ${esc(item.benchmark)}</a>`).join('')}
    </nav>` : '';
  const episodes = recordings?.episodes || [];
  const episodeLinks = episodes.length ? `<nav class="replay-switcher-row replay-samples" aria-label="带回放的样例">
    <strong>${reportId === FEATURED_REPORT && !offlineVideos ? '3D 与录像' : '同初态录像'}</strong>
    ${episodes.map(item => `<a class="recording-link ${item.sample_id === sid ? 'active' : ''}"
      href="${recordingUrl(item.sample_id,reportId,item.quant_method || recordings.quant_method)}"
      title="${esc(item.task_description)}">Task ${esc(item.task_id)} · Ep ${esc(item.episode_idx)}</a>`).join('')}
    </nav>` : '';
  return reportLinks + episodeLinks;
}

function rolloutCards(track, ep) {
  const start = track.start_pose;
  return `<article class="turn-card initial-state" data-step="0">
    <header><strong>Start · 初始状态</strong><button class="link-btn">▶ 跳至 Step 0</button></header>
    ${track.pose_source === 'actions' ? '<p class="media-note">无末端传感器读数，位姿为相对初态的动作累计值。</p>' : ''}
    <dl><div><dt>末端初始位置 xyz (cm)</dt><dd>${xyz(start.xyz_cm)}</dd></div>
      <div><dt>初始姿态 rpy (rad)</dt><dd>${xyz(start.rpy_rad)}</dd></div>
      <div><dt>夹爪初始开度 (cm)</dt><dd>${num(start.gripper_cm,2)}</dd></div>
      <div><dt>初态哈希 init_sha</dt><dd title="${esc(ep.init_sha)}">${esc(ep.init_sha || '未记录')}</dd></div></dl>
  </article>` + track.turns.map(t => `<article class="turn-card" data-step="${t.step_start}" data-turn="${t.turn}">
    <header><strong>Turn #${t.turn}</strong><span>Steps ${t.step_start}–${t.step_end} (${t.n_steps} 步)</span>
      <span>推理 ${num(t.latency_ms)} ms</span>
      <button class="link-btn">▶ 跳至 Step ${t.step_start}</button></header>
    <dl>
      <div><dt>位移增量 Δxyz</dt><dd>${xyz(t.delta_xyz)}</dd></div>
      <div><dt>姿态增量 Δrpy</dt><dd>${xyz(t.delta_rpy)}</dd></div>
      <div><dt>夹爪动作 <b class="grip ${t.gripper_cmd === 'OPEN' ? 'open' : 'close'}">${esc(t.gripper_cmd)}</b></dt>
        <dd>夹爪 ${num(t.after.gripper_cm,2)} cm</dd></div>
      <div><dt>执行后末端位置 xyz (cm)</dt><dd>${xyz(t.after.xyz_cm)}</dd></div>
    </dl>
  </article>`).join('');
}

function mediaHtml(doc) {
  const tracks = Object.entries(doc.methods);
  const maxSteps = Math.max(...tracks.map(([,m]) => m.total_steps));
  const videoOnly = !doc.scene_json || offlineVideos;
  return `<div class="media-head">
    ${videoOnly ? '<span class="media-badge">实测闭环相机录像 · 同初态同步回放</span>' :
    `<div class="seg-group" id="replay-media-mode" role="group" aria-label="回放模式">
      <button data-mode="both" class="active">3D 仿真 + 双机位原片</button>
      <button data-mode="3d">仅 3D 交互仿真</button>
      <button data-mode="video">仅双机位视频</button>
    </div>`}<span class="fps-tag mono">20 FPS</span>
  </div>
  <div id="replay-3d-pane" ${videoOnly ? 'hidden' : ''}>
    <div class="camera-bar">
      <div class="seg-group" id="replay-method-pills" role="group" aria-label="三维回放方案">
        ${tracks.map(([mid,t]) => `<button data-track="${esc(mid)}">${esc(trackName(mid,doc))} · ${t.success ? '成功' : '失败'}</button>`).join('')}
      </div>
      <div class="seg-group" id="replay-cam-pills" role="group" aria-label="相机视角"></div>
    </div>
    <div id="replay-3d-stage" class="sim-stage"></div>
  </div>
  <div class="video-pair${videoOnly ? ' video-only' : ''}" id="video-pair">
    ${tracks.map(([mid,t],i) => `<figure class="video-pane">
      <video id="vid-${i ? 'b' : 'a'}" muted playsinline preload="auto" data-track-id="${esc(mid)}"
        aria-label="${esc(trackName(mid,doc))} · ${esc(cameraCaption(t,doc))}" src="${esc(videoSrc(t.video))}"></video>
      <figcaption><strong class="gate-badge ${t.success ? 'pass' : 'fail'}">${esc(trackName(mid,doc))} · ${t.total_steps} 步${t.success ? '成功' : '超时'}</strong>
        <span>${esc(cameraCaption(t,doc))}</span>
      </figcaption>
    </figure>`).join('')}
  </div>
  <div class="sync-bar">
    <div class="sync-controls">
      <button type="button" id="sync-play" class="primary-btn">▶ 播放</button>
      <button type="button" id="sync-reset" class="ghost-btn" aria-label="回到初态">⟲</button>
      <button type="button" id="sync-step-back" class="ghost-btn" aria-label="后退一步">−1</button>
      <button type="button" id="sync-step-fwd" class="ghost-btn" aria-label="前进一步">+1</button>
      <div class="seg-group" id="sync-rate" role="group" aria-label="回放速度">
        <button data-rate="0.5">0.5×</button><button data-rate="1" class="active">1×</button><button data-rate="2">2×</button>
      </div>
      <output id="sync-time" for="sync-scrub" class="mono"></output>
    </div>
    <input type="range" id="sync-scrub" min="0" max="${maxSteps}" step="1" value="0" aria-label="同步回放步数">
    <div id="sync-status" class="mono"></div>
  </div>`;
}

function setupPlayback(doc, ep, world) {
  const stage = byId('replay-3d-stage'), videos = all('#video-pair video');
  const list = byId('rollout-list'), follow = byId('rollout-follow');
  let mid = doc.methods.fp16 ? 'fp16' : Object.keys(doc.methods)[0];
  let mode = !doc.scene_json || offlineVideos ? 'video' : 'both', mounted = false, active;
  const timeOf = (video, step) => Math.min(step,doc.methods[video.dataset.trackId].total_steps) / FPS;

  function highlight(turn) {
    const card = list.querySelector(`[data-turn="${turn.turn}"]`);
    if (!card || card === active) return;
    active?.classList.remove('active');
    active?.removeAttribute('aria-current');
    active = card;
    active.classList.add('active');
    active.setAttribute('aria-current','step');
    if (!follow.checked || !list.clientHeight) return;
    const y = card.offsetTop;
    if (turn.turn === 1) list.scrollTop = 0;
    else if (y < list.scrollTop || y + card.offsetHeight > list.scrollTop + list.clientHeight)
      list.scrollTop = y - (list.clientHeight - card.offsetHeight) / 2;
  }

  function render(step, seek) {
    const track = doc.methods[mid], turn = turnAt(track,step);
    if (mounted && mode !== 'video') viewer.pose(track,step);
    for (const v of videos) {
      const t = timeOf(v,step);
      if (v.readyState && (seek || (mode !== '3d' && Math.abs(v.currentTime-t) > .08 && !v.seeking))) v.currentTime = t;
      if (step >= doc.methods[v.dataset.trackId].total_steps && !v.paused) v.pause();
    }
    byId('sync-time').textContent = `Step ${step} / ${player.range.max} · ${num(step/FPS,2)}s / ${num(+player.range.max/FPS,2)}s`;
    byId('sync-status').textContent = `${trackName(mid,doc)} · Turn ${turn.turn}/${track.turns.length} · 夹爪 ${turn.gripper_cmd}` +
      (step >= track.total_steps ? ` · 第 ${track.total_steps} 步${track.success ? '已完成，保持末帧' : '超时'}` : '');
    highlight(turn);
  }
  function playVideos(playing, speed) {
    for (const v of videos) {
      v.playbackRate = speed;
      if (!playing || mode === '3d' || player.step >= doc.methods[v.dataset.trackId].total_steps) {
        v.pause();
        if (v.readyState) v.currentTime = timeOf(v,player.step);
      } else {
        if (v.readyState && Math.abs(v.currentTime-timeOf(v,player.step)) > .05) v.currentTime = timeOf(v,player.step);
        v.play().catch(err => { if (err.name !== 'AbortError') v.controls = true; });
      }
    }
  }
  const player = replayPlayer = new StepPlayer(byId('sync-play'),byId('sync-scrub'),render,playVideos);
  for (const v of videos) {
    v.onloadedmetadata = () => { v.currentTime = timeOf(v,player.step); };
    v.onerror = () => {
      v.hidden = true;
      v.insertAdjacentHTML('afterend',empty('原片暂时不可用，仍可查看动作序列。'));
    };
  }

  function selectTrack(id) {
    mid = id;
    activate('#replay-method-pills button, #rollout-method-pills button','track',id);
    list.innerHTML = rolloutCards(doc.methods[mid],ep);
    list.scrollTop = 0;
    render(player.step,false);
  }
  selectTrack(mid);
  for (const b of all('#replay-root [data-track]')) b.onclick = () => selectTrack(b.dataset.track);
  for (const b of all('#replay-media-mode button')) b.onclick = () => {
    mode = b.dataset.mode;
    activate('#replay-media-mode button','mode',mode);
    byId('replay-3d-pane').hidden = mode === 'video';
    byId('video-pair').hidden = mode === '3d';
    if (mounted && mode !== 'video') viewer.resize();
    render(player.step,true);
    playVideos(player.playing,player.speed);
  };
  for (const b of all('#sync-rate button')) b.onclick = () => {
    player.speed = +b.dataset.rate;
    activate('#sync-rate button','rate',player.speed);
    for (const v of videos) v.playbackRate = player.speed;
  };
  byId('sync-reset').onclick = () => player.seek(0);
  byId('sync-step-back').onclick = () => player.seek(player.step-1);
  byId('sync-step-fwd').onclick = () => player.seek(player.step+1);
  list.onclick = event => {
    const card = event.target.closest('[data-step]');
    if (card) player.seek(+card.dataset.step);
  };
  follow.onchange = () => {
    if (!follow.checked) return;
    active?.classList.remove('active');
    active?.removeAttribute('aria-current');
    active = null;
    highlight(turnAt(doc.methods[mid],player.step));
  };
  if (mode === 'video') return;
  mounted = mountViewer(stage, byId('replay-cam-pills'), world);
  if (mounted) render(player.step,false);
}

let keyNavHandler, replayRequest;

function releaseReplayVideos() {
  // Pausing alone leaves preloaded MP4 ranges competing with the next report.
  for (const video of all('#replay-root video[src]')) {
    video.onloadedmetadata = video.onerror = null;
    video.pause();
    video.removeAttribute('src');
    video.load();
  }
}

async function loadReplayView(query, rev) {
  const root = $('replay-root');
  releaseReplayVideos();
  replayRequest = new AbortController();
  const {signal} = replayRequest;
  async function read(request) {
    try {
      return await request();
    } catch (err) {
      if (rev !== routeRevision || signal.aborted || !['TypeError','AbortError','NetworkError'].includes(err.name)) throw err;
      return request();
    }
  }
  root.querySelector('.replay-workspace')?.setAttribute('inert','');
  if (!boardData) boardData = await read(() => api('leaderboard', undefined, signal));
  if (rev !== routeRevision) return;
  const hasFeatured = boardData.reports.some(r => r.report_id === FEATURED_REPORT);
  const reports = (await read(recordedReports).catch(() => [])).filter(item => item.report_id !== FEATURED_REPORT || hasFeatured);
  if (rev !== routeRevision) return;
  const reportId = query.get('report') || reports[0]?.report_id || (hasFeatured ? FEATURED_REPORT : boardData.primary_report_id);
  const is3D = reportId === FEATURED_REPORT && !offlineVideos;
  // Keep the shared canvas for a 3D sample change. Commit report, heading and media together.
  const navigation = `<header class="detail-header replay-header">${replaySwitcher(reports,null)}</header>`;
  if (!is3D || !root.querySelector('#replay-3d-stage canvas')) {
    viewer?.detach();
    root.innerHTML = navigation + (is3D ? '<div id="replay-3d-stage" class="sim-stage"></div>' :
      '<p class="empty" role="status">正在加载回放…</p>');
  }
  const progress = is3D && replayProgress(byId('replay-3d-stage'));
  let rep, recordings;
  try {
    [rep, recordings] = await Promise.all([
      read(() => getReportDetail(reportId, signal)),
      read(() => reportReplayFile(reportId,'manifest.json',signal)).catch(() => null)
    ]);
  } catch (err) {
    if (rev !== routeRevision) return;
    viewer?.detach();
    root.innerHTML = navigation + `<div class="empty" role="alert">回放报告加载失败：${esc(err.message)}
      <button type="button" class="ghost-btn">重新加载</button></div>`;
    root.querySelector('button').onclick = route;
    return;
  }
  if (rev !== routeRevision) return;
  if (!reports.length && hasFeatured) {
    const bundled = await reportReplayFile(FEATURED_REPORT,'manifest.json');
    if (rev !== routeRevision) return;
    if (bundled) reports.push({report_id:FEATURED_REPORT, model:'VLA-Adapter', benchmark:'LIBERO-Long',
      default_sample:bundled.default_sample, quant_method:'rtn_uniform'});
  }
  if (!rep?.episodes_manifest?.length) {
    viewer?.detach();
    root.innerHTML = `<header class="detail-header replay-header">${replaySwitcher(reports,reportId,recordings)}</header>` +
      empty('该报告未包含逐局样本清单。');
    return;
  }
  const {entries, episodes_manifest:manifest, method_outcomes:outcomes} = rep;
  const baseline = entries.find(e => e.is_baseline) || entries[0];
  const sampleId = query.get('sample') || recordings?.default_sample;
  const ep = manifest.find(e => e.sample_id === sampleId) || manifest[0];
  const sid = ep.sample_id;
  const record = recordings?.episodes?.find(item => item.sample_id === sid);
  const ea = entries.find(e => e.method_id === query.get('a')) || baseline;
  const alternatives = entries.filter(e => e !== ea);
  const eb = alternatives.find(e => e.method_id === query.get('b')) ||
    alternatives.find(e => e.method_id === (record?.quant_method || recordings?.quant_method)) ||
    alternatives.find(e => e.method_id === 'rtn_uniform') || alternatives[0] || ea;
  const a = ea.method_id, b = eb.method_id;
  const cmp = compareMethodsLocal(rep,a,b);
  const bucket = query.get('bucket') || 'all';
  const pool = cmp?.buckets[bucket]?.some(item => item.sample_id === sid) ? cmp.buckets[bucket] : manifest;
  const index = pool.indexOf(ep);
  const move = offset => replayUrl(rep,pool[(index+offset+pool.length)%pool.length].sample_id,a,b,bucket);
  const {doc, world} = record ? await read(() => loadRecording(record, progress, reportId, signal)).catch(() => ({})) : {};
  if (rev !== routeRevision) return;
  if (!world) viewer?.detach();
  if (doc && readOnly) await window.EMBODIQ_DEMO.prepareVideo(videoSrc(Object.values(doc.methods)[0].video)).catch(() => {});
  if (rev !== routeRevision) return;

  const outA = outcomes[a]?.[sid], outB = outcomes[b]?.[sid];
  const scope = rep.episodes_suite ? 'LIBERO-Long' : baseline.benchmark;
  const name = `${esc(baseline.model)} · ${esc(scope)}`;
  const zh = ep.suite === 'libero_10' && scope.startsWith('LIBERO') ? longTasksZh[ep.base_task_id ?? ep.task_id] : '';
  const summary = `<div class="pair-summary">${[ea,eb].map((e,i) => {
    const o = i ? outB : outA;
    return `<div><strong>${i ? 'B' : 'A'} · ${esc(shortMethod(e))}</strong><span class="gate-badge ${!o ? 'invalid' : o.ok ? 'pass' : 'fail'}">
      ${!o ? '缺失' : o.ok ? '成功' : o.status === 'timeout' ? '超时' : '失败'}${o?.steps != null ? ` · ${o.steps} 步` : ''}</span></div>`;
  }).join('')}</div>`;
  const outcomeId = id => id === 'fp16' ? baseline.method_id : outcomes[id] ? id :
    id === 'rtn' ? 'rtn_uniform' : id === 'rtn_uniform' ? 'rtn' : id;
  const tracks = Object.keys(doc?.methods || {});
  const pairNote = doc && ![a,b].every(id => tracks.some(mid => outcomeId(mid) === id));
  const differences = tracks.flatMap(id => {
    const recorded = doc.methods[id], original = outcomes[outcomeId(id)]?.[sid];
    if (!original || (original.ok === recorded.success && (original.steps == null || original.steps === recorded.total_steps))) return [];
    return [`${esc(trackName(id,doc))} 在报告中${original.ok ? '成功' : '失败'}${original.steps == null ? '' : '（'+original.steps+' 步）'}，本次录制${recorded.success ? '成功' : '失败'}（${recorded.total_steps} 步）。`];
  });
  if (progress && doc) progress(100);
  root.innerHTML = `<div class="breadcrumb-bar">
    <div><a href="${link('leaderboard',{report:reportId,tol:riskLimit,focus:'matrix'})}">评测榜单</a>
      › <a href="${methodUrl(eb,{focus:'episodes'})}">${name}</a> › <strong>Task ${ep.task_id} · Episode ${ep.episode_idx}</strong></div>
    <div class="h2h-controls">
      <label class="episode-jump">同报告逐局切换 <select id="episode-select">${manifest.map(item =>
        `<option value="${esc(item.sample_id)}" ${item === ep ? 'selected' : ''}>Task ${item.task_id} · Ep ${item.episode_idx}</option>`).join('')}</select></label>
      <a id="rep-prev" class="ghost-btn" href="${move(-1)}">← 上一局 (K)</a>
      <span class="mono">${index+1} / ${pool.length}</span>
      <a id="rep-next" class="ghost-btn" href="${move(1)}">下一局 (J) →</a>
    </div>
  </div>
  <header class="detail-header replay-header">
    <h1>${name} — Task ${ep.task_id} / Episode ${ep.episode_idx}</h1>
    ${replaySwitcher(reports,reportId,recordings,sid)}
    <p class="task-strip"><span class="task-en" lang="en">${esc(doc?.task_description || ep.task_description)}</span>${zh ? `<span class="task-zh">${esc(zh)}</span>` : ''}
      ${ep.category ? `<span class="neutral-tag">${esc(ep.category_label)} · ${esc(ep.category)}</span>` : ''}</p>
  </header>
  ${pairNote ? `<div class="paired-note">${summary}<p>本局录像和动作序列对应 ${tracks.map(id => esc(trackName(id,doc))).join(' 与 ')}。</p></div>` : ''}
  <div class="replay-workspace">
    <section class="surface-card media-stage">
      ${doc ? mediaHtml(doc) : `<section class="outcome-pane"><h2>同初态执行结果</h2>
        <p>${record ? '回放文件暂时不可用，以下为原报告结果。' : '本局保留了成败和步数，尚未录制相机画面与动作序列。'}</p>
        <div class="timeline">${[ea,eb].map((e,i) => {
          const o = i ? outB : outA;
          const max = Math.max(outA?.steps || 0,outB?.steps || 0,1);
          return `<div><strong>${i?'B':'A'} · ${esc(shortMethod(e))}</strong>
            ${o?.steps == null ? '步数未记录' : `${o.steps} 步 · ${o.ok ? '成功' : '失败'}<svg width="100%" height="14" role="img" aria-label="执行步数">
            <rect width="100%" height="12" rx="2" fill="var(--sunken)"/>
            <rect width="${100*o.steps/max}%" height="12" rx="2" fill="${o.ok ? 'var(--s-good)' : 'var(--s-bad)'}"/></svg>`}</div>`;
        }).join('')}</div>
        <p class="hash-label">初态哈希 <code>${esc(ep.init_sha || '未记录')}</code></p>
        ${readOnly ? '' : '<button id="replay-rerun-record" class="ghost-btn">新建评测并录制失败局</button>'}
      </section>`}
      ${differences.length ? `<p class="media-note">${differences.join(' ')} 榜单以原报告为准。</p>` : ''}
    </section>
    <aside class="surface-card rollout-inspector">
      <div class="seg-group" id="replay-insp-tabs" role="group" aria-label="逐局记录">
        <button data-itab="rollout">动作序列 (Rollout)</button>
        <button data-itab="all">同初态全方案</button><button data-itab="raw">原始记录 (JSON)</button>
      </div>
      <div id="replay-insp-body">
        <section data-panel="rollout">${doc ? `<div class="rollout-toolbar">
          <div class="seg-group" id="rollout-method-pills">
            ${tracks.map(mid => `<button data-track="${esc(mid)}">${esc(trackName(mid,doc))} 动作序列</button>`).join('')}
          </div>
          <label class="toggle-inline"><input type="checkbox" id="rollout-follow" checked>跟随播放高亮</label></div>
          <div id="rollout-list" tabindex="0" aria-label="按动作块查看仿真步骤"></div>` : `<div class="outcome-pane">
          ${summary}</div>`}
        </section>
        <section data-panel="all" hidden><div class="table-wrap"><table class="data-table outcome-table">
          <thead><tr><th>方案</th><th>结果</th><th>步数</th><th>设为对照</th></tr></thead>
          <tbody>${entries.map(e => {
            const id = e.method_id, o = outcomes[id]?.[sid];
            return `<tr><td><a href="${methodUrl(e)}">${esc(shortMethod(e))}</a></td>
              <td>${!o ? '缺失' : o.ok ? '成功' : '失败'}</td><td>${o?.steps ?? '—'}</td>
              <td>${['A','B'].map(side => {
                const [left,right] = side === 'A' ? [id,id === b ? a : b] : [id === a ? b : a,id];
                const on = (side === 'A' ? a : b) === id;
                return `<a class="method-switch-pill ${on ? 'active' : ''}" href="${replayUrl(rep,sid,left,right,'all')}&panel=all" aria-label="${esc(shortMethod(e))} 设为 ${side}">${side}</a>`;
              }).join('')}</td></tr>`;
          }).join('')}</tbody></table></div>${summary}</section>
        <section data-panel="raw" hidden><pre class="raw-pre" id="episode-json"></pre></section>
      </div>
    </aside>
  </div>`;
  function inspect(tab) {
    activate('#replay-insp-tabs button','itab',tab);
    for (const p of all('[data-panel]',root)) p.hidden = p.dataset.panel !== tab;
    if (tab === 'raw') {
      const raw = {episode:ep, outcomes:Object.fromEntries(entries.map(e => [e.method_id,outcomes[e.method_id]?.[sid]]))};
      if (doc) raw.rollout = Object.fromEntries(Object.entries(doc.methods).map(([id,track]) =>
        [id, {total_steps:track.total_steps,start_pose:track.start_pose,turns:track.turns}]));
      byId('episode-json').textContent = JSON.stringify(raw,null,2);
    }
    if (tab === 'rollout' && doc) byId('rollout-follow').onchange();
  }
  if (doc) setupPlayback(doc,ep,world);
  inspect(query.get('panel') === 'all' ? 'all' : 'rollout');
  for (const button of all('[data-itab]', root)) button.onclick = () => inspect(button.dataset.itab);
  byId('episode-select').onchange = e => { location.hash = replayUrl(rep,e.target.value,a,b,'all'); };
  const rerun = byId('replay-rerun-record');
  if (rerun) rerun.onclick = () => openCreateDrawer({model:baseline.model_family,method:b,suite:ep.suite,record:'failures'});
  keyNavHandler = e => {
    if (!$('create').hidden || e.altKey || e.ctrlKey || e.metaKey || e.target.closest('input,select,textarea')) return;
    if (e.key.toLowerCase() === 'j') location.hash = move(1);
    if (e.key.toLowerCase() === 'k') location.hash = move(-1);
  };
  window.addEventListener('keydown',keyNavHandler);
}


/* ---------- VIEW 4: RUNS & ARCHIVED REPORTS (#runs) ---------- */
const BATCH_STATUS = {
  idle: '等待运行', running: '运行中', paused: '已暂停', interrupted: '异常中断 · 可断点续跑',
  partial: '部分中断 · 可断点续跑', complete: '已完成'
};
let batchTimer, batchRequest = 0;

function batchJob(job) {
  const p = job.progress;
  const methods = job.methods.map(id => {
    const state = job.completed_methods.includes(id) ? 'done' : job.current_method === id ? 'current' : 'pending';
    return `<span class="${state}">${state === 'done' ? '✓ ' : ''}${esc(prettyMethod(id))}</span>`;
  });
  const partials = Object.entries(p.partial_tasks).map(([task,n]) => `任务 ${esc(task)} · ${n}/${job.trials} 回合`);
  const label = esc(job.title || `${job.model} · ${job.benchmark}`);
  const devices = job.status === 'running' ? batchDevices(job) : [];
  const state = BATCH_STATUS[job.status] + (devices.length ? ' · GPU ' + devices.join(' / ') : '');
  const progress = `${job.completed_methods.length} / ${job.methods.length} 个方案`;
  const report = job.report_json.split('/').pop().replace(/\.json$/, '');
  return `<div class="batch-job" data-state="${esc(job.status)}">
    <div class="batch-name">
      <strong>${job.completed_methods.length ? `<a href="#leaderboard?report=${encodeURIComponent(report)}">${label} ↗</a>` : label}</strong>
      <small>${job.status === 'complete' ? '' : esc(state) + ' · '}已完成 ${progress}</small>
    </div>
    <div class="batch-methods">${methods.join('')}</div>
    <div class="batch-counts">
      <div><b>${esc(prettyMethod(p.method))}</b><span>任务 ${p.tasks_done} / ${p.tasks_total}</span>
        <span>回合 ${p.episodes_done} / ${p.episodes_total}</span></div>
      <progress aria-label="${label} 已保存回合" max="${p.episodes_total}" value="${p.episodes_done}"></progress>
      ${partials.length ? `<small>${partials.join('　')}</small>` : ''}
    </div>
  </div>`;
}

function renderBatch(queue) {
  const card = $('batch-card');
  card.hidden = readOnly && !queue?.jobs?.length;
  if (card.hidden) return;
  const {status, jobs, supervisor_alive: alive} = queue;
  const running = jobs.filter(job => job.status === 'running');
  const visibleJobs = running.concat(jobs.filter(job => job.status !== 'running'));
  card.dataset.state = status;
  $('batch-status').textContent = status === 'paused' && alive ? '正在暂停…' :
    running.length > 1 ? `运行中 · ${running.length} 项并行` : BATCH_STATUS[status];
  $('batch-pause').disabled = status !== 'running';
  $('batch-resume').disabled = alive || !jobs.length || status === 'complete';
  $('batch-jobs').innerHTML = jobs.length ? visibleJobs.map(batchJob).join('') :
    '<p class="empty">暂无任务。可在终端运行 <code>python tools/resumable_batch.py enqueue --preset v7-expansion</code> 加入预设任务。</p>';
  $('batch-note').hidden = !jobs.length;
  $('batch-note').textContent = queue.error || '每回合结束后自动保存。继续运行时，从上次未完成的回合开始。';
}

async function refreshBatch(action) {
  const rev = routeRevision, request = ++batchRequest;
  clearTimeout(batchTimer);
  if (readOnly) return renderBatch(window.EMBODIQ_DEMO.batch);
  if (action) {
    notice('');
    $('batch-pause').disabled = $('batch-resume').disabled = true;
  }
  let delay = 4000;
  try {
    const queue = await (action ? api('batch/' + action, {}) : api('batch'));
    if (rev !== routeRevision || request !== batchRequest) return;
    renderBatch(queue);
    refreshTopGpuStatus(queue);
    if (queue.status === 'paused' && queue.supervisor_alive) delay = 750;
  } catch (err) {
    if (rev === routeRevision && request === batchRequest) notice(err.message);
  } finally {
    if (rev === routeRevision && request === batchRequest) batchTimer = setTimeout(refreshBatch, delay);
  }
}

$('batch-pause').onclick = () => refreshBatch('pause');
$('batch-resume').onclick = () => refreshBatch('resume');

async function loadRunsView(_query, rev) {
  refreshBatch();
  const [repRes, runRes] = await Promise.all([api('reports'), api('runs')]);
  if (rev !== routeRevision) return;
  let reports = repRes.reports || [];
  const runs = runRes.runs || [];
  const host = $('runs-root');

  let pendingDelete = null;

  function draw() {
    const runsHtml = runs.length ? `
      <section class="runs-group">
        <h2>平台评测任务队列 (${runs.length})</h2>
        <div class="surface-card">
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>运行编号 / 名称</th><th>状态</th><th>模型与方法</th><th class="num">阶段进度</th><th>显卡</th><th class="num">操作</th></tr></thead>
              <tbody>
                ${runs.map(r => {
                  const confirming = pendingDelete === `run:${r.run_id}`;
                  return `<tr>
                    <td><strong>${esc(r.name || r.run_id)}</strong><span class="ci-sub mono">${esc(r.run_id)}</span></td>
                    <td><span class="neutral-tag">${esc(PHASE_LABELS[r.phase] || r.phase)}</span></td>
                    <td>${esc((r.models || []).join(', '))} · ${esc((r.methods || []).map(m => prettyMethod(m)).join(' / '))}</td>
                    <td class="num">${r.completed ?? 0} / ${r.total ?? 0}</td>
                    <td>${(r.gpus || []).map(g => `GPU ${g}`).join(', ') || '-'}</td>
                    <td class="num">
                      ${!readOnly && r.active ? `<button type="button" class="ghost-btn" data-cancel-run="${esc(r.run_id)}">停止</button>` : ''}
                      ${!readOnly && !r.active && r.phase !== 'complete' && !confirming ?
                        `<button type="button" class="ghost-btn" data-resume-run="${esc(r.run_id)}">▶ 继续运行</button>` : ''}
                      ${!readOnly && !r.active ? (
                        confirming
                          ? `<span class="confirm-inline"><button type="button" class="primary-btn" data-confirm-del-run="${esc(r.run_id)}">确认移入回收站</button><button type="button" class="ghost-btn" data-cancel-del>取消</button></span>`
                          : `<button type="button" class="link-btn" data-ask-del="run:${esc(r.run_id)}">删除</button>`
                      ) : ''}
                    </td>
                  </tr>`;
                }).join('')}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    ` : '';

    const byModel = new Map();
    for (const r of reports) {
      const g = r.group || r.model || '已归档报告';
      if (!byModel.has(g)) byModel.set(g, []);
      byModel.get(g).push(r);
    }

    const repsHtml = [...byModel.entries()].map(([mName, list]) => `
      <section class="runs-group">
        <h2>${esc(mName)} · 已归档闭环评测报告 (${list.length})</h2>
        <div class="surface-card">
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>基准与报告文件</th><th class="num">同初态局数</th><th class="num">参评方案数</th><th>逐层扫描</th><th>更新日期</th><th class="num">操作</th></tr></thead>
              <tbody>
                ${list.map(r => {
                  const confirming = pendingDelete === `rep:${r.report_id}`;
                  return `<tr>
                    <td>
                      <strong>${esc(r.benchmark)}</strong>
                      <span class="ci-sub mono">${esc(r.file)}</span>
                    </td>
                    <td class="num">n = ${r.max_n}</td>
                    <td class="num">${r.n_entries} 种</td>
                    <td>${r.has_selector ? '<span class="gate-icon pass">✓</span> 含双向敏感度与配方' : '<span class="muted-txt">仅闭环结果</span>'}</td>
                    <td class="mono">${esc(r.date)}</td>
                    <td class="num">
                      <a class="watch-pill" href="#leaderboard?report=${encodeURIComponent(r.report_id)}">查看榜单</a>
                      <a class="watch-pill" href="#method?report=${encodeURIComponent(r.report_id)}&tol=${riskLimit}">逐局矩阵与配方</a>
                      ${!readOnly ? (
                        confirming
                          ? `<span class="confirm-inline"><button type="button" class="primary-btn" data-confirm-del-rep="${esc(r.report_id)}">确认移入 .trash</button><button type="button" class="ghost-btn" data-cancel-del>取消</button></span>`
                          : `<button type="button" class="link-btn" data-ask-del="rep:${esc(r.report_id)}">删除</button>`
                      ) : ''}
                    </td>
                  </tr>`;
                }).join('')}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    `).join('');

    host.innerHTML = (runsHtml + repsHtml) || empty('暂无运行记录或评测报告。');

    for (const b of all('[data-ask-del]', host)) {
      b.onclick = () => { pendingDelete = b.dataset.askDel; draw(); };
    }
    for (const b of all('[data-cancel-del]', host)) {
      b.onclick = () => { pendingDelete = null; draw(); };
    }
    for (const b of all('[data-confirm-del-rep]', host)) {
      b.onclick = async () => {
        const id = b.dataset.confirmDelRep;
        b.disabled = true;
        try {
          await api(`reports/${encodeURIComponent(id)}/delete`, {confirm: id});
          boardData = null;
          reportCache.delete(id);
          await loadRunsView(new URLSearchParams(), routeRevision);
        } catch (err) {
          notice(err.message);
          b.disabled = false;
        }
      };
    }
    for (const b of all('[data-confirm-del-run]', host)) {
      b.onclick = async () => {
        const id = b.dataset.confirmDelRun;
        b.disabled = true;
        try {
          await api(`runs/${encodeURIComponent(id)}/delete`, {confirm: id});
          boardData = null;
          await loadRunsView(new URLSearchParams(), routeRevision);
        } catch (err) {
          notice(err.message);
          b.disabled = false;
        }
      };
    }
    for (const b of all('[data-cancel-run], [data-resume-run]', host)) {
      b.onclick = async () => {
        b.disabled = true;
        const id = b.dataset.resumeRun || b.dataset.cancelRun;
        const run = runs.find(r => r.run_id === id);
        const action = b.dataset.resumeRun ? 'resume' : 'cancel';
        const body = action === 'resume' ? {accept_code_change: true} : {};
        if (action === 'resume' && run.gpus?.length) body.gpus = run.gpus;
        try {
          await api(`runs/${encodeURIComponent(id)}/${action}`, body);
          if (rev === routeRevision) await loadRunsView(_query, rev);
        } catch (err) {
          notice(err.message);
          b.disabled = false;
        }
      };
    }
  }

  draw();
  watchReports(rev, reports, latest => {
    reports = latest;
    draw();
  });
}

$('refresh').onclick = () => {
  boardData = null;
  reportCache.clear();
  route();
};

/* ---------- VIEW 5: INTEGRATE 5-MODE CONTRACT EXPLORER (#assets) ---------- */
const TEMPLATES = {
  quant: [
    'quant_plugin_template.py',
    `"""EmbodiQ 自定义量化算法插件模板（上传后热加载至「新建评测 → 量化方案」）。"""
import torch
from torch import nn
from embodiq.quant.registry import register_method


class MyCustomQuantLinear(nn.Module):
    def __init__(self, weight_q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("scale", scale)
        self.bias = nn.Parameter(bias) if bias is not None else None

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128, calib_inputs=None):
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 7.0
        wq = torch.clamp(torch.round(w / scale), -8, 7).to(torch.int8)
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        return cls(wq, scale.to(linear.weight.dtype), bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(x.dtype) * self.scale.to(x.dtype)
        return nn.functional.linear(x, w, self.bias)


@register_method("my_custom_w4", w_bit=4, format="int4")
def build_quant_layer(linear: nn.Linear, spec, calib_inputs=None) -> nn.Module:
    return MyCustomQuantLinear.from_linear(linear, group_size=spec.group_size, calib_inputs=calib_inputs)
`
  ],
  model: [
    'model_adapter_template.py',
    `"""EmbodiQ 具身策略模型适配器模板（暴露统一闭环动作接口与可量化线性层根模块）。"""
import numpy as np
from embodiq.core.types import ActionChunk, GripperConvention, MemoryReport, Policy, PolicySpec


class MyCustomVLAPolicy(Policy):
    def __init__(self, checkpoint, suite: str, *, device_index: int = 0, quant_apply=None):
        self.checkpoint = str(checkpoint)
        self.suite = suite
        self.quant_apply = quant_apply
        self.model = None
        self.spec = PolicySpec(
            model_id="my-custom-vla",
            family="custom",
            checkpoint=self.checkpoint,
            cameras=("agentview",),
            env_resolution=256,
            uses_proprio=True,
            chunk_size=8,
            default_replan_steps=8,
            gripper=GripperConvention.ENV_NATIVE_BINARIZED,
            torch_dtype="bfloat16",
        )

    def quantization_roots(self) -> dict[str, object]:
        return {"model": self.model}

    def load(self) -> None:
        if self.quant_apply is not None and self.model is not None:
            self.quant_report = self.quant_apply(self.quantization_roots(), "custom")

    def reset(self, *, task_id: int, episode_idx: int, task_description: str, seed: int) -> None:
        pass

    def act(self, obs) -> ActionChunk:
        return ActionChunk(actions=np.zeros((1, 7), dtype=np.float32), num_valid=1)

    def memory_footprint(self) -> MemoryReport:
        return MemoryReport()

    def unload(self) -> None:
        self.model = None
`
  ],
  report: [
    'closed_loop_report_template.json',
    JSON.stringify({
      schema: 'closed_loop_v1',
      status: 'completed',
      model: 'MyVLA-7B',
      benchmark: 'libero',
      task_suite: 'libero_10',
      device: 'NVIDIA Jetson AGX Orin 64GB',
      seed: 42,
      groups: {
        fp16: {label: 'FP16（基线）', n: 100, success: 90, sr: 0.90, query_p50_ms: 120.0, peak_vram_mib: 14200.0},
        my_custom_w4: {label: 'MyCustom W4', n: 100, success: 88, sr: 0.88, query_p50_ms: 78.5, peak_vram_mib: 4600.0}
      },
      paired_comparisons: {
        my_custom_w4: {
          n: 100, n11: 87, n10: 3, n01: 1, n00: 9,
          delta_sr: -0.02, p_value: 0.625,
          validation: {status: 'VALID'}
        }
      }
    }, null, 2) + '\n'
  ],
  recipe: [
    'keep_bf16_template.json',
    JSON.stringify({
      schema: 'embodiq/keep_bf16/1',
      budget: 0.05,
      checkpoint: '/workspace/emb_env/checkpoints/VLA-Adapter',
      keep_bf16: [
        'language_model.model.layers.31.self_attn.o_proj',
        'language_model.model.layers.30.mlp.down_proj',
        'language_model.model.layers.29.mlp.gate_proj'
      ]
    }, null, 2) + '\n'
  ]
};

const CONTRACT_SPECS = {
  checkpoint: [
    {file: 'config.json', tag: '必需', desc: '模型主干架构、隐藏层维度与视觉-语言融合超参数。', filename: 'config.json', code: '{\n  "architectures": ["OpenVLAForActionPrediction"],\n  "torch_dtype": "bfloat16",\n  "n_action_bins": 256\n}\n'},
    {file: 'preprocessor_config.json', tag: '必需', desc: '相机输入分辨率（如 224×224）与双视觉主干通道归一化均值/方差。', filename: 'preprocessor_config.json', code: '{\n  "image_resize_strategy": "resize-naive",\n  "input_sizes": [[3, 224, 224]]\n}\n'},
    {file: 'tokenizer.model / tokenizer.json', tag: '必需', desc: '自然语言任务指令分词器词表及特殊控制符映射。', filename: 'tokenizer_config.json', code: '{\n  "tokenizer_class": "LlamaTokenizer",\n  "model_max_length": 2048\n}\n'},
    {file: 'dataset_statistics.json', tag: '必需', desc: '7-DoF 末端执行器动作反归一化 q01/q99 分位数与均值；缺失会导致机械臂动作幅度失真。', filename: 'dataset_statistics.json', code: '{\n  "libero_10": {\n    "action": {\n      "q01": [-0.74, -0.82, -0.93, -0.12, -0.16, -0.24, 0.0],\n      "q99": [0.93, 0.88, 0.92, 0.13, 0.17, 0.22, 1.0]\n    }\n  }\n}\n'},
    {file: '*.safetensors / *.pt', tag: '必需', desc: '视觉编码器、语言主干与动作头权重分片（支持多文件分片自动拼装）。', filename: 'directory_tree.txt', code: 'VLA-Adapter/\n├── config.json\n├── preprocessor_config.json\n├── tokenizer.model\n├── tokenizer_config.json\n├── dataset_statistics.json\n├── model-00001-of-00004.safetensors\n└── model-00004-of-00004.safetensors\n'}
  ],
  quant: [
    {file: '@register_method(...)', tag: '核心入口', desc: '声明量化方法唯一 ID、目标权重位宽 w_bit 与存储格式，上传后立即可在新建评测中勾选。', filename: TEMPLATES.quant[0], code: TEMPLATES.quant[1]},
    {file: 'QuantSpec 参数约定', tag: '接口契约', desc: '统一传入 group_size、keep_bf16 高精度保留层集合与自定义扩展参数。', filename: 'quant_spec_doc.py', code: '# spec 字段结构：\n# spec.group_size: int = 128\n# spec.keep_bf16: set[str]  # 命中集合的层自动跳过低比特替换，保留原 BF16\n# calib_inputs: Tensor | None  # 512 帧校准激活输入（无需校准方法为 None）\n'},
    {file: 'forward() 数值契约', tag: 'Doctor 校验', desc: '输出张量 dtype 与 shape 须与原 nn.Linear 一致，体检模块将自动校验真核与模拟量化 MAE。', filename: TEMPLATES.quant[0], code: TEMPLATES.quant[1]}
  ],
  adapter: [
    {file: 'PolicySpec 元数据', tag: '必需', desc: '声明相机视角名称、图像分辨率、chunk_size、重规划步数与夹爪二值化约定。', filename: TEMPLATES.model[0], code: TEMPLATES.model[1]},
    {file: 'quantization_roots()', tag: '必需', desc: '返回允许统一量化器递归扫描并替换 nn.Linear 的根模块字典。', filename: TEMPLATES.model[0], code: TEMPLATES.model[1]},
    {file: '跨环境 WebSocket 远程策略', tag: '可选异构', desc: '针对依赖冲突的独立环境（如 π0 / GR00T），无需合并依赖，直接以 --model remote 评测。', filename: 'remote_policy_note.sh', code: '# 在模型自身 Conda 环境中启动策略推理端：\npython -m embodiq.remote.serve_policy --port 8000 --checkpoint /path/to/ckpt\n\n# 在 EmbodiQ 中直接发起同初态闭环评测：\nembodiq evaluate --model remote --remote-url ws://127.0.0.1:8000 --suite libero_10\n'}
  ],
  report: [
    {file: 'closed_loop_v1 顶层与 groups', tag: '必需', desc: '声明模型、基准、硬件设备、seed 以及各精度方案的样本数 n、成功数与耗时显存。', filename: TEMPLATES.report[0], code: TEMPLATES.report[1]},
    {file: 'paired_comparisons 四格计数', tag: '必需', desc: '提供都成功、退化、新增成功和都失败的局数（四项之和须严格等于 n），计算退化率的 95% 单侧上界。', filename: TEMPLATES.report[0], code: TEMPLATES.report[1]}
    ,{file: '逐局记录 (.jsonl)', tag: '可选', desc: '每行一个方法的一局。首行包含报告信息，任务、局号和初始状态哈希应逐局一致。', filename: 'episodes.jsonl',
      code: ['fp16','rtn_uniform'].map(method => JSON.stringify({model:'MyVLA',benchmark:'LIBERO-Long',task_suite:'libero_10',device:'A800',seed:42,method,task_id:0,episode_idx:0,init_sha:'example-state-0',success:method==='fp16',steps:230})).join('\n')}
  ],
  recipe: [
    {file: 'embodiq/keep_bf16/1', tag: '必需', desc: '指定保留为 BF16 高精度的线性层模块全路径列表，可在方法详情页滑杆实时生成。', filename: TEMPLATES.recipe[0], code: TEMPLATES.recipe[1]}
  ]
};

function downloadTextFile(filename, text, mime) {
  const type = mime || (filename.endsWith('.json') ? 'application/json' : 'text/x-python');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type}));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

$('tpl-quant').onclick = () => downloadTextFile(...TEMPLATES.quant);
$('tpl-model').onclick = () => downloadTextFile(...TEMPLATES.model);
$('tpl-report').onclick = () => downloadTextFile(...TEMPLATES.report);

function renderContractExplorer() {
  const list = CONTRACT_SPECS[integrateMode] || CONTRACT_SPECS.checkpoint;
  if (activeContractIdx >= list.length) activeContractIdx = 0;

  // If checkpoint mode and we scanned a real directory, enrich status & live file tree!
  const scanned = integrateMode === 'checkpoint' ? lastScannedModels[0] : null;

  $('contract-list').innerHTML = list.map((item, idx) => {
    const matchedFile = scanned?.files?.[idx];
    const badgeHtml = matchedFile
      ? `<span class="gate-icon ${matchedFile.ok ? 'pass' : 'fail'}">${matchedFile.ok ? '✓ 已就绪' : '✕ 缺失'}</span>`
      : `<span class="neutral-tag">${esc(item.tag)}</span>`;
    return `<button type="button" class="contract-item ${idx === activeContractIdx ? 'active' : ''}" data-cidx="${idx}">
      <div class="contract-item-top">
        <code>${esc(item.file)}</code>
        ${badgeHtml}
      </div>
      <p>${esc(item.desc)}</p>
    </button>`;
  }).join('');

  const cur = list[activeContractIdx];
  $('contract-preview-title').textContent = scanned && activeContractIdx === 4
    ? `实时扫描目录树：${scanned.path}`
    : `示例文件：${cur.filename}`;

  const liveTree = (scanned && Array.isArray(scanned.files))
    ? `${scanned.name}/ (${num(scanned.size_gib, 2)} GiB · 识别架构: ${scanned.family})\n` +
      scanned.files.map(f => `├─ ${f.ok ? '✓' : '✕'} ${f.pattern.padEnd(32)} # ${f.role}${f.found?.length ? ` (${f.found.slice(0, 2).join(', ')})` : ''}`).join('\n')
    : null;

  const previewText = (integrateMode === 'checkpoint' && liveTree && activeContractIdx === 4) ? liveTree : cur.code;
  $('contract-code').textContent = previewText;

  $('contract-copy').onclick = () => copyText($('contract-copy'),previewText);
  $('contract-download').onclick = () => downloadTextFile(cur.filename, cur.code);

  for (const btn of all('#contract-list .contract-item')) {
    btn.onclick = () => {
      activeContractIdx = Number(btn.dataset.cidx);
      renderContractExplorer();
    };
  }
}

function setIntegrateMode(mode) {
  integrateMode = mode;
  activeContractIdx = 0;
  for (const b of all('#integrate-tabs button')) b.classList.toggle('active', b.dataset.mode === mode);
  renderContractExplorer();
}

for (const b of all('#integrate-tabs button')) {
  b.onclick = () => setIntegrateMode(b.dataset.mode);
}

async function scanLocalModels() {
  const host = $('scan-results');
  if (readOnly) {
    host.innerHTML = empty('只读数据快照无法扫描服务器本地路径；启动 embodiq web 后可零拷贝扫描注册。');
    return;
  }
  const path = $('scan-path').value.trim();
  host.innerHTML = empty('正在扫描服务器目录并核对权重文件契约…');
  try {
    const {scanned_root, items} = await api('assets/scan', {path});
    lastScannedModels = items || [];
    renderContractExplorer();
    if (!items.length) {
      host.innerHTML = empty(`在 ${scanned_root} 下未检测到包含权重或 config.json 的子目录。`);
      return;
    }
    host.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th>目录名（点击右侧预览结构）</th><th>识别架构</th><th class="num">权重体积</th><th>文件检查</th><th class="num">操作</th></tr></thead>
      <tbody>${items.map((it, idx) => `<tr data-preview-scan="${idx}" class="click-ptr">
        <td><code>${esc(it.name)}</code></td>
        <td><span class="neutral-tag">${esc(it.family)}</span></td>
        <td class="num">${num(it.size_gib, 2)} GiB</td>
        <td><span class="gate-icon ${it.ready ? 'pass' : 'warn'}">${it.ready ? '✓' : '?'}</span> ${esc(it.detail)}</td>
        <td class="num">${
          it.registered
            ? '<span class="good-txt">✓ 已注册</span>'
            : it.ready
              ? `<button type="button" class="primary-btn" data-reg-idx="${idx}">添加</button>`
              : '<span class="muted-txt">待补齐文件</span>'
        }</td>
      </tr>`).join('')}</tbody>
    </table></div>`;

    for (const tr of all('[data-preview-scan]', host)) {
      tr.onclick = e => {
        if (e.target.closest('button')) return;
        const picked = items[Number(tr.dataset.previewScan)];
        lastScannedModels = [picked, ...items.filter(x => x !== picked)];
        activeContractIdx = 4;
        renderContractExplorer();
      };
    }
    for (const btn of all('[data-reg-idx]', host)) {
      btn.onclick = async () => {
        const it = items[Number(btn.dataset.regIdx)];
        btn.disabled = true;
        try {
          await api('assets/register-local', {path: it.path, name: it.name});
          await scanLocalModels();
          await refreshAssetsList();
        } catch (err) {
          notice(err.message);
          btn.disabled = false;
        }
      };
    }
  } catch (err) {
    host.innerHTML = empty(err.message);
  }
}
$('scan-btn').onclick = scanLocalModels;

/* Folder chunked upload */
const folderInput = $('folder-input'), folderBtn = $('folder-upload-btn'), folderStatus = $('folder-status');
folderInput.onchange = () => {
  const files = [...(folderInput.files || [])];
  folderBtn.disabled = readOnly || !files.length;
  folderStatus.textContent = files.length ? `已选本地文件夹，共 ${files.length} 个文件` : '';
};
folderBtn.onclick = async () => {
  const files = [...(folderInput.files || [])];
  if (readOnly || !files.length) return;
  folderBtn.disabled = true;
  try {
    const stripRoot = p => p.includes('/') ? p.slice(p.indexOf('/') + 1) : p;
    const folderName = (files[0].webkitRelativePath || files[0].name).split('/')[0] || 'uploaded_checkpoint';
    const manifest = files.map(f => ({path: stripRoot(f.webkitRelativePath || f.name), size: f.size}));
    folderStatus.textContent = '正在初始化分片上传会话…';
    const created = await api('assets', {
      name: folderName,
      kind: 'checkpoint',
      family: $('folder-family').value,
      suites: caps?.suites?.length ? [caps.suites[0]] : ['libero_10'],
      files: manifest
    });
    const chunkSize = 4 * 1024 * 1024;
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      for (let off = 0; off < f.size || (f.size === 0 && off === 0); off += chunkSize) {
        const res = await fetch(`/api/assets/${created.id}/files/${i}?offset=${off}`, {
          method: 'PUT',
          headers: {'Content-Type': 'application/octet-stream', 'X-Embodiq-Token': caps.csrf_token},
          body: f.slice(off, off + chunkSize)
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.error || `分片上传失败 (${res.status})`);
        }
        folderStatus.textContent = `正在流式上传 (${i + 1}/${files.length})：${f.name}`;
        if (f.size === 0) break;
      }
    }
    const done = await api(`assets/${created.id}/complete`, {});
    folderStatus.textContent = done.status === 'ready'
      ? `✓ 权重目录「${folderName}」上传并通过完整性校验`
      : `已上传，校验提示：${(done.messages || []).join('；')}`;
    folderInput.value = '';
    await refreshAssetsList();
  } catch (err) {
    folderStatus.textContent = err.message || '上传失败';
    folderBtn.disabled = false;
  }
};


/* Browser-only submission preparation. No requests are made on file selection. */
const fileInput = $('file'), uploadSubmit = $('upload-submit');
let prepared, fileRevision = 0;
const validCount = n => Number.isSafeInteger(n) && n >= 0;
function requireField(ok,message) {
  if (!ok) throw new Error(message);
}
function reportFromEpisodes(rows, metadata = rows[0]) {
  requireField(Array.isArray(rows) && rows.length,'缺少逐局记录');
  const {model,benchmark,device,seed,task_suite} = metadata;
  const maps = new Map();
  for (const [index,r] of rows.entries()) {
    const prefix = `第 ${index+1} 条记录`;
    for (const key of ['model','benchmark','device','seed','task_suite']) {
      requireField(r[key] == null || r[key] === metadata[key],prefix+' 的 '+key+' 不一致');
    }
    requireField(typeof r.method === 'string' && r.method.trim() && validCount(r.task_id) && validCount(r.episode_idx),prefix+' 缺少方法、任务编号或局号');
    requireField(typeof r.init_sha === 'string' && r.init_sha.trim() && typeof r.success === 'boolean',prefix+' 需要初始状态哈希和布尔值 success');
    requireField((r.steps == null || validCount(r.steps)) && (!r.status || (r.status === 'success') === r.success),prefix+' 步数或成败记录不一致');
    if (!maps.has(r.method)) maps.set(r.method,new Map());
    const samples = maps.get(r.method), key = r.task_id+'/'+r.episode_idx;
    requireField(!samples.has(key),prefix+' 重复');
    samples.set(key,r);
  }
  const fp = maps.get('fp16') || maps.get('fp_fp');
  requireField(fp,'缺少 FP16 逐局记录');
  const n = fp.size, groups = Object.create(null), paired_comparisons = Object.create(null);
  for (const [method,samples] of maps) {
    requireField(samples.size===n,method+' 与 FP16 局数不同');
    const p = {n,n11:0,n10:0,n01:0,n00:0};
    for (const [key,a] of fp) {
      const b = samples.get(key);
      requireField(a.init_sha === b?.init_sha && a.category === b?.category,method+' 与 FP16 的初始状态或扰动不匹配，任务/局号 '+key);
      p['n'+Number(a.success)+Number(b.success)]++;
    }
    groups[method] = {n,success:p.n11+p.n01,sr:(p.n11+p.n01)/n};
    if (samples !== fp) paired_comparisons[method] = p;
  }
  return {schema:'closed_loop_v1',model,benchmark,task_suite,device,seed,groups,paired_comparisons,episode_rows:rows};
}
function validateReport(data) {
  requireField(data?.schema === 'closed_loop_v1','报告格式应为 closed_loop_v1');
  requireField([data.model,data.benchmark,data.device || data.hardware].every(v => typeof v === 'string' && v.trim()) && validCount(data.seed),'请填写模型、基准、设备和随机种子');
  const groups = data.groups, pairs = data.paired_comparisons;
  const fp = groups?.fp16 || groups?.fp_fp;
  requireField(fp && !(groups.fp16 && groups.fp_fp) && Object.keys(groups).length>1 && pairs,'需要一份 FP16（基线）、量化结果和配对计数');
  const measured = data.episode_rows && reportFromEpisodes(data.episode_rows,data);
  requireField(!measured || Object.keys(measured.groups).length===Object.keys(groups).length,'逐局记录与汇总的方法数不同');
  const entries = [];
  for (const [id,g] of Object.entries(groups)) {
    requireField(id.trim() && !Object.hasOwn(Object.prototype,id) && !['bf16','baseline','fp32'].includes(id),'方案 ID 无效');
    const {n,success,sr} = g;
    if (g.suite_scores != null) {
      requireField(typeof g.suite_scores === 'object' && !Array.isArray(g.suite_scores), id+' 的 suite_scores 应为维度与成功率的映射');
      for (const [key,value] of Object.entries(g.suite_scores)) {
        if (value === null) continue;
        const rate = typeof value === 'number' ? value : value?.sr ?? value?.success_rate;
        requireField(Number.isFinite(rate) && rate >= 0 && rate <= 1, id+' 的 '+key+' 成功率须在 0–1 之间，未测时填写 null');
      }
    }
    requireField(validCount(n) && n>0 && n===fp.n && validCount(success) && success<=n &&
      Number.isFinite(sr) && sr>=0 && sr<=1 && Math.abs(sr-success/n) <= .000051,id+' 的局数、成功局数或成功率不一致');
    requireField(!measured || (measured.groups[id]?.success === success && measured.groups[id].n === n),id+' 的逐局记录与汇总不符');
    g.sr = +(success/n).toFixed(4);
    const base = g === fp, p = pairs[id];
    if (!base) {
      requireField(p && p.validation?.status !== 'INVALID',id+' 缺少有效的配对计数');
      const {n11,n10,n01,n00} = p;
      requireField((p.n ?? n)===n && [n11,n10,n01,n00].every(validCount) && n11+n10+n01+n00 === n &&
        n11+n10 === fp.success && n11+n01 === success,id+' 的配对计数与成功局数不符');
      requireField(!measured || Object.keys(measured.paired_comparisons[id]).every(k => k==='n' || measured.paired_comparisons[id][k] === p[k]),id+' 的逐局配对与汇总不符');
      Object.assign(p,{n,delta_sr:+((n01-n10)/n).toFixed(4),p_value:+exactMcnemarP(n10,n01).toFixed(5),
        delta_ci95:pairedDeltaCi95(n10,n01,n),validation:{status:measured?'VALID':'SUMMARY_ONLY'}});
      delete p.gate;
      delete p.gates_by_limit;
    }
    entries.push({method_id:id, is_baseline:base, n, success, sr:g.sr, paired:p,
      name: base ? 'FP16（基线）' : METHOD_NAMES[id] || g.label || id});
  }
  data.source = 'local';
  return entries.sort((a,b) => compareRows({...a,delta_sr:a.paired?.delta_sr},{...b,delta_sr:b.paired?.delta_sr}));
}
function previewReport(data) {
  const entries = validateReport(data);
  $('submission-preview').innerHTML = `<table class="data-table">
    <thead><tr><th>基座模型</th><th>量化方案</th><th>成功率</th><th>相对 FP16</th><th>退化率</th>
    <th>Clopper-Pearson 95% 上界</th><th>判定（退化上限 ${pct(riskLimit,0)}）</th></tr></thead>
    <tbody>${entries.map(r => {
      const g = gateFor(r);
      return `<tr><td>${esc(data.model)}</td><td>${esc(r.name)}</td><td>${pct(r.sr)} · ${r.success}/${r.n}</td>
      <td>${r.is_baseline ? '—' : signedPp(r.paired.delta_sr)+' pp'}</td>
      <td title="${esc(pairTitle(r))}">${r.is_baseline ? '—' : `${pairedBar(r.paired)} ${pct(g.crr)} · ${r.paired.n10}/${g.nFpOk}`}</td>
      <td>${g.ucb == null ? '—' : pct(g.ucb,2)}</td><td>${conclusion(r)}</td></tr>`;
    }).join('')}</tbody></table>`;
}
async function prepareFile(file) {
  const rev = ++fileRevision, status = $('upload-status');
  prepared = null;
  uploadSubmit.disabled = true;
  $('submission-preview').replaceChildren();
  status.textContent = file ? '正在校验…' : '';
  if (!file) return;
  try {
    const content = await file.text();
    if (rev !== fileRevision) return;
    requireField(content.trim(),'文件内容为空');
    const kind = $('kind').value;
    if (!readOnly && /\.py$/i.test(file.name)) {
      prepared = {name:file.name,content};
      status.textContent = '插件注册时会在本地服务器执行。请只注册你信任的 Python 文件。';
      uploadSubmit.textContent = '注册并加载插件';
    } else if (!readOnly && kind === 'recipe') {
      const recipe = JSON.parse(content);
      requireField(Array.isArray(recipe.keep_bf16) && recipe.keep_bf16.every(v => typeof v === 'string'),'配方需包含 keep_bf16 层名数组');
      prepared = {name:file.name,recipe};
      status.textContent = `配方保留 ${recipe.keep_bf16.length} 层。`;
      uploadSubmit.textContent = '注册配方';
    } else {
      requireField(/\.jsonl?$/i.test(file.name),'请选择 JSON 或 JSONL 文件');
      const data = /\.jsonl$/i.test(file.name) ? reportFromEpisodes(content.trim().split(/\r?\n/).map((line,i) => {
        try { return JSON.parse(line); } catch { throw new Error(`第 ${i+1} 行 JSONL 语法错误`); }
      })) : JSON.parse(content);
      previewReport(data);
      status.textContent = data.episode_rows ? '初始状态和逐局计数一致 ✓' : '汇总计数一致 ✓　未附逐局记录，无法核验初始状态。';
      prepared = {name:`submission_${Date.now()}.json`,content:JSON.stringify(data,null,2)+'\n'};
      if (!readOnly) uploadSubmit.textContent = '注册到本地榜单';
    }
    uploadSubmit.disabled = false;
  } catch (e) {
    status.textContent = '校验未通过。'+e.message;
  }
}
fileInput.onchange = () => prepareFile(fileInput.files[0]);
$('kind').onchange = () => {fileInput.value = ''; prepareFile(null);};
$('drop-zone').ondragover = e => {e.preventDefault(); $('drop-zone').classList.add('dragging');};
$('drop-zone').ondragleave = () => $('drop-zone').classList.remove('dragging');
$('drop-zone').ondrop = e => {
  e.preventDefault();
  $('drop-zone').classList.remove('dragging');
  fileInput.value = '';
  prepareFile(e.dataTransfer.files[0]);
};
$('upload').onsubmit = async e => {
  e.preventDefault();
  if (!prepared || uploadSubmit.disabled) return;
  if (readOnly) return downloadTextFile('submission.json',prepared.content);
  const file = prepared;
  uploadSubmit.disabled = true;
  try {
    const saved = file.recipe ? await api('recipes',{...file.recipe,name:file.name}) : await api('plugins',file);
    boardData = null;
    reportCache.clear();
    doctorCache.clear();
    if (prepared === file) {
      $('upload-status').textContent = '已注册到本地工作台 ✓　'+saved.name;
      fileInput.value = '';
      prepared = null;
    }
    caps = await api('capabilities');
    await refreshAssetsList();
  } catch (err) {
    if (prepared === file) uploadSubmit.disabled = false;
    $('upload-status').textContent = err.message;
  }
};
async function copyText(button,content) {
  const text = button.textContent;
  try {
    await navigator.clipboard.writeText(content);
    button.textContent = '✓ 已复制';
  } catch {
    button.textContent = '请选中内容手动复制';
  }
  setTimeout(() => {button.textContent = text;},1500);
}
$('copy-command').onclick = () => copyText($('copy-command'),$('agent-command').textContent);

async function loadAssetsView(query) {
  const mode = query.get('mode') || 'report';
  setIntegrateMode(Object.hasOwn(CONTRACT_SPECS,mode) ? mode : 'report');
  if (readOnly) return;
  fileInput.accept = '.json,.jsonl,.py';
  $('file-help').textContent = '选择 JSON、JSONL 或可信的本地 Python 插件。';
  $('submit-help').textContent = '注册到本地工作台，公开榜单需另行提交。';
  if (!prepared) uploadSubmit.textContent = '注册到本地榜单';
  await refreshAssetsList();
}

async function refreshAssetsList() {
  const [{plugins: list}, assetRes, recRes] = await Promise.all([
    api('plugins'),
    readOnly ? Promise.resolve({assets: []}) : api('assets').catch(() => ({assets: []})),
    api('recipes').catch(() => ({recipes: []}))
  ]);
  const rows = [
    ...(assetRes.assets || []).map(a => [`<code>${esc(a.name)}</code>`, `上传模型权重 (${esc(a.family)} · ${esc(a.status)})`, `<code>assets/${esc(a.id.slice(0, 8))}</code>`]),
    ...(list || []).map(p => [`<code>${esc(p.name || p.path.split('/').pop())}</code>`, esc(p.kind || '扩展'), `<code>${esc(p.path)}</code>`]),
    ...(recRes.recipes || []).map(r => [`<code>${esc(r.name)}</code>`, `混合精度配方 (保留 ${r.n_layers} 层)`, `<code>${esc(r.name)}</code>`])
  ];
  $('plugins').innerHTML = rows.length
    ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>名称</th><th>资产类型</th><th>路径标识</th></tr></thead><tbody>${rows.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('')}</tbody></table></div>`
    : empty('当前尚未注册额外外部资产；可在上方一键扫描服务器本地权重目录或上传 Python 插件。');
}

/* ---------- SLIDE-OVER MULTI-GPU EVALUATION DRAWER (#create) ---------- */
const createForm = $('create-form');
const createSubmit = $('create-submit');
const CHOICE_GROUPS = ['models', 'methods', 'suites'];
let previewSeq = 0, submittingRun = false;

const modelNeedGib = m => String(m).includes('openvla') ? 18 : 10;
function requiredDrawerGib() {
  const picked = all('#models input:checked').map(i => i.value);
  return picked.length ? Math.max(...picked.map(modelNeedGib)) : 10;
}

function collectDrawerSelection() {
  const fd = new FormData(createForm);
  const name = (fd.get('name') || '').toString().trim();
  const gpus = fd.getAll('gpus').map(Number).filter(Number.isFinite);
  return {
    models: fd.getAll('models'),
    methods: unique(['fp16', ...fd.getAll('methods')]),
    suites: fd.getAll('suites'),
    profile: 'formal',
    gpus,
    wait_seconds: 0,
    ...(name && {name}),
    record: fd.get('record') || 'failures',
    recipe: fd.get('recipe') || ''
  };
}

async function refreshDrawerGpuCards(gpuList) {
  const host = $('gpus');
  if (!host || !gpuList.length) return;
  const reqGib = requiredDrawerGib();
  const mems = await Promise.all(gpuList.map(id =>
    readOnly ? Promise.resolve(null) : api(`gpu-memory?gpu=${id}`).catch(() => null)
  ));
  gpuList.forEach((id, idx) => {
    const card = host.querySelector(`[data-gpu="${id}"]`);
    if (!card) return;
    const m = mems[idx]?.memory || null;
    latestGpuMems.set(id, m);
    const freeEl = card.querySelector('.gpu-free');
    const barHost = card.querySelector('.gpu-bar-host');
    const metaEl = card.querySelector('.gpu-meta');
    if (m && Number.isFinite(m.total_gib) && m.total_gib > 0) {
      const usedPct = Math.min(100, Math.max(0, (m.used_gib / m.total_gib) * 100));
      const fit = m.free_gib >= reqGib;
      freeEl.textContent = fit ? `空闲 ${num(m.free_gib, 1)} GiB` : `空闲 ${num(m.free_gib, 1)}G (需 ≥${reqGib}G)`;
      const lvl = usedPct > 88 ? 'high' : usedPct > 65 ? 'mid' : 'ok';
      if (barHost) barHost.innerHTML = gpuBarSvg(usedPct, lvl);
      metaEl.textContent = `已用 ${num(m.used_gib, 1)} / ${num(m.total_gib, 0)} GiB`;
    } else {
      freeEl.textContent = readOnly ? '离线快照' : '显存未读取';
      if (barHost) barHost.innerHTML = gpuBarSvg(0, 'ok');
      metaEl.textContent = readOnly ? '启动 embodiq web 后读取' : '暂无法采样该卡显存';
    }
  });
}

$('select-fit-gpus').onclick = () => {
  const reqGib = requiredDrawerGib();
  let count = 0;
  for (const box of all('#gpus input[name="gpus"]')) {
    const m = latestGpuMems.get(Number(box.value));
    const fit = Boolean(m && Number.isFinite(m.free_gib) && m.free_gib >= reqGib);
    box.checked = fit;
    if (fit) count++;
  }
  if (!count) notice(`当前未检测到空闲显存 ≥ ${reqGib} GiB 的显卡。`);
  else notice('');
  previewDrawerRun();
};

function ensureMixedCheckedForRecipe() {
  if (!$('recipe').value) return;
  const mixed = all('#methods input:enabled').find(i => i.value.includes('mixed'));
  if (mixed) mixed.checked = true;
}

async function previewDrawerRun() {
  createSubmit.disabled = true;
  const seq = ++previewSeq;
  const est = $('estimate');
  if (readOnly) {
    est.textContent = '当前为只读快照，本地运行 embodiq web 后即可启动多卡评测。';
    return;
  }
  if (submittingRun) return;
  const body = collectDrawerSelection();
  if (CHOICE_GROUPS.some(k => !body[k].length) || !body.gpus.length) {
    est.textContent = '至少选择 1 个模型、1 种量化方案、1 个任务集和 1 张显卡。';
    return;
  }
  if (body.recipe && !body.methods.some(m => m.includes('mixed')) &&
      all('#methods input:enabled').some(i => i.value.includes('mixed'))) {
    est.textContent = '使用 keep_bf16 配方时，请同时勾选「RTN · 混合精度配方」。';
    return;
  }
  est.textContent = '正在估算运行规模…';
  try {
    const plan = await api('preview', body);
    if (seq !== previewSeq) return;
    const mins = plan.estimated_seconds ? Math.max(1, Math.round(plan.estimated_seconds / 60)) : null;
    const eta = !mins ? '—' : mins >= 90 ? `约 ${num(mins / 60, 1)} 小时` : `约 ${mins} 分钟`;
    est.innerHTML = `<dl class="estimate-kv">
      <div><dt>评测局数</dt><dd class="tnum">${num(plan.episodes, 0)} 局</dd></div>
      <div><dt>执行阶段</dt><dd class="tnum">${num(plan.total_stages, 0)} 个</dd></div>
      <div><dt>并行显卡</dt><dd class="tnum">${body.gpus.length} 张</dd></div>
      <div><dt>预计耗时</dt><dd class="tnum">${eta}</dd></div>
    </dl>`;
    if (plan.missing_calibrations?.length) {
      const note = document.createElement('p');
      note.className = 'calibration-note';
      note.textContent = '运行前需准备校准文件 ' + plan.missing_calibrations.join('、') + '。缺少文件时预检会暂停评测。';
      est.append(note);
    }
    createSubmit.disabled = false;
  } catch (err) {
    if (seq === previewSeq) est.textContent = err.message;
  }
}

async function populateCreateDrawer(prefill = null) {
  createSubmit.disabled = true;
  if (gpuPollTimer) { clearInterval(gpuPollTimer); gpuPollTimer = null; }
  const [{recipes}, devices] = await Promise.all([api('recipes'), api('gpus')]);

  const availMethods = unique(['fp16', ...Object.keys(caps.methods || {}), ...(caps.quant_methods || [])])
    .filter(id => id === 'fp16' || !caps.methods?.[id] || caps.methods[id] === 'ready');
  const cfgMap = {models: caps.models || [], methods: availMethods, suites: caps.suites || []};
  const methodInfo = new Map((caps.method_catalog || []).map(m => [m.id,m]));
  const labels = {vla_adapter:'VLA-Adapter',openvla:'OpenVLA-7B',fastwam:'FastWAM',
    libero_10:'LIBERO-Long',libero_spatial:'LIBERO-Spatial',libero_goal:'LIBERO-Goal',
    libero_object:'LIBERO-Object',libero_plus:'LIBERO-Plus'};
  for (const key of CHOICE_GROUPS) {
    const list = cfgMap[key];
    const want = prefill?.[key.slice(0, -1)];
    const choice = (val, idx) => {
      const locked = key === 'methods' && val === 'fp16';
      const checked = locked || (key === 'suites' && want === 'libero_all' ? val.startsWith('libero_') : want && list.includes(want) ? val === want : idx === 0);
      const meta = key === 'methods' && methodInfo.get(val);
      const label = key === 'methods' ? meta?.label || prettyMethod(val) : labels[val] || val;
      return `<label class="choice-pill"${meta ? ` title="${esc(meta.precision)} · ${esc(meta.protocol_note)}"` : ''}>
        <input type="checkbox" name="${key}" value="${esc(val)}" ${checked ? 'checked' : ''} ${locked ? 'disabled' : ''}>
        <span>${esc(label)}</span>
      </label>`;
    };
    if (key === 'methods') {
      $('methods').innerHTML = Object.entries(CATEGORY_LABELS).map(([id,title]) => {
        const ids = list.filter(mid => (methodInfo.get(mid)?.method_category || 'custom') === id);
        if (!ids.length) return '';
        return `<div role="group" aria-label="${title}" data-method-group="${id}">
          <div class="choice-title">${title}</div><div class="choice-pills">${ids.map(mid => choice(mid,list.indexOf(mid))).join('')}</div></div>`;
      }).join('');
    } else byId(key).innerHTML = list.map(choice).join('');
  }

  $('recipe').innerHTML = `<option value="">不指定外部配方</option>` + (recipes || []).map(r =>
    `<option value="${esc(r.path)}">${esc(r.name)} · 保留 ${r.n_layers} 层${r.budget != null ? ` (${pct(r.budget, 0)})` : ''}</option>`
  ).join('');
  const wantRecipe = prefill?.recipe || savedRecipePreselect;
  if (wantRecipe && (recipes || []).some(r => r.path === wantRecipe)) {
    $('recipe').value = wantRecipe;
  }
  savedRecipePreselect = null;
  if (prefill?.record) $('create-record').value = prefill.record;
  ensureMixedCheckedForRecipe();

  const gpuList = devices.gpus || [];
  $('gpus').innerHTML = gpuList.length ? gpuList.map(id => `
    <label class="gpu-card" data-gpu="${id}">
      <div class="gpu-top">
        <span><input type="checkbox" name="gpus" value="${id}"> <strong>GPU ${id}</strong></span>
        <span class="gpu-free">采样中…</span>
      </div>
      <div class="gpu-bar-host">${gpuBarSvg(0, 'ok')}</div>
      <small class="gpu-meta">正在读取实时显存…</small>
    </label>
  `).join('') : empty('未检测到可用 GPU');

  await refreshDrawerGpuCards(gpuList);
  // Auto-select only GPUs with enough measured free memory.
  const reqGib = requiredDrawerGib();
  for (const box of all('#gpus input[name="gpus"]')) {
    const m = latestGpuMems.get(Number(box.value));
    if (m && m.free_gib >= reqGib) {
      box.checked = true;
    }
  }
  if (readOnly) {
    // Let visitors try combinations locally. Submission remains disabled.
    for (const el of all('input[name="gpus"],#select-fit-gpus,#create-submit',createForm)) el.disabled = true;
    $('estimate').textContent = '在服务器上运行 embodiq web 后即可新建评测。';
    return;
  }

  if (gpuList.length) {
    gpuPollTimer = setInterval(() => {
      if ($('create').hidden) { clearInterval(gpuPollTimer); gpuPollTimer = null; return; }
      refreshDrawerGpuCards(gpuList);
    }, 5000);
  }
  await previewDrawerRun();
}

function openCreateDrawer(prefill = null) {
  createPrefill = prefill;
  $('create-backdrop').hidden = false;
  $('create').hidden = false;
  syncHeroPlayback();
  populateCreateDrawer(prefill).catch(err => notice(err.message));
}

function closeCreateDrawer() {
  $('create-backdrop').hidden = true;
  $('create').hidden = true;
  syncHeroPlayback();
  if (gpuPollTimer) { clearInterval(gpuPollTimer); gpuPollTimer = null; }
  if (location.hash.startsWith('#create')) {
    history.replaceState(null, '', '#leaderboard');
    route();
  }
}

$('open-create-btn').onclick = e => {
  e.preventDefault();
  openCreateDrawer();
};
$('close-create').onclick = closeCreateDrawer;
$('create-backdrop').onclick = closeCreateDrawer;
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('create').hidden) closeCreateDrawer();
});

createForm.onchange = e => {
  if (e.target.name === 'name') return;
  if (e.target === $('recipe')) ensureMixedCheckedForRecipe();
  if (e.target.name === 'models') {
    const ids = all('#gpus [data-gpu]').map(el => Number(el.dataset.gpu));
    if (ids.length) refreshDrawerGpuCards(ids);
  }
  previewDrawerRun();
};

createForm.onsubmit = async e => {
  e.preventDefault();
  if (readOnly || createSubmit.disabled) return;
  createSubmit.disabled = true;
  submittingRun = true;
  notice('');
  try {
    const created = await api('runs', collectDrawerSelection());
    closeCreateDrawer();
    location.hash = '#runs?run=' + encodeURIComponent(created.run_id);
  } catch (err) {
    notice(err.message);
    createSubmit.disabled = false;
  } finally {
    submittingRun = false;
  }
};

/* ---------- Router & Backward-Compatible Hash Mapping ---------- */
async function route() {
  clearTimeout(batchTimer);
  clearTimeout(reportTimer);
  const rev = ++routeRevision;
  replayRequest?.abort();
  replayRequest = null;
  notice('');
  toggleFilters(false);
  const rawHash = location.hash.slice(1) || 'leaderboard';
  const [rawKey, rawSearch = ''] = rawHash.split('?');
  const query = new URLSearchParams(rawSearch);
  if ([.02,.05,.10].includes(Number(query.get('tol')))) riskLimit = Number(query.get('tol'));
  heroPlayer?.play(false);
  replayPlayer?.play(false);
  heroPlayer = replayPlayer = null;
  if (rawKey !== 'replay' || $('replay').hidden) {
    releaseReplayVideos();
    viewer?.detach();
    $('replay-root').replaceChildren();
  }
  if (keyNavHandler) window.removeEventListener('keydown',keyNavHandler);
  if (['h2h-section','pareto-section','kernel-section','fragility-section'].includes(rawKey)) query.set('focus',rawKey.slice(0,-8));

  // Backward-compatible legacy links (#runs?report=X&tab=layers -> #method?report=X)
  if (rawKey === 'runs' && query.get('report') && query.get('tab')) {
    const tab = query.get('tab');
    const repId = query.get('report');
    if (tab === 'compare') {
      location.hash = `#leaderboard?report=${encodeURIComponent(repId)}`;
      return;
    }
    location.hash = `#method?report=${encodeURIComponent(repId)}`;
    return;
  }

  if (rawKey === 'create') {
    // Show leaderboard behind the slide-over drawer
    for (const v of all('.view')) v.hidden = v.id !== 'leaderboard';
    await loadLeaderboardView(new URLSearchParams(), rev);
    if (rev === routeRevision) openCreateDrawer(createPrefill);
    return;
  }

  if (!$('create').hidden) {
    $('create').hidden = true;
    $('create-backdrop').hidden = true;
  }

  const validViews = ['leaderboard', 'method', 'replay', 'runs', 'assets'];
  const view = validViews.includes(rawKey) ? rawKey : 'leaderboard';
  for (const v of all('.view')) v.hidden = v.id !== view;

  const navKey = (view === 'method' || view === 'replay') ? 'leaderboard' : view;
  for (const a of all('.topnav a')) {
    if (a.dataset.nav === navKey) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }

  window.scrollTo(0, 0);

  try {
    if (view === 'leaderboard') await loadLeaderboardView(query, rev);
    else if (view === 'method') await loadMethodView(query, rev);
    else if (view === 'replay') await loadReplayView(query, rev);
    else if (view === 'runs') await loadRunsView(query, rev);
    else if (view === 'assets') await loadAssetsView(query, rev);
  } catch (err) {
    if (rev === routeRevision) notice(err.message);
  }
}

async function boot() {
  for (const local of all('.readonly-hide')) local.hidden = readOnly;
  caps = await api('capabilities');
  refreshTopGpuStatus();
  window.addEventListener('hashchange', route);
  await route();
}

boot().catch(err => notice(err.message));
