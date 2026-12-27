'use strict';

const $ = id => document.getElementById(id);
const byId = id => document.getElementById(id);
const all = (sel, root = document) => [...root.querySelectorAll(sel)];
const readOnly = Boolean(window.EMBODIQ_DEMO?.read_only);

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
  smoothquant_fine_5pct:'SmoothQuant · 交互 5%',
  rtn_tinygemm:'RTN · TinyGEMM', rtn_triton:'RTN · Triton',
  smoothquant_int8:'SmoothQuant', fp8_e4m3fn:'FP8'
};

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

function minZeroEpisodes(limit) {
  return Math.ceil(Math.log(0.05) / Math.log(1 - limit));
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
  const key = Number(limit).toFixed(2);
  const pre = p.gates_by_limit?.[key];
  const nFpOk = pre?.n_fp_ok ?? ((p.n11 || 0) + (p.n10 || 0));
  const n10 = p.n10 ?? 0;
  const crr = nFpOk > 0 ? +(n10 / nFpOk).toFixed(4) : null;
  const ucb = pre?.ucb95 ?? (nFpOk > 0 ? clopperPearsonUcb95(n10, nFpOk) : null);
  const status = pre?.status ?? (
    nFpOk <= 0 ? 'insufficient'
      : crr > limit ? 'fail'
      : (ucb != null && ucb <= limit) ? 'pass' : 'insufficient'
  );
  const limPct = Math.round(limit * 100);
  if (status === 'pass') {
    return {
      status, crr, ucb, nFpOk,
      label: '通过', icon: '✓', tone: 'pass',
      tip: `退化 ${n10}/${nFpOk} (${pct(crr, 1)})，95% 单侧上界 ${pct(ucb, 1)} ≤ ${limPct}%`
    };
  }
  if (status === 'fail') {
    return {
      status, crr, ucb, nFpOk,
      label: '退化超限', icon: '✕', tone: 'fail',
      tip: `退化 ${n10}/${nFpOk} (${pct(crr, 1)})，超出 ${limPct}% 的允许值`
    };
  }
  return {
    status: 'insufficient', crr, ucb, nFpOk,
    label: '样本不足', icon: '?', tone: 'warn',
    tip: `退化 ${n10}/${nFpOk} (${pct(crr, 1)})，95% 单侧上界 ${pct(ucb, 1)} > ${limPct}%（零退化需 ≥${minZeroEpisodes(limit)} 个 FP16 成功局）`
  };
}

/* ---------- State & API ---------- */
let caps = null;
let boardData = null;
const reportCache = new Map();
const doctorCache = new Map();
let activeReportId = '';
let riskLimit = 0.05;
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

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Embodiq-Token': caps?.csrf_token || ''},
    body: JSON.stringify(body)
  };
  const res = await fetch('/api/' + path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `请求失败 (${res.status})`);
  return data;
}

function notice(msg = '') {
  const el = $('notice');
  el.textContent = msg;
  el.hidden = !msg;
}

async function getReportDetail(reportId) {
  if (!reportId) return null;
  if (reportCache.has(reportId)) return reportCache.get(reportId);
  const rep = await api('reports/' + encodeURIComponent(reportId));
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

/* MuJoCo pose replay. The two routes share one WebGL context and three cached worlds. */
const FEATURED_REPORT = 'closed_loop_vla_adapter_long_n100_v1';
const FPS = 20;
const sampleTitles = {3:'黑碗入抽屉', 0:'汤罐入篮', 9:'马克杯入微波炉'};
const replayFiles = new Map();
function replayFile(name) {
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
    // Blueprint slate-ice backdrop: dark enough to separate the white Panda links.
    scene.background = new T.Color(0xE2EAF4);
    const floor = new T.GridHelper(2.6, 26, 0xB4C3D8, 0xCBD7E8);
    floor.position.y = 0.002;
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
    scene.add(contact, floor, new T.HemisphereLight(0xf8fafc, 0x64748b, 0.78), key, key.target, rim);
    this.camera = new T.PerspectiveCamera(43, 1, .01, 20);
    this.sphere = new T.Spherical();
    this.point = new T.Vector3();
    this.rotation = new T.Quaternion();
    this.worlds = new Map();
    this.observer = new ResizeObserver(() => this.resize());
    this.orbitControls(renderer.domElement);
  }

  async createWorld(name) {
    const T = window.THREE, data = await replayFile(name);
    const loader = new T.TextureLoader();
    const [buffer, ...textures] = await Promise.all([
      replayFile(data.bin_file), ...data.textures.map(file => loader.loadAsync('./replays3d/' + file))
    ]);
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

  async mount(stage, controls, name) {
    const revision = this.revision = Symbol();
    if (!this.worlds.has(name)) {
      const request = this.createWorld(name);
      this.worlds.set(name, request);
      request.catch(() => this.worlds.delete(name));
    }
    const world = await this.worlds.get(name);
    if (this.revision !== revision || !stage.isConnected) return false;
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
    return true;
  }

  detach() {
    this.revision = null;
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

let viewer;
async function mountViewer(stage, controls, scene) {
  try {
    viewer ??= new MujocoReplayViewer();
    return await viewer.mount(stage, controls, scene);
  } catch (error) {
    stage.innerHTML = empty(window.THREE && error.message.includes('WebGL')
      ? '浏览器未启用 WebGL，可在完整回放中查看双机位视频。' : '三维场景载入失败，请检查本地回放文件。');
    return false;
  }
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
  const play = heroAutoplay && heroVisible && !document.hidden && !$('leaderboard').hidden && $('create').hidden;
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

async function showHero(rev) {
  const available = boardData.reports.some(r => r.report_id === FEATURED_REPORT);
  $('hero-samples').hidden = $('hero-sim').hidden = !available;
  if (!available) return;
  const manifest = await replayFile('manifest.json');
  if (rev !== routeRevision) return;
  const samples = [3,0,9].map(t => manifest.episodes.find(ep => ep.task_id === t));
  heroSample ??= manifest.default_sample;
  const pills = $('hero-sample-pills');
  pills.innerHTML = samples.map(s => `<button data-sample="${s.sample_id}">Task ${s.task_id} · Ep ${s.episode_idx}<span>（${sampleTitles[s.task_id]}）</span></button>`).join('');
  const cards = $('hero-method-cards');
  const stage = $('hero-3d-stage');
  const scrub = $('hero-3d-scrub'), button = $('hero-3d-play'), speed = $('hero-3d-speed');
  let doc, ready = false;
  const render = step => {
    const track = doc.methods[heroMethod], turn = turnAt(track, step);
    if (ready) viewer.pose(track, step);
    $('hero-3d-step-label').textContent = `Step ${step} / ${track.total_steps} · Turn ${turn.turn}/${track.turns.length} · 夹爪 ${turn.gripper_cmd}`;
  };
  function chooseMethod(mid) {
    heroMethod = mid;
    const track = doc.methods[mid], badge = $('hero-sim-status');
    activate('#hero-method-cards button','method',mid);
    badge.hidden = false;
    badge.className = 'gate-badge ' + (track.success ? 'pass' : 'fail');
    badge.textContent = track.success ? 'FP16 · 成功' : 'RTN W4 · 退化';
    scrub.max = track.total_steps;
    heroPlayer.seek(0);
    if (ready) syncHeroPlayback();
  }
  async function select(sample) {
    heroSample = sample.sample_id;
    heroPlayer?.play(false);
    heroPlayer = null;
    ready = false;
    button.disabled = scrub.disabled = true;
    stage.innerHTML = '<span class="stage-note">正在载入仿真轨迹…</span>';
    $('hero-sim-title').textContent = `Task ${sample.task_id} · Ep ${sample.episode_idx}　${sampleTitles[sample.task_id]}`;
    $('hero-open-replay').href = link('replay', {report:FEATURED_REPORT, sample:heroSample, a:'fp16', b:'rtn_uniform'});
    activate('#hero-sample-pills button', 'sample', heroSample);
    const scene = mountViewer(stage, $('hero-cam-pills'), sample.scene);
    const episode = await replayFile(sample.file);
    if (rev !== routeRevision || heroSample !== sample.sample_id) return;
    doc = episode;
    cards.innerHTML = Object.entries(doc.methods).map(([mid, m]) => `
      <button data-method="${mid}" class="method-card ${m.success ? 'success' : 'loss'}">
        <strong>${m.success ? 'FP16（全精度基线）' : 'RTN (W4G128)'}</strong>
        <span><i>${m.success ? '✓ 成功完成' : '✕ 超时退化'}</i> · <i>${m.total_steps} 步${m.success ? '' : '卡死'}</i> · <i>${m.turns.length} 个动作块</i></span>
      </button>`).join('');
    heroPlayer = new StepPlayer(button, scrub, render);
    heroPlayer.loop = true;
    button.onclick = () => { heroAutoplay = !heroPlayer.playing; syncHeroPlayback(); };
    scrub.oninput = () => { heroAutoplay = false; heroPlayer.seek(+scrub.value); };
    speed.textContent = '1×';
    chooseMethod(heroMethod);
    const mounted = await scene;
    if (rev !== routeRevision || heroSample !== sample.sample_id || !mounted) return;
    ready = true;
    render(heroPlayer.step);
    syncHeroPlayback();
  }
  speed.onclick = () => {
    if (!heroPlayer) return;
    heroPlayer.speed = heroPlayer.speed === 1 ? 2 : 1;
    speed.textContent = heroPlayer.speed + '×';
  };
  cards.onclick = e => {
    const card = e.target.closest('[data-method]');
    if (card && heroPlayer) chooseMethod(card.dataset.method);
  };
  pills.onclick = e => {
    const id = e.target.closest('[data-sample]')?.dataset.sample;
    if (id && id !== heroSample) select(samples.find(s => s.sample_id === id)).catch(e => notice(e.message));
  };
  await select(samples.find(s => s.sample_id === heroSample));
}


/* ---------- Topbar GPU Status Pill ---------- */
function gpuBarSvg(usedPct, level = 'ok') {
  const fill = level === 'high' ? '#c93838' : level === 'mid' ? '#B45309' : '#0F766E';
  const w = Math.max(0, Math.min(200, (usedPct / 100) * 200));
  return `<svg class="gpu-svg" viewBox="0 0 200 6" aria-hidden="true">
    <rect x="0" y="0" width="200" height="6" rx="3" fill="#E2E8F0"/>
    ${w > 0.5 ? `<rect x="0" y="0" width="${w.toFixed(1)}" height="6" rx="3" fill="${fill}"/>` : ''}
  </svg>`;
}

async function refreshTopGpuStatus() {
  const pill = $('gpu-pill');
  const pop = $('gpu-popover');
  if (readOnly) return;
  try {
    const dev = await api('gpus');
    const list = dev.gpus || [];
    if (!list.length) {
      pill.innerHTML = '<span class="status-dot readonly-dot"></span>无可用 GPU';
      pop.innerHTML = '<p class="pop-note">未检测到 NVIDIA GPU</p>';
      return;
    }
    const mems = await Promise.all(list.map(id => api(`gpu-memory?gpu=${id}`).catch(() => null)));
    let freeCount = 0;
    const rowsHtml = list.map((id, idx) => {
      const m = mems[idx]?.memory;
      if (m) latestGpuMems.set(id, m);
      const free = m?.free_gib ?? 0;
      const total = m?.total_gib ?? 0;
      const used = m?.used_gib ?? 0;
      if (free >= 12) freeCount++;
      const pctUsed = total > 0 ? Math.min(100, (used / total) * 100) : 0;
      const lvl = pctUsed > 88 ? 'high' : pctUsed > 65 ? 'mid' : 'ok';
      return `<div class="gpu-pop-row">
        <div class="gpu-pop-top">
          <strong>GPU ${id}</strong>
          <span class="tnum">${m ? `空闲 ${num(free, 1)} / ${num(total, 0)} GiB` : '未读取'}</span>
        </div>
        ${gpuBarSvg(pctUsed, lvl)}
      </div>`;
    }).join('');
    pill.innerHTML = `<span class="status-dot"></span>${freeCount}/${list.length} 卡空闲`;
    pop.innerHTML = `<div class="pop-head">服务器实时显存状态</div>${rowsHtml}`;
  } catch {
    pill.innerHTML = '<span class="status-dot readonly-dot"></span>算力未知';
  }
}

$('gpu-pill').onclick = e => {
  e.stopPropagation();
  const pop = $('gpu-popover');
  pop.hidden = !pop.hidden;
  $('gpu-pill').setAttribute('aria-expanded', String(!pop.hidden));
  if (!pop.hidden) refreshTopGpuStatus();
};

$('budget-pop-btn').onclick = e => {
  e.stopPropagation();
  const pop = $('budget-popover');
  pop.hidden = !pop.hidden;
  $('budget-pop-btn').setAttribute('aria-expanded', String(!pop.hidden));
};

document.addEventListener('click', e => {
  if (!e.target.closest('.gpu-pill-wrap')) {
    $('gpu-popover').hidden = true;
    $('gpu-pill').setAttribute('aria-expanded', 'false');
  }
  if (!e.target.closest('.pop-wrap')) {
    $('budget-popover').hidden = true;
    $('budget-pop-btn').setAttribute('aria-expanded', 'false');
  }
});

function rowMatchesFilters(r) {
  const mixed = r.budget_bf16 > 0 || r.precision.includes('+');
  if (filterBits === 'mixed' ? !mixed : filterBits && (mixed || r.weight_bits !== +filterBits)) return false;
  if (filterCalib && r.calibration_kind !== filterCalib) return false;
  if (filterMaxVramGib != null && !(r.peak_vram_mib != null && r.peak_vram_mib <= filterMaxVramGib * 1024)) return false;
  if (filterMaxLatMs != null && !(r.latency_p95_ms != null && r.latency_p95_ms <= filterMaxLatMs)) return false;
  return true;
}

let bench, view, model, matrixSuite, analysisReport;
const groups = {
  n11: ['都成功', '#99F6E4'], n10: ['退化', '#EA580C'],
  n01: ['新增成功', '#2563EB'], n00: ['都失败', '#CBD5E1']
};
const tones = {baseline:'#0F172A', pass:'#0F766E', insufficient:'#B45309', fail:'#EA580C', invalid:'#64748B'};
const link = (page, params) => `#${page}?${new URLSearchParams(params)}`;
const methodUrl = (e, extra = {}) => link('method', {report:e.detail_report_id || e.report_id, method:e.detail_method_id || e.method_id, tol:riskLimit, ...extra});
const replayUrl = (r, sample, a, b, bucket) => link('replay', {report:r.report_id, sample, a, b, bucket, tol:riskLimit});
const methodName = shortMethod;
const shared = r => r.kernel_match === 'reference' ? '†' : '';
const costs = {
  peak_vram: r => (r.kernel?.peak_vram_mib ?? r.peak_vram_mib) / 1024 || null,
  kernel_p95: r => r.kernel?.p95_ms ?? r.latency_p95_ms ?? r.query_p95_ms,
  weights: r => r.weights_mib == null ? null : r.weights_mib / 1024,
  query_p50: r => r.query_p50_ms
};
const sortValues = {...costs, kernel_p95:r => r.efficiency?.per_action_ms ?? costs.kernel_p95(r),
  sr:r => r.primary_sr ?? r.sr, delta:r => r.paired?.delta_sr, lost:r => r.paired?.n10};
const gateFor = r => evaluateGate(r, riskLimit);
function conclusion(r) {
  const g = gateFor(r);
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
    ${full ? `<line x1="${tick}%" x2="${tick}%" y1="0" y2="17" stroke="#0F172A"/>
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
  if (location.hash.startsWith('#create') || $('leaderboard').hidden) return;
  const params = {bench:bench.id, view, tol:riskLimit};
  for (const [key,val] of Object.entries({report:activeReportId, models:model, suite:matrixSuite, bits:filterBits,
    calib:filterCalib, vram:filterMaxVramGib, lat:filterMaxLatMs, a:h2hA, b:h2hB, bucket:h2hBucket,
    sort:sortField, dir:sortDir, axis:paretoAxis})) {
    if (val !== '' && val != null) params[key] = val;
  }
  history.replaceState(null, '', link('leaderboard', params));
}

function renderIntro() {
  const s = boardData.suite_catalog.summary;
  $('scale').innerHTML = [[s.n_models,'个具身模型'],[s.n_benchmarks,'个评测基准'],[s.n_methods,'种量化方案'],[s.total_paired_episodes,'局同初态配对']]
    .map(([n,label]) => `<div class="stat kpi-card"><b>${num(n,0)}</b>${label}</div>`).join('');
  $('scale').title = '包含全精度基线、独立子集和选层消融的实测记录。每个方案的一局计一条。';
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
  $('scores').tBodies[0].innerHTML = rows || `<tr><td colspan="${headers.length}">没有匹配的评测记录。<button class="link-btn" data-clear>清空筛选</button> <a href="#assets">提交结果 →</a></td></tr>`;
}

function renderOverview(rows) {
  const host = $('board-overview-chart');
  host.hidden = !rows.length;
  if (!rows.length) return;
  const charts = unique(rows.map(r => r.model)).map(name => {
    const items = rows.filter(r => r.model === name);
    const w = Math.max(220,items.length * 74);
    const bar = Math.min(36, 50/items.length);
    const fp = items.find(r => r.is_baseline), fpY = fp && 112-76*fp.primary_sr;
    return `<svg width="${w}" height="140" class="overview-plot" role="img" aria-label="${esc(name)} 成功率与退化率">
      <text x="0" y="13" class="plot-name">${esc(name)}<tspan class="plot-meta" dx="8">${items.length} 方案</tspan></text>
      <line x1="0" x2="100%" y1="21" y2="21" class="plot-rule"/>
      ${[74,36].map(y => `<line x1="0" x2="100%" y1="${y}" y2="${y}" stroke="#E2E8F0"/>`).join('')}
      ${fp ? `<line x1="0" x2="100%" y1="${fpY}" y2="${fpY}" class="plot-ref"/>` : ''}
      ${items.map((r,i) => {
        const x = (i+.5)*100/items.length, y = 112-76*r.primary_sr;
        const loss = gateFor(r).crr, color = r.is_baseline ? '#0F172A' : '#1D4ED8';
        const subset = bench.id === 'libero' && r.avg_sr == null;
        return `<a href="${methodUrl(r)}"><title>${esc(name)} · ${esc(r.method_label)} · ${esc(r.primary_label)} ${pct(r.primary_sr,2)} · n=${r.primary_n}${loss == null ? '' : ' · 退化率 '+pct(loss,2)}</title>
          <rect x="${x-bar/2}%" width="${bar}%" y="${y}" height="${112-y}" fill="${color}" fill-opacity="${subset ? .45 : 1}" stroke="#0F172A" stroke-width="1"/>
          <text x="${x}%" y="${y-5}" text-anchor="middle" class="plot-val">${num(100*r.primary_sr,1)}</text>
          ${loss == null ? '' : `<line x1="${x-bar/2}%" x2="${x+bar/2}%" y1="${112-loss*76}" y2="${112-loss*76}" stroke="#C2410C" stroke-width="3"/>`}
          <text x="${x}%" y="131" text-anchor="middle" class="plot-lab${r.is_baseline ? ' base' : ''}">${esc(r.method_label)}</text></a>`;
      }).join('')}
      <line x1="0" x2="100%" y1="112.5" y2="112.5" stroke="#0F172A"/></svg>`;
  });
  host.innerHTML = `<div class="legend-inline"><span><i class="sq sq-base"></i>FP16 基线</span><span><i class="sq sq-gain"></i>量化方案成功率 (%)</span>
    ${bench.id === 'libero' ? '<span><i class="sq subset"></i>仅测子集</span>' : ''}
    <span><i class="loss-line"></i>退化率 (n10 / FP16 成功)</span><span><i class="ref-line"></i>FP16 参考线</span></div><div class="overview-plots">${charts.join('')}</div>`;
}

function scoreCell(r, key) {
  const s = r.suite_scores[key];
  if (s?.sr == null) return '<td class="unmeasured">—</td>';
  const note = s.source ? `${s.source} · ${s.n_tasks} 任务参考值，不参与配对判定` :
    `成功 ${s.success}/${s.n}${s.n10 == null ? '' : ' · 退化 '+s.n10+'/'+s.fp_ok}`;
  return `<td title="${esc(note)}">${pct(s.sr)}${s.source ? '<sup>*</sup>' : ''}</td>`;
}

function renderRanking(rows) {
  const plus = bench.id === 'libero_plus', clean = bench.id === 'libero';
  const sort = (k,label) => `<button data-field="${k}">${label} ${(sortField || 'sr') === k ? (sortDir > 0 ? '↑' : '↓') : '↕'}</button>`;
  const headers = ['排名','基座模型','量化方案','位宽 / 校准',sort('sr',clean?'主成功率 (均值 / Long)':'总体成功率'),
    ...bench.columns.map(c => esc(c.label)),sort('lost',plus?'配对退化 (n10)':'配对四象限 & 退化 (n10)'),'退化判定'];
  if (!plus) headers.push(sort('peak_vram','峰值显存'),sort('kernel_p95','单步延迟'));
  const html = unique(rows.map(r => r.model)).map(name => {
    let rank = 0;
    return rows.filter(r => r.model === name).sort(compareRows).map(r => {
      const g = gateFor(r), p = r.paired, mem = costs.peak_vram(r), latency = r.latency_p95_ms;
      const calibration = {none:'无需校准', calibrated:'需校准数据'}[r.calibration_kind] || '未注明';
      const detail = r.primary_label.replace(' 子集','');
      const hint = r.is_baseline ? '16-bit 全精度' : r.budget_bf16 ? 'W4 + '+pct(r.budget_bf16,0)+' BF16' : r.precision;
      const isValid = p && g.status !== 'invalid';
      return `<tr class="clickable-row ${r.is_baseline ? 'baseline-row' : ''}" data-row="${esc(r.row_id)}">
        <td>${r.is_baseline ? '—' : ++rank}</td>
        <td>${esc(name)}<small>${esc(r.hardware.replace(/^NVIDIA /,'').split(/[- ]/)[0])}</small></td>
        <td><a href="${methodUrl(r)}" title="${esc(r.protocol_note)}">${esc(r.method_label)}</a><small class="mobile-model">${esc(name)}</small>${r.provenance.source === 'local' ? '<small>本地导入</small>' : ''}</td>
        <td>${esc(hint)}<small>${calibration}</small></td>
        <td title="成功 ${r.success} / ${r.primary_n} 局"><strong>${pct(r.primary_sr,clean && r.avg_sr != null ? 2 : 1)}</strong>
          <small>${clean ? esc(detail)+' ' : ''}(n=${r.primary_n})</small>${showCi && r.ci95 ? `<small>${r.ci95.map(v => pct(v)).join(' – ')}</small>` : ''}
          ${r.robustness_reference ? `<small>${r.robustness_reference.n_tasks} 任务参考 ${pct(r.robustness_reference.sr)}*</small>` : ''}</td>
        ${bench.columns.map(c => scoreCell(r,c.key)).join('')}
        <td title="${esc(g.tip)}">${isValid ? `${pairedBar(p)}<small>${r.is_baseline ? 'FP16 成功 '+p.n11 : '退化 '+p.n10+' / '+g.nFpOk+' · '+pct(g.crr)}</small>` : '—'}</td>
        <td>${conclusion(r)}</td>
        ${plus ? '' : `<td>${mem == null ? '—' : num(mem,2)+' GiB'+shared(r)}${r.efficiency ? '<small>NVML 稳态</small>' : ''}</td>
          <td>${r.efficiency ? num(r.efficiency.per_action_ms,2)+' ms' : latency == null ? '—' : num(latency,1)+' ms'+shared(r)}
          ${latency == null ? '' : `<small>${r.efficiency ? '查询 P95 '+num(latency,1) : '算子 P95'}</small>`}</td>`}
      </tr>`;
    }).join('');
  }).join('');
  boardTable(headers,html);
  $('count').textContent = `共 ${rows.length} 条记录 · 按基座模型分别排名`;
}

function renderMatrix(rows, names) {
  const clean = bench.id === 'libero';
  const cols = clean ? [{key:'',label:'均值'},...bench.columns] : [];
  $('matrix-suites').hidden = !clean;
  $('matrix-suites').innerHTML = cols.map(c => `<button data-suite="${esc(c.key)}">${esc(c.label)}</button>`).join('');
  activate('#matrix-suites button','suite',matrixSuite);
  const html = boardData.suite_catalog.methods.map(method => {
    const measured = rows.filter(r => r.canonical_id === method.id);
    if (!measured.length && (filterBits || filterCalib || filterMaxLatMs != null || filterMaxVramGib != null)) return '';
    const cells = names.map(name => {
      const r = measured.find(e => e.model === name);
      const s = matrixSuite ? r?.suite_scores[matrixSuite] : r;
      if (!s || (clean && !matrixSuite && r.avg_sr == null)) return '<td class="unmeasured">—</td>';
      const p = matrixSuite ? s : r.paired;
      const sr = matrixSuite ? s.sr : r.primary_sr;
      const paired = p?.n10 != null && p?.gate?.status !== 'invalid';
      const info = r.is_baseline ? '全精度基线' : paired ? `Δ ${signedPp(p.delta_sr)} pp · 退化 ${p.n10}/${p.n11+p.n10}` : '未配对';
      return `<td><a class="matrix-link" href="${methodUrl(s.detail_report_id ? s : r)}"><strong>${pct(sr,2)}</strong>
        <small>${info} · n=${s.n ?? r.primary_n}</small></a></td>`;
    });
    return `<tr><td>${esc(method.label)}</td>${cells.join('')}</tr>`;
  }).join('');
  boardTable(['量化方案',...names.map(esc)],html);
  $('count').textContent = clean ? '均值只列完整四套件。Δ 和退化局数均以同批次 FP16 为准，Long 子集与 500 局的基线不同。' : '每个方案和同一份报告中的 FP16 配对。';
}

function onboarding() {
  const template = bench.template_hint || (bench.id === 'libero' ? bench.columns.map(c => c.key).join(' / ') : 'libero_plus');
  return `<div class="open-panel">
    <div class="open-copy">
      <div class="eyebrow">OPEN SUBMISSION</div>
      <h2>${esc(bench.label)} · 开放提交</h2><p>${esc(bench.subtitle)}</p>
      <p class="open-suites">可用任务集 <code>${esc(template)}</code></p>
      <div class="detail-actions"><a class="primary-btn" href="#assets">前往「提交结果」导入并预览 →</a>
      <button class="ghost-btn" data-template>下载该基准 JSON 模板</button></div>
    </div>
    <ol class="open-steps" aria-label="提交步骤">
      <li><b>01</b><div><strong>按 <code>closed_loop_v1</code> 填写元数据</strong><span>model、benchmark、task_suite、device、seed</span></div></li>
      <li><b>02</b><div><strong>在 <code>groups</code> 记录各方案统计</strong><span>FP16 与每个量化方案的 n、success、sr</span></div></li>
      <li><b>03</b><div><strong>在 <code>paired_comparisons</code> 填写逐局配对</strong><span>n11、n10、n01、n00，以同批 FP16 为基准</span></div></li>
    </ol>
  </div>`;
}

function analysisOptions() {
  const list = [], catalog = boardData.suite_catalog;
  for (const tab of catalog.tabs) {
    for (const name of catalog.models) {
      const rows = tab.rows.filter(r => r.model === name);
      if (!rows.length) continue;
      for (const id of unique(rows.map(r => r.detail_report_id).concat(rows.map(r => r.baseline_report_id)).filter(Boolean))) {
        const ctx = boardData.contexts.find(c => c.report_id === id);
        const title = ctx ? `${ctx.benchmark} · ${ctx.n_methods} 方案` : '四套件 · '+rows.find(r => r.baseline_report_id === id)?.primary_n+' 局';
        list.push({id, label: name + ' (' + title + ')', bench:tab.id, model:name});
      }
    }
  }
  return list;
}

function renderBoard() {
  const {tabs,models} = boardData.suite_catalog;
  const subtitles = {
    libero:`Spatial · Object · Goal · Long · ${unique(tabs[0].rows.map(r => r.model)).length} 模型`,
    libero_plus:'7 类环境扰动鲁棒性', simpler:'Real-to-Sim 评测接入', calvin:'长程语言指令接入'
  };
  $('context-tabs').innerHTML = tabs.map(t =>
    `<button class="ctx-tab" data-bench="${t.id}" title="${esc(t.subtitle)}">${esc(t.label)}<small>${subtitles[t.id]}</small></button>`).join('');
  $('model-pills').innerHTML = ['',...models].map(m => `<button data-model="${esc(m)}">${esc(m || '全部')}</button>`).join('');
  const options = analysisOptions();
  $('analysis-pills').innerHTML = options.map(o => `<button data-report="${esc(o.id)}">${esc(o.label)}</button>`).join('');
  for (const [id,key,value] of [['context-tabs','bench',bench.id],['view-pills','view',view],
    ['model-pills','model',model],['analysis-pills','report',activeReportId],['bit-pills','bits',filterBits],
    ['calib-pills','calib',filterCalib],['gate-pills','limit',riskLimit]]) activate('#'+id+' button',key,value);
  const names = model ? [model] : models;
  const rows = bench.rows.filter(r => names.includes(r.model) && rowMatchesFilters(r));
  const open = !bench.rows.length;
  for (const el of all('#analysis-model,#h2h-section,#pareto-section,#fragility-section,#kernel-section')) el.hidden = !options.length;
  // Open-submission tabs have nothing to filter: show only the onboarding panel.
  for (const el of all('.board-card > .toolbar, #board-overview-chart')) el.hidden = open;
  $('board-card-root').classList.toggle('open-mode',open);
  $('board-onboarding').hidden = !open;
  $('board-onboarding').innerHTML = open ? onboarding() : '';
  $('scores').hidden = document.querySelector('.board-foot').hidden = open;
  $('scores').classList.toggle('matrix-mode',view === 'matrix');
  $('matrix-suites').hidden = true;
  $('toggle-ci').parentElement.hidden = document.querySelector('.board-foot .legend-inline').hidden = view !== 'table';
  $('budget-pop-btn').classList.toggle('active-budget',filterMaxVramGib != null || filterMaxLatMs != null);
  $('shared-note').textContent = bench.id === 'libero_plus' && rows.some(r => r.robustness_reference)
    ? '* 传感器噪声来自 833 任务参考集（混合精度为 2% BF16）。总体与判定只使用 6 类扰动的 72 局配对。'
    : [rows.some(r => r.efficiency) && '四套件为 L40 稳态显存与每个动作的平均延迟，子集为单帧算子实测。',
      rows.some(shared) && '† 与 RTN 共用 TinyGEMM 算子参考值。'].filter(Boolean).join(' ');
  const matrix = view === 'matrix' && bench.id === 'libero';
  const overview = !matrix ? rows : !matrixSuite ? rows.filter(r => r.avg_sr != null) :
    rows.filter(r => r.suite_scores[matrixSuite]).map(r => {
      const score = r.suite_scores[matrixSuite];
      return {...r, primary_sr:score.sr, primary_n:score.n, primary_label:matrixSuite, paired:score.gate ? score : null};
    });
  if (!open) renderOverview(overview);
  if (open) boardTable([], '');
  else if (view === 'matrix') renderMatrix(rows,names);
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
    `<button class="quick-chip ${h2hA === fp.method_id && h2hB === e.method_id ? 'active' : ''}" data-pair="${esc(e.method_id)}">FP16 / ${esc(methodName(e))}</button>`).join('');
  const c = compareMethodsLocal(rep,h2hA,h2hB);
  const host = $('h2h-card');
  if (!c?.n) {
    $('comparison-title').textContent = '这两种方案缺少逐局配对记录。';
    host.innerHTML = empty('请选择有配对数据的方案。仅有汇总时可与 FP16 对比。');
    return;
  }
  const delta = (c.bOk-c.aOk)/c.n;
  $('comparison-title').textContent = delta > 0 && c.n10
    ? `总成功率高 ${num(delta*100)} 个百分点，但仍退化了 ${c.n10} 局。`
    : `成功率${delta ? '差 '+num(Math.abs(delta)*100)+' 个百分点' : '相同'}，背后是 ${c.n10} 局退化与 ${c.n01} 局新增成功。`;
  const p = c.pValue ?? exactMcnemarP(c.n10,c.n01);
  const status = rep.episodes_suite ? '逐局对照范围为 LIBERO-Long · '+c.n+' 局，成本图与分套件图涵盖四套件' : !c.exact ? '仅有汇总数据' : c.n === rep.episodes_manifest.length
    ? `${c.n} 局初始状态一致` : `仅 ${c.n}/${rep.episodes_manifest.length} 局能配对`;
  const list = c.buckets[h2hBucket];
  host.innerHTML = `<div class="h2h-bar-wrap">
    <div class="pair-rates"><span><b>A</b>${esc(shortMethod(c.ea))}<strong>${pct(c.aOk/c.n)}</strong>${c.aOk}/${c.n}</span>
    <span><b>B</b>${esc(shortMethod(c.eb))}<strong>${pct(c.bOk/c.n)}</strong>${c.bOk}/${c.n}</span></div>
    ${pairedBar(c,true)}
    <div class="buckets">${['n10','n01','n00','n11'].map(k =>
      `<button data-bucket="${k}" aria-pressed="${k===h2hBucket}"><i class="sq sq-${({n10:'lost',n01:'gain',n00:'none',n11:'both'})[k]}"></i>
       ${groups[k][0]} <strong>${c[k]} 局</strong></button>`).join('')}</div>
    <p>McNemar 检验 p ${p < 0.001 ? '< 0.001' : '= '+num(p,3)}，差异${p < .05 ? '显著' : '不显著'} · ${status} · 退化指 A 成功而 B 失败</p>
    </div><div class="pair-episodes">${list.map(ep => {
      const recorded = [h2hA,h2hB].every(id => rep.method_outcomes[id][ep.sample_id].video);
      const square = method => `<i class="sq ${rep.method_outcomes[method][ep.sample_id].ok ? 'sq-both' : 'sq-none'}"></i>`;
      return `<a href="${replayUrl(rep,ep.sample_id,h2hA,h2hB,h2hBucket)}"><strong>任务 ${ep.task_id} · 第 ${ep.episode_idx} 局</strong>
        <span>${esc(ep.task_description)}</span><span>A ${square(h2hA)} <span class="nowrap">B ${square(h2hB)}</span></span>
        <span>${recorded ? '▶ 3D 与录像' : '查看详情 →'}</span></a>`;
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
  const cost = costs[paretoAxis], rows = rep.entries.filter(e => Number.isFinite(cost(e)));
  const host = $('pareto-svg-host'), note = $('pareto-unmeasured');
  note.hidden = true;
  if (!rows.length) {
    host.innerHTML = empty('这个模型还没有该项实测数据。');
    return;
  }
  const ticks = niceTicks(0,Math.max(...rows.map(cost)) || 1);
  const yTicks = niceTicks(Math.max(0,Math.min(...rows.map(e => e.sr*100))-4),100);
  // Plot spans 55…R; the label lane sits just right of it so the chart has no dead right margin.
  const R = 800, PW = R - 55;
  const X = e => 55 + cost(e)/ticks.at(-1)*PW;
  const Y = v => 30+(100-v)/(100-yTicks[0])*275;
  const fp = rows.find(e => e.is_baseline);
  // Frontier over deployable points: the FP16 baseline plus methods that pass the current tolerance.
  const frontier = [];
  for (const r of [...rows].sort((a,b) => cost(a)-cost(b) || b.sr-a.sr)) {
    if (['pass','baseline'].includes(gateFor(r).status) && r.sr > (frontier.at(-1)?.sr ?? -1)) frontier.push(r);
  }
  const onFrontier = new Set(frontier);
  const stairs = frontier.length ? `M${X(frontier[0])} ${Y(frontier[0].sr*100)}${frontier.slice(1).map(e => ` H${X(e)} V${Y(e.sr*100)}`).join('')} H${R}` : '';
  // Equal costs often share a single kernel. Reserve a separate label lane for each cost.
  const sets = unique(rows.map(cost)).map(x => rows.filter(e => cost(e) === x))
    .sort((a,b) => Y(a[0].sr*100)-Y(b[0].sr*100));
  const height = Math.max(372,sets.length*44+80);
  const unit = ['weights','peak_vram'].includes(paretoAxis) ? 'GiB' : 'ms';
  const axisTitle = titles[paretoAxis];
  const missing = rep.entries.filter(e => !rows.includes(e)).map(methodName);
  const references = rows.filter(r => shared(r) && ['peak_vram','kernel_p95'].includes(paretoAxis));
  note.hidden = !missing.length && !references.length;
  note.textContent = [missing.length ? '未实测：'+missing.join('、') : '', references.length ? '† 与同模型 RTN W4 共用 TinyGEMM 算子实测：'+references.map(methodName).join('、') : ''].filter(Boolean).join('　');
  host.innerHTML = `<svg class="story-svg" viewBox="0 0 ${R+250} ${height}" role="img" aria-label="成本与成功率">
    ${yTicks.filter(t => t<=100).map(t => `<path d="M55 ${Y(t)}h${PW}" stroke="#E2E8F0"/><text class="ax" x="45" y="${Y(t)+4}" text-anchor="end">${t}%</text>`).join('')}
    <path d="M55 305.5h${PW}" stroke="#0F172A"/>
    ${ticks.map(t => `<path d="M${55+PW*t/ticks.at(-1)} 305v5" stroke="#0F172A"/><text class="ax" x="${55+PW*t/ticks.at(-1)}" y="326" text-anchor="middle">${t}</text>`).join('')}
    <text class="ax" x="${R}" y="350" text-anchor="end">${axisTitle} →</text>
    <text class="ax" x="55" y="16">成功率 ↑</text>
    ${fp ? `<path d="M55 ${Y(fp.sr*100)}h${PW}" stroke="#64748B" stroke-dasharray="5 4"/>
      <text x="${R-6}" y="${Y(fp.sr*100)-9}" text-anchor="end" class="baseline-label">FP16 ${pct(fp.sr)}</text>` : ''}
    ${sets.map((set,i) => {
      const e = set[0], rowY = 55+i*Math.max(44,235/sets.length);
      const name = set.length === 1 ? methodName(e) : `${set.length} 个${set.every(r => r.weight_bits===4) ? ' W4 ' : ''}方案${set.some(shared) ? ' †' : ''}`;
      const rates = set.map(r => r.sr);
      const range = Math.min(...rates) === Math.max(...rates) ? pct(e.sr) : `${pct(Math.min(...rates))} – ${pct(Math.max(...rates))}`;
      return `<path d="M${X(e)} ${Y(e.sr*100)} H${R+9} L${R+52} ${rowY-4}" fill="none" stroke="#CBD5E1"/>
        <text class="lab" x="${R+59}" y="${rowY}">${esc(name)}</text><text class="sub" x="${R+59}" y="${rowY+16}">${num(cost(e),2)} ${unit} · ${range}</text>`;
    }).join('')}
    ${stairs ? `<path d="${stairs} V305 H${X(frontier[0])} Z" fill="#0F766E" fill-opacity=".06"/>
      <path d="${stairs}" stroke="#0F766E" fill="none" stroke-width="2.25" stroke-linejoin="round"/>
      <text x="${R-6}" y="${Y(frontier.at(-1).sr*100)+(frontier.at(-1) === fp ? 18 : -8)}" text-anchor="end" class="frontier-label">Pareto 前沿</text>` : ''}
    ${rows.map(e => `<a href="${methodUrl(e)}"><circle cx="${X(e)}" cy="${Y(e.sr*100)}" r="${onFrontier.has(e) ? 6.5 : 5.5}" fill="${tones[gateFor(e).status]}" stroke="#0F172A" stroke-width="1.75"><title>${esc(shortMethod(e))} · ${pct(e.sr)} · ${gateFor(e).label}</title></circle></a>`).join('')}
    </svg><div class="legend-inline">${[['baseline','FP16'],['pass','通过'],['insufficient','样本不足'],['fail','退化超限']].map(([k,v]) =>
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
  $('fragility-title').textContent = group === 'suite' ? '哪个套件的退化最多？' : group === 'perturbation' ? '哪类环境扰动影响最大？' : '哪些任务最先退化？';
  $('fragility-sub').innerHTML = `<span class="chart-legend"><span class="lg"><i class="lg-ring"></i>FP16</span>
    <span class="lg"><i class="lg-dot"></i>${esc(shortMethod(rep.entries.find(e => e.method_id === variant)))}</span>
    <span class="lg"><i class="lg-tick"></i>其他方案</span><span>点 ▶ 查看退化的局</span></span>`;
  activate('#fragility-sort button','sort',fragilitySort);
  if (!rows.length || !base) {
    host.innerHTML = empty('暂无逐局配对记录。');
    return;
  }
  const ticks = [0,25,50,75,100];
  host.innerHTML = `<div class="frag-row"><strong>${group === 'suite' ? '套件' : group === 'perturbation' ? '环境扰动' : '任务'}</strong>
    <div class="axis-labels">${ticks.map(x => `<span>${x}%</span>`).join('')}</div><span>FP16 · 退化</span></div>`+
    rows.map(t => {
      const r = t.methods[variant], x = 100*t.fp_sr+'%', y = 100*r.sr+'%';
      const same = Math.abs(r.sr - t.fp_sr) < 1e-9;
      const color = same ? '#334155' : r.sr < t.fp_sr ? groups.n10[1] : groups.n01[1];
      const sid = r.n10_sample_ids?.[0];
      return `<div class="frag-row"><div>${esc(t.label)} <small>${esc(t.subtitle || '')}</small></div>
        <svg width="100%" height="44" overflow="visible">
        ${ticks.map(tick => `<line x1="${tick}%" x2="${tick}%" y1="2" y2="42" stroke="${tick === 0 ? '#CBD5E1' : '#E2E8F0'}"/>`).join('')}
        ${Object.entries(t.methods).filter(([id]) => id!==variant && id!==base.method_id).map(([id,m]) =>
          `<rect x="${100*m.sr}%" y="17" width="1.5" height="10" fill="#94A3B8"><title>${esc(prettyMethod(id))} ${pct(m.sr)}</title></rect>`).join('')}
        <line x1="${x}" x2="${y}" y1="22" y2="22" stroke-width="2.5" stroke="${color}" stroke-opacity=".55"/>
        <circle cx="${y}" cy="22" r="5" fill="${color}" stroke="#fff" stroke-width="1.25"><title>${pct(r.sr)}</title></circle>
        <circle cx="${x}" cy="22" r="5" stroke="#0F172A" stroke-width="1.75" fill="${same ? 'none' : '#fff'}"><title>FP16 ${pct(t.fp_sr)}${same ? ' · 与量化方案相同' : ''}</title></circle>
        ${same ? `<circle cx="${x}" cy="22" r="2.25" fill="${color}"/>` : ''}</svg>
        <span title="FP16 成功 ${t.fp_ok} 局，量化后其中 ${r.n10} 局失败">FP16 ${pct(t.fp_sr,0)} · 退化 ${r.n10}/${t.fp_ok}</span>
        <span>${sid ? `<a title="查看退化" href="${replayUrl(rep,sid,base.method_id,variant,'n10')}">▶</a>` : ''}</span></div>`;
    }).join('');
}

function renderKernelBreakdown() {
  const kernels = boardData.kernels.filter(k => k.batch_size === 1);
  const baseline = boardData.suite_catalog.tabs[0].rows.filter(r => r.efficiency);
  const options = new Map(kernels.map(k => [k.model_family,k.model+' · 单帧']));
  for (const r of baseline) options.set(r.baseline_report_id,r.model+' · 四套件');
  $('kernel-model-tabs').innerHTML = [...options].map(([k,name]) =>
    `<button data-kernel="${esc(k)}">${esc(name)}</button>`).join('');
  activate('#kernel-model-tabs button','kernel',kernelModelFamily);
  const full = baseline.filter(r => r.baseline_report_id === kernelModelFamily);
  const rows = full.length ? full : kernels.filter(k => k.model_family === kernelModelFamily);
  const base = rows.find(k => k.is_baseline || k.kernel_id === 'fp16');
  const host = $('kernel-host');
  const title = $('kernel-section').querySelector('h2');
  const latency = r => r.efficiency?.query_ms ?? r.p50_ms;
  const p95 = r => r.efficiency?.query_p95_ms ?? r.p95_ms;
  const memory = r => r.peak_vram_mib / 1024;
  title.previousElementSibling.textContent = full.length ? '四套件推理实测' : '单帧延迟实测';
  title.textContent = full.length ? '一次查询花多长时间，稳态显存占多少？' : '单帧推理（batch = 1）下，4-bit 不一定更快。';
  if (!base) {
    $('kernel-sub').textContent = '';
    host.innerHTML = empty('当前模型没有可比较的推理实测。');
    return;
  }
  const faster = rows.filter(k => latency(k) < latency(base));
  $('kernel-sub').textContent = full.length
    ? `${base.hardware} · 一次查询可返回多个动作。各模型的动作块长度不同，图中只比较同一模型。`
    : `${base.device} · 机器人每步只处理一帧图像，反量化开销可能抵消省下的访存。` +
      (faster.length ? `有 ${faster.length} 个低比特算子的 P50 快于 FP16。` : '实测的低比特算子都没有快过 FP16。');
  const ms = niceTicks(0, Math.max(...rows.map(r => p95(r) || latency(r))) || 1);
  const mem = niceTicks(0, Math.max(...rows.map(memory)) || 1);
  const axis = (x,ticks,label) => `<text class="ttl" x="${x}" y="21">${label}</text>${ticks.map(t =>
    `<text class="ax" x="${x+t/ticks.at(-1)*265}" y="49" text-anchor="middle">${t}</text>
     <path d="M${x+t/ticks.at(-1)*265} 58 v${rows.length*53}" stroke="${t ? '#E2E8F0' : '#94A3B8'}"/>`).join('')}`;
  const w = n => 265*n/ms.at(-1), g = n => 265*n/mem.at(-1);
  const note = full.length ? '实心条是平均查询耗时，细线延伸到 P95。右侧显示 NVML 稳态显存。'
    : '实心条是 P50，细线延伸到 P95。显存条中深色是权重，浅色是运行时的其他占用。';
  host.innerHTML = `<svg class="story-svg" viewBox="0 0 1100 ${rows.length*53+76}" role="img" aria-label="推理延迟与显存">
    ${axis(160,ms,full.length?'单次查询 (ms)':'每步延迟 (ms)')}${axis(695,mem,full.length?'稳态显存 (GiB)':'峰值显存 (GiB)')}
    ${rows.map((k,i) => {
      const ratio = latency(k)/latency(base);
      const label = ratio === 1 ? '' : `　${ratio>1?'慢':'快'} ${num(Math.max(ratio,1/ratio),2)}×`;
      const end = 160 + w(latency(k)), tip = 160 + w(p95(k));
      return `<g transform="translate(0 ${i*53+83})"><text class="lab" y="4">${esc(k.method_label || prettyMethod(k.kernel_id))}</text>
        <rect x="160" width="${w(latency(k))}" y="-6" height="12" rx="2" fill="#1E3A8A"/>
        ${p95(k) == null ? '' : `<path d="M${end} 0 H${tip} M${tip} -5 v10" stroke="#0F172A" stroke-width="1.25"><title>P95 ${num(p95(k))} ms</title></path>`}
        <text class="lab" x="443" y="4">${num(latency(k),1)} ms<tspan fill="${ratio>1?'#EA580C':'#0F766E'}">${label}</tspan></text>
        <rect x="695" y="-6" width="${g(memory(k))}" height="12" rx="2" fill="${full.length ? '#1D4ED8' : '#CBD5E1'}"/>
        ${k.weights_mib ? `<rect x="695" y="-6" width="${g(k.weights_mib/1024)}" height="12" rx="2" fill="#1E3A8A"><title>权重 ${num(k.weights_mib/1024,2)} GiB</title></rect>` : ''}
        <text class="lab" x="978" y="4">${num(memory(k),2)} GiB</text></g>`;
    }).join('')}
    <path d="M${160+w(latency(base))} 58 v${rows.length*53}" stroke="#0F172A" stroke-dasharray="4 3"/>
    </svg><p>${note}虚线和快慢倍数均以 FP16 为参照。</p>`;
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
  boardData = await api('leaderboard');
  if (rev !== routeRevision) return;
  const {tabs, models} = boardData.suite_catalog;
  const context = boardData.contexts.find(c => c.context_id === query.get('ctx'));
  const reportId = query.get('report') || context?.report_id;
  const options = analysisOptions();
  const requested = options.find(o => o.id === reportId);
  const id = query.get('bench');
  bench = tabs.find(b => b.id === (id === 'libero_long' ? 'libero' : id)) ||
    tabs.find(b => b.id === requested?.bench) || tabs.find(b => b.rows.length) || tabs[0];
  view = query.get('view') === 'matrix' ? 'matrix' : 'table';
  model = models.find(name => name === query.get('models')) || '';
  activeReportId = requested?.id || options.find(o => o.bench === bench.id && (!model || model === o.model))?.id || options[0]?.id;
  matrixSuite = bench.id === 'libero' && bench.columns.some(c => c.key === query.get('suite')) ? query.get('suite') : '';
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
  showHero(rev).catch(e => { if (rev === routeRevision) notice(e.message); });
  renderBoard();
  if (activeReportId) await selectReport(activeReportId,query);
  const focus = query.get('focus');
  if (rev === routeRevision && focus) (focus === 'matrix' ? $('context-tabs') : byId(focus+'-section'))?.scrollIntoView();
}

$('leaderboard').addEventListener('click', event => {
  const target = event.target;
  const row = target.closest('.clickable-row');
  if (row && !target.closest('a')) location.hash = row.querySelector('a').hash;
  const button = target.closest('button');
  if (!button) return;
  const d = button.dataset;
  let next;
  if (d.bench) {
    bench = boardData.suite_catalog.tabs.find(b => b.id === d.bench);
    matrixSuite = '';
    next = analysisOptions().find(o => o.bench === bench.id && (!model || o.model === model))?.id;
  } else if ('model' in d) {
    model = d.model;
    next = analysisOptions().find(o => o.bench === bench.id && (!model || o.model === model))?.id;
  } else if (d.report) next = d.report;
  else if (d.view) view = d.view;
  else if ('suite' in d) matrixSuite = d.suite;
  else if ('bits' in d) filterBits = d.bits;
  else if ('calib' in d) filterCalib = d.calib;
  else if (d.limit) riskLimit = Number(d.limit);
  else if ('clear' in d) {
    model = filterBits = filterCalib = '';
    $('budget-clear').click();
    return;
  } else if ('template' in d) {
    const template = JSON.parse(TEMPLATES.report[1]);
    template.benchmark = bench.label;
    template.task_suite = bench.template_hint.split(' / ')[0] || (bench.id === 'libero' ? 'libero_10' : 'libero_plus');
    downloadTextFile(`closed_loop_${bench.id}_template.json`, JSON.stringify(template, null, 2) + '\n');
    return;
  } else if (d.field) {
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
  if (next && next !== activeReportId) selectReport(next).catch(e => notice(e.message));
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
  filterMaxVramGib = $('filter-vram-gib').value === '' ? null : +$('filter-vram-gib').value;
  filterMaxLatMs = $('filter-lat-ms').value === '' ? null : +$('filter-lat-ms').value;
  renderBoard();
}
$('filter-vram-gib').oninput = $('filter-lat-ms').oninput = updateBudgetFilter;
$('budget-clear').onclick = () => {
  $('filter-vram-gib').value = $('filter-lat-ms').value = '';
  updateBudgetFilter();
};
$('toggle-ci').onchange = e => {showCi = e.target.checked; renderBoard();};
$('export-csv').onclick = () => {
  const csv = all('tr',$('scores')).map(row => [...row.cells].map(cell => {
    const value = cell.innerText.trim().replace(/[↑↓↕]/g,'').replaceAll('"','""');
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
      const major = Math.abs(d)>=6, color = major ? (d>0 ? '#EA580C' : '#2563EB') : '#CBD5E1';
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
    : `实测 ${cells.length} 对层：${neg} 对负交互（蓝色），${pos} 对正交互（橙色），${cells.length-neg-pos} 对为零。`;
  const size = 60*names.length+132;
  return `<div class="table-wrap"><svg class="layer-svg heatmap" width="${size+48}" height="${size+50}" viewBox="0 0 ${size+48} ${size+50}" role="img" aria-label="跨层交互热力图">
    <defs><linearGradient id="heat-scale"><stop stop-color="#2563EB"/><stop offset=".5" stop-color="#F1F5F9"/><stop offset="1" stop-color="#EA580C"/></linearGradient></defs>
    ${names.map((n,i) => `<text x="101" y="${127+i*60}" text-anchor="end">${esc(shortLayer(n))}</text>
      <text class="ax" transform="translate(${138+i*60} 86) rotate(-45)">${esc(shortLayer(n))}</text>
      <rect x="${111+i*60}" y="${94+i*60}" width="58" height="58" rx="4" fill="none" stroke="#CBD5E1" stroke-dasharray="3 3"/>`).join('')}
    ${cells.map(({i,j,value}) => {
      const t = Math.abs(value)/(max || 1);
      return `<g transform="translate(${111+j*60} ${94+i*60})">
        <rect width="58" height="58" rx="4" fill="#F1F5F9"/>
        <rect width="58" height="58" rx="4" fill="${value<0?'#2563EB':'#EA580C'}" opacity="${t}"/>
        <text x="29" y="33" text-anchor="middle" fill="${t>.6?'#fff':'#0F172A'}" font-weight="500">${num(value,2)}</text></g>`;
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
        ${ticks.map(t => `<text class="ax" x="${X(t)}" y="18" text-anchor="middle">${num(t)}×</text><path d="M${X(t)} 28 v${rows.length*30}" stroke="#E2E8F0"/>`).join('')}
        <text class="ttl" x="680" y="18" text-anchor="end">FP16</text><text class="ttl" x="800" y="18" text-anchor="end">量化后</text>
        <path d="M${X(1)} 28 v${rows.length*30}" stroke="#64748B" stroke-dasharray="4 3"/>
        ${rows.map((r,i) => `<g transform="translate(0 ${46+i*30})"><title>${esc(r.name)}</title>
          <text y="4">${esc(shortLayer(r.name))}</text>
          <line x1="${X(r.fp)}" x2="${X(r.q)}" stroke="#CBD5E1" stroke-width="2"/>
          <circle cx="${X(r.q)}" r="4.5" fill="#334155"/><circle cx="${X(r.fp)}" r="4.5" fill="#fff" stroke="#0F172A" stroke-width="1.75"/>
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
  return `<section class="surface-card suite-strip">
    <div><strong>LIBERO 四套件 · ${pct(row.avg_sr,2)}</strong>
      <small>${esc(row.hardware)} · ${row.primary_n} 局${row.budget_bf16 ? ' · '+pct(row.budget_bf16,0)+' BF16' : ''}</small>
      ${!full || row.detail_report_id !== rep.report_id ? `<a href="${target}">${full ? '查看 Long 子集与逐层分析' : '查看四套件完整报告'} →</a>` : ''}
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
    <h3>混合精度选层策略对照：为什么 RTN-Mixed 采用跨层交互选层？</h3>
    <p>在相同的 5% BF16 参数预算下，「单层孤立敏感度」只测一层量化后的误差，容易忽略多层同时量化时的误差放大。「跨层交互边际恢复」先量化整个模型，再逐层恢复 BF16，测量动作误差减少了多少，并校正层间的相互影响。</p>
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
    {title:'同初态配对是否完整',status:p.n === e.n && gate.status !== 'invalid' ? 'PASS' : 'FAIL',
     evidence:`${p.n} / ${e.n} 局按套件、任务、局号和完整初态哈希配对。`,fp16_ref:`成功 ${fp.success} / ${fp.n} 局`,
     recommendation:'四套件均值涵盖全部评测。下方逐局矩阵和两两对比使用 Long 套件。'},
    {title:'量化后有多少局退化',status:({pass:'PASS',fail:'FAIL',insufficient:'WARN',invalid:'FAIL'})[gate.status] || 'SKIP',
     evidence:e.is_baseline ? '全精度方案作为参照，不做退化判定。' : gate.tip,fp16_ref:`${fp.success} 局成功，作为退化率的分母。`,
     recommendation:'新增成功与退化分开统计，避免净成功率掩盖单局变化。'},
    {title:'哪个套件的成功率最低',status:'INFO',
     evidence:`${low.label} 成功率为 ${pct(low.methods[e.method_id].sr)}。`,fp16_ref:`同套件成功率 ${pct(low.fp_sr)}`,
     recommendation:'同一套件内比较各方案的成功率和退化局数，再判断差异是否集中在特定任务。'},
    {title:'推理时用了多少显存和时间',status:'INFO',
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
              const hasVid = Boolean(rep.method_outcomes.fp16?.[ep.sample_id]?.video);
              const tip = `${ep.category ? `${ep.category_label} · ` : ''}任务 ${ep.task_id} 第 ${ep.episode_idx} 局\n${ep.task_description}\n参照 A (${prettyMethod(aId)}): ${a?.ok ? '成功' : '失败'}${a?.steps ? ` (${a.steps}步)` : ''}\n方案 B (${prettyMethod(bId)}): ${b?.ok ? '成功' : '失败'}${b?.steps ? ` (${b.steps}步)` : ''}${hasVid ? '\n[3D + 双机位回放]' : ''}`;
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
        <div class="kpi-card kpi-cell click-ptr" id="kpi-filter-n10">
          <div class="kpi-label">退化局数</div><div class="kpi-val">${entry.is_baseline || !gate.nFpOk ? '—' : `${entry.paired.n10} / ${gate.nFpOk}`}</div>
          <div class="kpi-sub">${gate.ucb == null ? '' : '95% 上界 '+pct(gate.ucb)}</div>
        </div>
        <div class="kpi-card kpi-cell">
          <div class="kpi-label">结论</div><div class="kpi-val">${conclusion(entry)}</div>
          <div class="kpi-sub">允许退化 ≤ ${pct(riskLimit,0)}</div>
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
            <p>${esc(prettyMethod(aId))} → ${esc(prettyMethod(bId))}。点击格子查看成败和步数。${rep.sample_videos?.length ? '黑框标记有 FP16 与 RTN 三维回放和双机位原片的局。' : ''}</p>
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
            <small>逐层分析</small><h2>哪些层值得保留 BF16？</h2>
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
            <p>${rep.episodes_suite ? '核对同初态配对、退化风险、套件表现和推理开销。' : '检查整份报告的激活平滑、校准样本、算子开销和闭环激活范围。'}</p>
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
const trackName = mid => mid === 'fp16' ? 'FP16' : 'RTN (W4)';
const recordingUrl = sample => link('replay', {report:FEATURED_REPORT,sample,a:'fp16',b:'rtn_uniform'});

function rolloutCards(track, ep) {
  const start = track.start_pose;
  return `<article class="turn-card initial-state" data-step="0">
    <header><strong>Start · 初始状态</strong><button class="link-btn">▶ 跳至 Step 0</button></header>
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
  return `<div class="media-head">
    <div class="seg-group" id="replay-media-mode" role="group" aria-label="回放模式">
      <button data-mode="both" class="active">3D 仿真 + 双机位原片</button>
      <button data-mode="3d">仅 3D 交互仿真</button>
      <button data-mode="video">仅双机位视频</button>
    </div><span class="fps-tag mono">20 FPS</span>
  </div>
  <div id="replay-3d-pane">
    <div class="camera-bar">
      <div class="seg-group" id="replay-method-pills" role="group" aria-label="三维回放方案">
        ${tracks.map(([mid,t]) => `<button data-track="${mid}">${trackName(mid)} · ${t.success ? '成功' : '退化'}</button>`).join('')}
      </div>
      <div class="seg-group" id="replay-cam-pills" role="group" aria-label="相机视角"></div>
    </div>
    <div id="replay-3d-stage" class="sim-stage"><span class="stage-note">正在载入仿真场景…</span></div>
  </div>
  <div class="video-pair" id="video-pair">
    ${tracks.map(([mid,t],i) => `<figure class="video-pane">
      <video id="vid-${i ? 'b' : 'a'}" muted playsinline preload="auto" data-track-id="${mid}"
        aria-label="${trackName(mid)} 全局与腕部相机" src="${esc('.'+t.video)}"></video>
      <figcaption><strong class="gate-badge ${t.success ? 'pass' : 'fail'}">${trackName(mid)} · ${t.total_steps} 步${t.success ? '成功' : '超时退化'}</strong>
        <span><i>左：全局相机 Agent View</i> · <i>右：腕部相机 Wrist View</i> · <i>各 256×256</i></span>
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

function setupPlayback(doc, ep, rev) {
  const stage = byId('replay-3d-stage'), videos = all('#video-pair video');
  const list = byId('rollout-list'), follow = byId('rollout-follow');
  let mid = 'fp16', mode = 'both', mounted = false, active;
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
    byId('sync-status').textContent = `${trackName(mid)} · Turn ${turn.turn}/${track.turns.length} · 夹爪 ${turn.gripper_cmd}` +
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
  mountViewer(stage,byId('replay-cam-pills'),doc.scene_json).then(ok => {
    if (rev !== routeRevision) return;
    mounted = ok;
    if (ok) render(player.step,false);
  });
}

let keyNavHandler;
async function loadReplayView(query, rev) {
  if (!boardData) boardData = await api('leaderboard');
  const hasFeatured = boardData.reports.some(r => r.report_id === FEATURED_REPORT);
  const reportId = query.get('report') || (hasFeatured ? FEATURED_REPORT : boardData.primary_report_id);
  const [rep, recordings] = await Promise.all([
    getReportDetail(reportId), hasFeatured ? replayFile('manifest.json').catch(() => null) : null
  ]);
  if (rev !== routeRevision) return;
  const root = $('replay-root');
  if (!rep?.episodes_manifest?.length) {
    root.innerHTML = empty('该报告未包含逐局样本清单。');
    return;
  }
  const {entries, episodes_manifest:manifest, method_outcomes:outcomes} = rep;
  const baseline = entries.find(e => e.is_baseline) || entries[0];
  const ea = entries.find(e => e.method_id === query.get('a')) || baseline;
  const alternatives = entries.filter(e => e !== ea);
  const eb = alternatives.find(e => e.method_id === query.get('b')) ||
    alternatives.find(e => e.method_id === 'rtn_uniform') || alternatives[0] || ea;
  const a = ea.method_id, b = eb.method_id;
  const sampleId = query.get('sample') || (reportId === FEATURED_REPORT && recordings?.default_sample);
  const ep = manifest.find(e => e.sample_id === sampleId) || manifest[0];
  const sid = ep.sample_id;
  const cmp = compareMethodsLocal(rep,a,b);
  const bucket = query.get('bucket') || 'all';
  const pool = cmp?.buckets[bucket]?.some(item => item.sample_id === sid) ? cmp.buckets[bucket] : manifest;
  const index = pool.indexOf(ep);
  const move = offset => replayUrl(rep,pool[(index+offset+pool.length)%pool.length].sample_id,a,b,bucket);
  const featured = recordings?.episodes || [];
  const record = reportId === FEATURED_REPORT && featured.find(item => item.sample_id === sid);
  const doc = record ? await replayFile(record.file).catch(() => null) : null;
  if (doc && readOnly) await window.EMBODIQ_DEMO.prepareVideo('.'+doc.methods.fp16.video).catch(() => {});
  if (rev !== routeRevision) return;

  const outA = outcomes[a]?.[sid], outB = outcomes[b]?.[sid];
  const scope = rep.episodes_suite ? 'LIBERO-Long' : baseline.benchmark;
  const name = `${esc(baseline.model)} · ${esc(scope)}`;
  const zh = ep.suite === 'libero_10' && scope.startsWith('LIBERO') ? longTasksZh[ep.base_task_id ?? ep.task_id] : '';
  const links = featured.map(item => `<a class="recording-link ${doc && item.sample_id === sid ? 'active' : ''}"
    href="${recordingUrl(item.sample_id)}">Task ${item.task_id} · Ep ${item.episode_idx}</a>`).join('');
  const summary = `<div class="pair-summary">${[ea,eb].map((e,i) => {
    const o = i ? outB : outA;
    return `<div><strong>${i ? 'B' : 'A'} · ${esc(shortMethod(e))}</strong><span class="gate-badge ${!o ? 'invalid' : o.ok ? 'pass' : 'fail'}">
      ${!o ? '缺失' : o.ok ? '成功' : o.status === 'timeout' ? '超时' : '失败'}${o?.steps != null ? ` · ${o.steps} 步` : ''}</span></div>`;
  }).join('')}</div>`;
  const pairNote = doc && (!doc.methods[a] || !doc.methods[b]);
  const recordingDiff = doc && Object.entries(doc.methods).find(([id,t]) => outcomes[id]?.[sid]?.steps !== t.total_steps);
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
    ${featured.length ? `<nav class="replay-switcher-row" aria-label="带回放的样例">
      <strong>${reportId !== FEATURED_REPORT ? 'VLA-Adapter · LIBERO-Long ' : ''}<span class="media-badge">3D + 双机位回放</span></strong>
      ${links}</nav>` : ''}
    <p class="task-strip"><span class="task-en" lang="en">${esc(ep.task_description)}</span>${zh ? `<span class="task-zh">${esc(zh)}</span>` : ''}
      ${ep.category ? `<span class="neutral-tag">${esc(ep.category_label)} · ${esc(ep.category)}</span>` : ''}</p>
  </header>
  ${pairNote ? `<div class="paired-note">${summary}<p>本局仅录制了 FP16 与 RTN，以下视频和动作序列对应这两个方案。</p></div>` : ''}
  <div class="replay-workspace">
    <section class="surface-card media-stage">
      ${doc ? mediaHtml(doc) : `<section class="outcome-pane"><h2>同初态执行结果</h2>
        <p>这局保留了成败和步数，未附三维轨迹、双机位录像或动作序列。</p>
        <div class="timeline">${[ea,eb].map((e,i) => {
          const o = i ? outB : outA;
          const max = Math.max(outA?.steps || 0,outB?.steps || 0,1);
          return `<div><strong>${i?'B':'A'} · ${esc(shortMethod(e))}</strong>
            ${o?.steps == null ? '步数未记录' : `${o.steps} 步 · ${o.ok ? '成功' : '失败'}<svg width="100%" height="14" role="img" aria-label="执行步数">
            <rect width="100%" height="12" rx="2" fill="#E2E8F0"/>
            <rect width="${100*o.steps/max}%" height="12" rx="2" fill="${o.ok ? '#0F766E' : '#EA580C'}"/></svg>`}</div>`;
        }).join('')}</div>
        <p class="hash-label">初态哈希 <code>${esc(ep.init_sha || '未记录')}</code></p>
        ${readOnly ? '' : '<button id="replay-rerun-record" class="ghost-btn">新建评测并录制失败局</button>'}
      </section>`}
      ${recordingDiff ? `<p class="media-note">${trackName(recordingDiff[0])} 的报告记录为 ${outcomes[recordingDiff[0]][sid].steps} 步，回放按原片与轨迹的 ${recordingDiff[1].total_steps} 步同步。</p>` : ''}
    </section>
    <aside class="surface-card rollout-inspector">
      <div class="seg-group" id="replay-insp-tabs" role="group" aria-label="逐局记录">
        <button data-itab="rollout">动作序列 (Rollout)</button>
        <button data-itab="all">同初态全方案</button><button data-itab="raw">原始记录 (JSON)</button>
      </div>
      <div id="replay-insp-body">
        <section data-panel="rollout">${doc ? `<div class="rollout-toolbar">
          <div class="seg-group" id="rollout-method-pills">
            ${Object.keys(doc.methods).map(mid => `<button data-track="${mid}">${trackName(mid)} 动作序列</button>`).join('')}
          </div>
          <label class="toggle-inline"><input type="checkbox" id="rollout-follow" checked>跟随播放高亮</label></div>
          <div id="rollout-list" tabindex="0" aria-label="按动作块查看仿真步骤"></div>` : `<div class="outcome-pane">
          ${summary}${featured.length ? `<p>查看带完整动作序列的 VLA-Adapter 样例</p><div class="replay-switcher-row">${links}</div>` : ''}</div>`}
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
  if (doc) setupPlayback(doc,ep,rev);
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
async function loadRunsView(_query, rev) {
  const [repRes, runRes] = await Promise.all([api('reports'), api('runs')]);
  if (rev !== routeRevision) return;
  const reports = repRes.reports || [];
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
                      ${r.active ? `<button type="button" class="ghost-btn" data-cancel-run="${esc(r.run_id)}">停止</button>` : ''}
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
    for (const b of all('[data-cancel-run]', host)) {
      b.onclick = async () => {
        b.disabled = true;
        try {
          await api(`runs/${encodeURIComponent(b.dataset.cancelRun)}/cancel`, {});
          await loadRunsView(new URLSearchParams(), routeRevision);
        } catch (err) {
          notice(err.message);
        }
      };
    }
  }

  draw();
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
    <thead><tr><th>基座模型</th><th>量化方案</th><th>成功率</th><th>相对 FP16</th><th>退化局数</th>
    <th>Clopper-Pearson 95% 上界</th><th>结论（允许退化 ≤ ${pct(riskLimit,0)}）</th></tr></thead>
    <tbody>${entries.map(r => {
      const g = gateFor(r);
      return `<tr><td>${esc(data.model)}</td><td>${esc(r.name)}</td><td>${pct(r.sr)} · ${r.success}/${r.n}</td>
      <td>${r.is_baseline ? '—' : signedPp(r.paired.delta_sr)+' pp'}</td>
      <td>${r.is_baseline ? '—' : `${pairedBar(r.paired)} 退化 ${r.paired.n10} / ${g.nFpOk}`}</td>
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

  for (const key of CHOICE_GROUPS) {
    const list = cfgMap[key];
    const want = prefill?.[key.slice(0, -1)];
    byId(key).innerHTML = list.map((val, idx) => {
      const locked = key === 'methods' && val === 'fp16';
      const checked = locked || (key === 'suites' && want === 'libero_all' ? val.startsWith('libero_') : want && list.includes(want) ? val === want : idx === 0);
      const labels = {vla_adapter:'VLA-Adapter',openvla:'OpenVLA-7B',fastwam:'FastWAM',libero_10:'LIBERO-Long',libero_plus:'LIBERO-Plus'};
      const label = key === 'methods' ? prettyMethod(val) : labels[val] || val;
      return `<label class="choice-pill">
        <input type="checkbox" name="${key}" value="${esc(val)}" ${checked ? 'checked' : ''} ${locked ? 'disabled' : ''}>
        <span>${esc(label)}</span>
      </label>`;
    }).join('');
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
    for (const el of createForm.elements) el.disabled = true;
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
  const rev = ++routeRevision;
  notice('');
  const rawHash = location.hash.slice(1) || 'leaderboard';
  const [rawKey, rawSearch = ''] = rawHash.split('?');
  const query = new URLSearchParams(rawSearch);
  if ([.02,.05,.10].includes(Number(query.get('tol')))) riskLimit = Number(query.get('tol'));
  heroPlayer?.play(false);
  replayPlayer?.play(false);
  heroPlayer = replayPlayer = null;
  viewer?.detach();
  $('replay-root').replaceChildren();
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
