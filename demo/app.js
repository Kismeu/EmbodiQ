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
  fp16: 'FP16（基线）',
  bf16: 'BF16 基线',
  fp_fp: 'FP16（基线）',
  rtn: 'RTN',
  rtn_uniform: 'RTN',
  rtn_mixed: 'RTN · 混合精度配方',
  rtn_fine_5pct: 'RTN W4 · 交互选层 5%',
  rtn_isolated_5pct: 'RTN W4 · 单层选层 5%',
  gptq: 'GPTQ',
  gptq_512: 'GPTQ',
  awq: 'AWQ',
  awq_512: 'AWQ',
  fp8: 'FP8 E4M3',
  smoothquant: 'SmoothQuant',
  smoothquant_guarded_512: 'SmoothQuant',
  smoothquant_fine_5pct: 'SmoothQuant · 交互 5%',
  rtn_tinygemm: 'W4 · TinyGEMM',
  rtn_triton: 'W4 · Triton',
  smoothquant_int8: 'W8A8 · INT8 GEMM',
  fp8_e4m3fn: 'FP8 · E4M3'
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

// Six LIBERO-Plus perturbation families, shortened to fit table headers.
const PERTURB_SHORT = {
  'Background Textures': '背景纹理', 'Camera Viewpoints': '相机视角', 'Language Perturbations': '语言改写',
  'Light Conditions': '光照变化', 'Objects Layout': '物体布局', 'Robot Initial States': '初态偏移'
};
const PERTURB_SHORT_BY_LABEL = {
  '背景纹理变化': '背景纹理', '相机视角偏移': '相机视角', '语言指令改写': '语言改写',
  '光照条件变化': '光照变化', '物体初始布局': '物体布局', '机械臂初态偏移': '初态偏移'
};
const shortPerturb = (key, label) => PERTURB_SHORT[key] || PERTURB_SHORT_BY_LABEL[label] || label || key;

function prettyMethod(id, fallback) {
  if (fallback && fallback !== id && !fallback.includes('_')) return fallback;
  if (!id) return '-';
  return METHOD_NAMES[id] || fallback || id.replaceAll('_', ' ');
}

function shortMethod(row) {
  return row?.canonical_label || row?.short_label || METHOD_NAMES[row?.method_id] || prettyMethod(row?.method_id, row?.method_label);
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
  if (row.is_baseline) return {status: 'baseline', label: '—', icon: '·', tone: '', tip: '原版全精度对照基线'};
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
      label: '退化超标', icon: '✕', tone: 'fail',
      tip: `退化 ${n10}/${nFpOk} (${pct(crr, 1)})，超出 ${limPct}% 的允许值`
    };
  }
  return {
    status: 'insufficient', crr, ucb, nFpOk,
    label: '样本不够', icon: '?', tone: 'warn',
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

function findEpisodeVideos(rep, methodA, methodB, taskId, episodeIdx) {
  const vids = rep?.sample_videos || [];
  const resolveFor = mid => {
    for (const v of vids) {
      if (Number(v.task_id) !== Number(taskId) || Number(v.episode_idx) !== Number(episodeIdx)) continue;
      if (mid === 'fp16' && v.fp16_video) return v.fp16_video.replace(/^\.\//, '/');
      const qm = String(v.quant_method || '').toLowerCase();
      if ((mid === 'rtn_uniform' || mid === 'rtn') && (qm.includes('uniform') || qm === 'rtn') && v.quant_video) {
        return v.quant_video.replace(/^\.\//, '/');
      }
    }
    return null;
  };
  const norm = u => {
    if (!u) return null;
    if (readOnly && u.startsWith('/videos/')) return '.' + u;
    return u;
  };
  return {videoA: norm(resolveFor(methodA)), videoB: norm(resolveFor(methodB))};
}

/* ---------- Topbar GPU Status Pill ---------- */
function gpuBarSvg(usedPct, level = 'ok') {
  const fill = level === 'high' ? '#c93838' : level === 'mid' ? '#c87d0a' : '#138a52';
  const w = Math.max(0, Math.min(200, (usedPct / 100) * 200));
  return `<svg class="gpu-svg" viewBox="0 0 200 6" aria-hidden="true">
    <rect x="0" y="0" width="200" height="6" rx="3" fill="#eae8e2"/>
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

function rowMatchesFilters(row) {
  if (row.is_baseline) return true;
  if (filterBits === '8' && row.weight_bits !== 8) return false;
  if (filterBits === '4' && !(row.weight_bits === 4 && !row.budget_bf16)) return false;
  if (filterBits === 'mixed' && !(row.budget_bf16 > 0 || String(row.precision).includes('+'))) return false;
  if (filterCalib && row.calibration_kind !== filterCalib) return false;
  if (Number.isFinite(filterMaxVramGib)) {
    const vramGib = row.kernel?.peak_vram_mib != null ? row.kernel.peak_vram_mib / 1024 : null;
    if (vramGib == null || vramGib > filterMaxVramGib) return false;
  }
  if (Number.isFinite(filterMaxLatMs)) {
    const p95 = row.kernel?.p95_ms;
    if (p95 == null || p95 > filterMaxLatMs) return false;
  }
  return true;
}

/* Benchmark scope and shareable analysis state */
let bench, view, model, expanded, analysisReport;
const groups = {
  n11: ['都成功', '#cfe8d9'], n10: ['退化', '#e66432'],
  n01: ['新增成功', '#2874d4'], n00: ['都失败', '#e6e4dd']
};
const tones = {baseline:'#111110', pass:'#138a52', insufficient:'#85837c', fail:'#e66432', invalid:'#85837c'};
const rowsFor = id => boardData.entries.filter(r => r.report_id === id);
const link = (page, params) => `#${page}?${new URLSearchParams(params)}`;
const methodUrl = (e, extra = {}) => link('method', {report:e.report_id, method:e.method_id, tol:riskLimit, ...extra});
const replayUrl = (r, sample, a, b, bucket) => link('replay', {report:r.report_id, sample, a, b, bucket, tol:riskLimit});
const methodName = r => r.canonical_label?.replace(/ \([^()]+\)$/, '') || shortMethod(r);
const shared = r => r.kernel_match === 'reference' ? '†' : '';
const costs = {
  peak_vram: r => r.kernel?.peak_vram_mib == null ? null : r.kernel.peak_vram_mib / 1024,
  kernel_p95: r => r.kernel?.p95_ms,
  weights: r => r.weights_mib == null ? null : r.weights_mib / 1024,
  query_p50: r => r.query_p50_ms
};
const sortValues = {...costs, sr:r => r.sr, delta:r => r.delta_sr, lost:r => r.paired?.n10};
const gateFor = r => evaluateGate(r, riskLimit);
function conclusion(r, dotOnly = false) {
  const g = gateFor(r);
  if (r.is_baseline && !dotOnly) return '—';
  return `<span class="decision ${g.status}" title="${esc(g.tip)}"><i></i>${dotOnly ? '' : g.label}</span>`;
}
function pairedBar(p, full = false) {
  if (!p?.n) return '';
  let start = 0;
  const bars = Object.entries(groups).map(([key,[label,color]]) => {
    const x = start;
    start += p[key];
    return `<rect x="${x}" width="${p[key]}" height="8" fill="${color}"><title>${label} ${p[key]} 局</title></rect>`;
  }).join('');
  const limit = Math.floor(riskLimit * (p.n11+p.n10));
  const tick = 100 * Math.min(p.n, p.n11 + limit) / p.n;
  return `<svg class="${full ? 'paired-full' : 'micro'}" aria-label="逐局结果" height="${full ? 37 : 8}">
    <svg class="outcome-track" y="${full ? 4 : 0}" height="8" width="100%" viewBox="0 0 ${p.n} 8" preserveAspectRatio="none" shape-rendering="crispEdges">${bars}</svg>
    ${full ? `<line x1="${tick}%" x2="${tick}%" y1="0" y2="17" stroke="#111110"/>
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
  if (location.hash.split('?')[0] === '#create') return;
  const params = {bench:bench.benchmark_id, view, tol:riskLimit, report:activeReportId};
  for (const [key,val] of Object.entries({models:model, bits:filterBits, calib:filterCalib, vram:filterMaxVramGib,
    lat:filterMaxLatMs, a:h2hA, b:h2hB, bucket:h2hBucket, sort:sortField, dir:sortDir, expanded:expanded ? 1 : '', axis:paretoAxis})) {
    if (val !== '' && val != null) params[key] = val;
  }
  history.replaceState(null, '', link('leaderboard', params));
}
function renderIntro() {
  const s = boardData.scale_summary;
  $('scale').innerHTML = [[s.n_models,'个基座模型'],[s.n_benchmarks,'个评测基准'],[s.n_methods,'种量化方案'],[num(s.total_paired_episodes,0),'局配对记录']]
    .map(([n,label]) => `<span class="stat"><b>${n}</b>${label}</span>`).join('');
  const date = boardData.benchmarks.flatMap(b => b.models.map(m => m.date)).filter(Boolean).sort().at(-1);
  $('generated').textContent = date ? `数据更新于 ${date.slice(0,10)}` : '';
  const findings = [];
  for (const b of boardData.benchmarks) {
    for (const m of b.models) {
      const entries = rowsFor(m.report_id);
      const fp = entries.find(e => e.is_baseline);
      if (!fp) continue;
      const quant = entries.filter(e => !e.is_baseline && e.paired?.n10 > 0 && gateFor(e).status !== 'invalid');
      const above = quant.find(e => e.n === fp.n && e.success > fp.success);
      const tied = quant.find(e => quant.some(t => t.n === e.n && t.success === e.success && t.paired.n10 > e.paired.n10));
      const other = tied && quant.find(t => t.n === tied.n && t.success === tied.success && t.paired.n10 > tied.paired.n10);
      const e = b.is_perturbed ? above || tied : tied || above;
      if (!e) continue;
      const url = link('leaderboard', {report:m.report_id,a:fp.method_id,b:e.method_id,bucket:'n10',focus:'h2h',tol:riskLimit});
      const info = e === above
        ? `${esc(methodName(e))} 成功 ${e.success}/${e.n}，高于 FP16 的 ${fp.success}/${fp.n}，仍退化了 <b>${e.paired.n10} 局</b>。`
        : `${esc(methodName(e))} 和 ${esc(methodName(other))} 同为 ${pct(e.sr)}，退化却是 <b>${e.paired.n10}/${m.fp_ok}</b> 和 <b>${other.paired.n10}/${m.fp_ok}</b>。`;
      findings.push(`<p><strong>${esc(b.benchmark)} · ${esc(m.model)}</strong> ${info} <a href="${url}">查看这 ${e.paired.n10} 局 →</a></p>`);
      break;
    }
  }
  $('findings').innerHTML = findings.reverse().slice(0,2).join('');
}
function compareRows(a,b) {
  if (a.is_baseline !== b.is_baseline) return a.is_baseline ? -1 : 1;
  if (sortField) {
    const x = sortValues[sortField](a), y = sortValues[sortField](b);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return Number.isFinite(y) - Number.isFinite(x);
    return (x-y)*sortDir;
  }
  const order = ['pass','insufficient','fail','invalid'];
  const x = gateFor(a), y = gateFor(b);
  return order.indexOf(x.status) - order.indexOf(y.status) ||
    (x.ucb ?? Infinity) - (y.ucb ?? Infinity) || b.sr - a.sr;
}
function boardTable(headers, rows) {
  $('scores').classList.remove('is-expanded');
  $('scores').tHead.innerHTML = `<tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr>`;
  $('scores').tBodies[0].innerHTML = rows || `<tr><td colspan="${headers.length}">暂无匹配数据。<a href="#assets">提交结果 →</a></td></tr>`;
}
function renderRanking(models) {
  const entries = models.flatMap(m => rowsFor(m.report_id)).filter(rowMatchesFilters);
  const categories = new Map();
  for (const r of entries) {
    for (const [key,rate] of Object.entries(r.perturbation_rates || {})) categories.set(key,rate.label);
  }
  $('perturb-toggle').hidden = !categories.size;
  $('perturb-toggle').textContent = `${expanded ? '收起' : '展开'} ${categories.size} 类扰动列`;
  $('perturb-toggle').setAttribute('aria-expanded',String(expanded));
  const cols = expanded ? [...categories] : [];
  const sort = (k,label) => `<button data-field="${k}">${label} ${sortField === k ? (sortDir > 0 ? '↑' : '↓') : '↕'}</button>`;
  const headers = ['#','基座模型','量化方案',sort('sr','成功率'),sort('delta','相对 FP16'),sort('lost','退化局数'),'结论',
    ...cols.map(([key,label]) => `<span class="pert-col" title="${esc(label)}">${esc(shortPerturb(key,label))}</span>`),
    sort('peak_vram','峰值显存'),sort('kernel_p95','每步延迟 P95'),'详情'];
  const html = models.map(m => {
    const group = entries.filter(r => r.report_id === m.report_id).sort(compareRows);
    const hardware = m.hardware?.replace(/^NVIDIA /,'').split('-')[0];
    const info = [m.seed != null && `seed ${m.seed}`,hardware].filter(Boolean).join(' · ');
    let rank = 0;
    return `<tr class="group-row"><th colspan="${headers.length}">${esc(m.model)} · ${m.n} 局同初态 ${info ? `（${esc(info)}）` : ''}${m.n < 50 ? ' · 样本较少，仅供预览' : ''}</th></tr>` +
      group.map(r => {
        const g = gateFor(r), p = r.paired;
        const mem = costs.peak_vram(r), lat = costs.kernel_p95(r);
        return `<tr class="clickable-row ${r.is_baseline ? 'baseline-row' : ''}">
          <td>${r.is_baseline ? '—' : ++rank}</td>
          <td><i class="model-dot m${bench.models.indexOf(m)%3}"></i> ${esc(r.model)}</td>
          <td><a href="${methodUrl(r)}">${esc(methodName(r))}</a> ${r.is_baseline ? '' : `<small>${esc(r.precision)}</small>`}${r.provenance?.source === 'local' ? ' · 本地导入' : ''}</td>
          <td title="${r.success} / ${r.n} 局"><strong>${pct(r.sr)}</strong>${showCi && r.ci95 ? `<small>${r.ci95.map(v => pct(v)).join(' – ')}</small>` : ''}</td>
          <td>${r.is_baseline || r.delta_sr == null ? '—' : signedPp(r.delta_sr)+' pp'}</td>
          <td title="${esc(g.tip)}">${r.is_baseline || !p || g.status === 'invalid' ? '—' : `${pairedBar(p)} 退化 ${p.n10} / ${g.nFpOk}`}</td>
          <td>${conclusion(r)}</td>
          ${cols.map(([key]) => {
            const v = r.perturbation_rates?.[key];
            return v ? `<td class="pert-col" title="${esc(v.label)} · 成功 ${v.success}/${v.n} · 退化 ${v.n10}/${v.fp_ok}">${pct(v.sr)}</td>` : '<td class="pert-col">—</td>';
          }).join('')}
          <td>${Number.isFinite(mem) ? num(mem,2)+' GiB'+shared(r) : '—'}</td>
          <td>${lat != null ? num(lat,0)+' ms'+shared(r) : '—'}</td>
          <td><a href="${methodUrl(r)}" aria-label="${esc(methodName(r))} 详情">详情 →</a></td>
        </tr>`;
      }).join('');
  }).join('');
  boardTable(headers,html);
  $('scores').classList.toggle('is-expanded', cols.length > 0);
  $('count').textContent = `共 ${entries.length} 条记录`;
  $('shared-note').hidden = !entries.some(shared);
}
function renderMatrix() {
  const matrix = boardData.cross_model_matrix.find(x => x.benchmark_id === bench.benchmark_id);
  const rows = new Map(boardData.entries.map(e => [e.id,e]));
  const missing = '<td class="unmeasured">未测 <a href="#assets">提交 →</a></td>';
  boardTable(['量化方案',...matrix.models.map(esc),'其他模型（欢迎提交）'],matrix.rows.map(row => {
    const cells = matrix.models.map(name => rows.get(row.cells[name]?.id));
    if (cells.some(Boolean) && !cells.some(r => r && rowMatchesFilters(r))) return '';
    return `<tr><td>${esc(row.label)}</td>${cells.map(e => {
      if (!e) return missing;
      if (!rowMatchesFilters(e)) return '<td>已筛除</td>';
      const g = gateFor(e);
      return `<td><a class="matrix-link" href="${methodUrl(e)}">${conclusion(e,true)} ${pct(e.sr)} <span>${e.is_baseline ? e.n+' 局' : g.status === 'invalid' ? '未配对' : `退化 ${e.paired.n10}/${g.nFpOk}`}</span></a></td>`;
    }).join('')}${missing}</tr>`;
  }).join(''));
  $('count').textContent = '同一方案按基座模型并排展示，点击实测值查看详情。';
}
function renderShift(models) {
  const pairs = boardData.clean_to_perturbed.filter(p => models.some(m => m.model === p.model));
  boardTable(['基座模型','量化方案','LIBERO-Long · 干净环境','成功率变化','LIBERO-Plus · 6 类扰动'],
    pairs.map(pair => [...pair.rows].sort((a,b) => b.drop_pp-a.drop_pp).map(r => {
      const entry = side => rowsFor(pair[side+'_report_id']).find(e => e.method_id === r[side+'_method_id']);
      if (!rowMatchesFilters(entry('clean'))) return '';
      function cell(side) {
        const lost = r[side+'_n10'];
        return `<td><a class="cell-link" href="${methodUrl(entry(side))}"><strong>${pct(r[side+'_sr'])}</strong><span class="muted-sub">${r.is_baseline || lost == null ? '基线' : `退化 ${lost}/${r[side+'_fp_ok']}`}</span></a></td>`;
      }
      const y = v => 29 - v*26;
      const down = r.drop_pp > 0, color = down ? groups.n10[1] : groups.n01[1];
      return `<tr><td>${esc(pair.model)}</td><td>${esc(r.label)}</td>${cell('clean')}
        <td><span class="shift-cell"><svg class="shift" width="96" height="32" aria-hidden="true">
        <circle cx="6" cy="${y(r.clean_sr)}" r="3" fill="#fff" stroke="#111110" stroke-width="1.5"/>
        <path d="M10 ${y(r.clean_sr)} L86 ${y(r.perturbed_sr)}" fill="none" stroke="${color}" stroke-width="1.75" stroke-linecap="round"/>
        <circle cx="90" cy="${y(r.perturbed_sr)}" r="3.5" fill="${color}"/></svg>
        <span class="shift-pp ${down ? 'down' : 'up'}">${signedPp(-r.drop_pp/100)} pp</span></span></td>${cell('perturbed')}</tr>`;
    }).join('')).join(''));
  $('count').textContent = '按成功率降幅排序。两套基准的任务和局数不同，退化分别相对各自的 FP16 计算。';
}
function renderBoard() {
  const models = bench.models.filter(m => !model || m.report_id === model);
  const pills = bench.models.map(m => `<button data-model="${esc(m.report_id)}">${esc(m.model)}</button>`).join('');
  $('context-tabs').innerHTML = boardData.benchmarks.map(b =>
    `<button class="ctx-tab" data-bench="${esc(b.benchmark_id)}">${esc(b.benchmark)} <small><span>${esc(b.subtitle)}</span>${b.models.length > 1 ? ` · <span>${b.models.length} 个基座模型</span>` : ''}</small></button>`).join('');
  $('model-pills').innerHTML = '<button data-model="">全部</button>'+pills;
  $('model-filter').hidden = view === 'matrix';
  $('analysis-pills').innerHTML = pills;
  $('analysis-model').hidden = models.length < 2;
  for (const [id,key,value] of [['context-tabs','bench',bench.benchmark_id],['view-pills','view',view],
    ['model-pills','model',model],['analysis-pills','model',activeReportId],['bit-pills','bits',filterBits],
    ['calib-pills','calib',filterCalib],['gate-pills','limit',riskLimit]]) activate('#'+id+' button',key,value);
  $('perturb-toggle').hidden = $('shared-note').hidden = true;
  $('toggle-ci').parentElement.hidden = document.querySelector('.board-foot .legend-inline').hidden = view !== 'table';
  if (view === 'matrix') renderMatrix();
  else if (view === 'shift') renderShift(models);
  else renderRanking(models);
  const layer = rowsFor(activeReportId).find(r => r.canonical_id === 'rtn_fine_5pct') || rowsFor(activeReportId)[0];
  if (layer) $('jump-layers').href = methodUrl(layer,{focus:'layers'});
  $('jump-matrix').href = link('leaderboard',{bench:bench.benchmark_id,view:'matrix',tol:riskLimit,focus:'matrix'});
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
  const status = !c.exact ? '仅有汇总数据' : c.n === rep.episodes_manifest.length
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
      const v = findEpisodeVideos(rep,h2hA,h2hB,ep.task_id,ep.episode_idx);
      const square = method => `<i class="sq ${rep.method_outcomes[method][ep.sample_id].ok ? 'sq-both' : 'sq-none'}"></i>`;
      return `<a href="${replayUrl(rep,ep.sample_id,h2hA,h2hB,h2hBucket)}"><strong>任务 ${ep.task_id} · 第 ${ep.episode_idx} 局</strong>
        <span>${esc(ep.task_description)}</span><span>A ${square(h2hA)} <span class="nowrap">B ${square(h2hB)}</span></span>
        <span>${v.videoA && v.videoB ? '▶ 对比视频' : '查看详情 →'}</span></a>`;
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
  const cost = costs[paretoAxis], rows = rep.entries.filter(e => Number.isFinite(cost(e)));
  const host = $('pareto-svg-host'), note = $('pareto-unmeasured');
  note.hidden = true;
  if (!rows.length) {
    host.innerHTML = empty('这个模型还没有该项实测数据。');
    return;
  }
  const ticks = niceTicks(0,Math.max(...rows.map(cost)) || 1);
  const yTicks = niceTicks(Math.max(0,Math.min(...rows.map(e => e.sr*100))-4),100);
  const X = e => 55 + cost(e)/ticks.at(-1)*716;
  const Y = v => 30+(100-v)/(100-yTicks[0])*275;
  const fp = rows.find(e => e.is_baseline);
  const frontier = [];
  for (const r of [...rows].sort((a,b) => cost(a)-cost(b) || b.sr-a.sr)) {
    if (gateFor(r).status === 'pass' && r.sr > (frontier.at(-1)?.sr ?? -1)) frontier.push(r);
  }
  // Equal costs often share a single kernel. Reserve a separate label lane for each cost.
  const sets = unique(rows.map(cost)).map(x => rows.filter(e => cost(e) === x))
    .sort((a,b) => Y(a[0].sr*100)-Y(b[0].sr*100));
  const height = Math.max(372,sets.length*44+80);
  const unit = ['weights','peak_vram'].includes(paretoAxis) ? 'GiB' : 'ms';
  const axisTitle = {peak_vram:'峰值显存 (GiB)',kernel_p95:'每步延迟 P95 (ms)',weights:'静态权重体积 (GiB)',query_p50:'闭环查询耗时 P50 (ms)'}[paretoAxis];
  const missing = rep.entries.filter(e => !rows.includes(e)).map(methodName);
  const references = rows.filter(r => shared(r) && ['peak_vram','kernel_p95'].includes(paretoAxis));
  note.hidden = !missing.length && !references.length;
  note.textContent = [missing.length ? '未实测：'+missing.join('、') : '', references.length ? '† 与同模型 RTN W4 共用 TinyGEMM 算子实测：'+references.map(methodName).join('、') : ''].filter(Boolean).join('　');
  host.innerHTML = `<svg class="story-svg" viewBox="0 0 1080 ${height}" role="img" aria-label="成本与成功率">
    ${yTicks.filter(t => t<=100).map(t => `<path d="M55 ${Y(t)}h716" stroke="#efeee9"/><text class="ax" x="45" y="${Y(t)+4}" text-anchor="end">${t}%</text>`).join('')}
    <path d="M55 305.5h716" stroke="#d2d0c8"/>
    ${ticks.map(t => `<path d="M${55+716*t/ticks.at(-1)} 305v5" stroke="#d2d0c8"/><text class="ax" x="${55+716*t/ticks.at(-1)}" y="326" text-anchor="middle">${t}</text>`).join('')}
    <text class="ax" x="771" y="350" text-anchor="end">${axisTitle} →</text>
    <text class="ax" x="55" y="16">成功率 ↑</text>
    ${fp ? `<path d="M55 ${Y(fp.sr*100)}h716" stroke="#85837c" stroke-dasharray="5 4"/>
      <text x="765" y="${Y(fp.sr*100)-9}" text-anchor="end" class="baseline-label">FP16 ${pct(fp.sr)}</text>` : ''}
    ${frontier.length ? `<path d="M${X(frontier[0])} ${Y(frontier[0].sr*100)}${frontier.slice(1).map(e => ` H${X(e)} V${Y(e.sr*100)}`).join('')}" stroke="#8a8983" fill="none" stroke-width="1.5"/>` : ''}
    ${sets.map((set,i) => {
      const e = set[0], rowY = 55+i*Math.max(44,235/sets.length);
      const name = set.length === 1 ? methodName(e) : `${set.length} 个${set.every(r => r.weight_bits===4) ? ' W4 ' : ''}方案${set.some(shared) ? ' †' : ''}`;
      const rates = set.map(r => r.sr);
      const range = Math.min(...rates) === Math.max(...rates) ? pct(e.sr) : `${pct(Math.min(...rates))} – ${pct(Math.max(...rates))}`;
      return `<path d="M${X(e)} ${Y(e.sr*100)} H780 L823 ${rowY-4}" fill="none" stroke="#e2e0d9"/>
        <text class="lab" x="830" y="${rowY}">${esc(name)}</text><text class="sub" x="830" y="${rowY+16}">${num(cost(e),2)} ${unit} · ${range}</text>`;
    }).join('')}
    ${rows.map(e => `<a href="${methodUrl(e)}"><circle cx="${X(e)}" cy="${Y(e.sr*100)}" r="5.5" fill="${tones[gateFor(e).status]}" stroke="#fff" stroke-width="1.5"><title>${esc(shortMethod(e))} · ${pct(e.sr)} · ${gateFor(e).label}</title></circle></a>`).join('')}
    </svg><div class="legend-inline">${[['baseline','FP16'],['pass','通过'],['insufficient','样本不够'],['fail','退化超标']].map(([k,v]) =>
      `<span class="decision ${k}"><i></i>${v}</span>`).join('')}</div>`;
}
function renderFragility(rep) {
  const rows = [...rep.task_breakdown || []].filter(t => t.methods[h2hB] && t.fp_sr != null);
  const lost = t => t.methods[h2hB].n10;
  rows.sort((a,b) => fragilitySort === 'fp' ? a.fp_sr-b.fp_sr : lost(b)-lost(a));
  const host = $('fragility-host');
  $('fragility-title').textContent = bench.is_perturbed ? '哪类环境扰动影响最大。' : '哪些任务最先退化。';
  $('fragility-sub').innerHTML = `<span class="chart-legend"><span class="lg"><i class="lg-ring"></i>FP16</span>
    <span class="lg"><i class="lg-dot"></i>${esc(shortMethod(rep.entries.find(e => e.method_id === h2hB)))}</span>
    <span class="lg"><i class="lg-tick"></i>其他方案</span><span>点 ▶ 查看退化的局</span></span>`;
  activate('#fragility-sort button','sort',fragilitySort);
  const base = rep.entries.find(e => e.is_baseline);
  if (!rows.length || !base) {
    host.innerHTML = empty('暂无逐局配对记录。');
    return;
  }
  const ticks = [0,25,50,75,100];
  host.innerHTML = `<div class="frag-row"><strong>${bench.is_perturbed ? '环境扰动' : '任务'}</strong>
    <div class="axis-labels">${ticks.map(x => `<span>${x}%</span>`).join('')}</div><span>FP16 · 退化</span></div>`+
    rows.map(t => {
      const r = t.methods[h2hB], x = 100*t.fp_sr+'%', y = 100*r.sr+'%';
      const same = Math.abs(r.sr - t.fp_sr) < 1e-9;
      const color = same ? '#52514c' : r.sr < t.fp_sr ? groups.n10[1] : groups.n01[1];
      const sid = r.n10_sample_ids?.[0];
      return `<div class="frag-row"><div>${esc(t.label)} <small>${esc(t.subtitle || '')}</small></div>
        <svg width="100%" height="44" overflow="visible">
        ${ticks.map(tick => `<line x1="${tick}%" x2="${tick}%" y1="2" y2="42" stroke="${tick === 0 ? '#e2e0d9' : '#f1f0eb'}"/>`).join('')}
        ${Object.entries(t.methods).filter(([id]) => id!==h2hB && id!==base.method_id).map(([id,m]) =>
          `<rect x="${100*m.sr}%" y="17" width="1.5" height="10" fill="#c9c7bf"><title>${esc(prettyMethod(id))} ${pct(m.sr)}</title></rect>`).join('')}
        <line x1="${x}" x2="${y}" y1="22" y2="22" stroke-width="2.5" stroke="${color}" stroke-opacity=".55"/>
        <circle cx="${y}" cy="22" r="5" fill="${color}" stroke="#fff" stroke-width="1.25"><title>${pct(r.sr)}</title></circle>
        <circle cx="${x}" cy="22" r="5" stroke="#111110" stroke-width="1.75" fill="${same ? 'none' : '#fff'}"><title>FP16 ${pct(t.fp_sr)}${same ? ' · 与方案 B 相同' : ''}</title></circle>
        ${same ? `<circle cx="${x}" cy="22" r="2.25" fill="${color}"/>` : ''}</svg>
        <span title="FP16 成功 ${t.fp_ok} 局，量化后其中 ${r.n10} 局失败">FP16 ${pct(t.fp_sr,0)} · 退化 ${r.n10}/${t.fp_ok}</span>
        <span>${sid ? `<a title="查看退化" href="${replayUrl(rep,sid,base.method_id,h2hB,'n10')}">▶</a>` : ''}</span></div>`;
    }).join('');
}

function renderKernelBreakdown() {
  const kernels = boardData.kernels.filter(k => k.batch_size === 1);
  const models = new Map(kernels.map(k => [k.model_family,k.model]));
  $('kernel-model-tabs').innerHTML = [...models].map(([k,name]) => `<button data-kernel="${esc(k)}">${esc(name)}</button>`).join('');
  activate('#kernel-model-tabs button','kernel',kernelModelFamily);
  const rows = kernels.filter(k => k.model_family === kernelModelFamily);
  const base = rows.find(k => k.kernel_id === 'fp16');
  const host = $('kernel-host');
  if (!base) {
    $('kernel-sub').textContent = '';
    host.innerHTML = empty('当前模型没有可比较的单帧实测。');
    return;
  }
  const faster = rows.filter(k => k.p50_ms < base.p50_ms);
  $('kernel-sub').textContent = `${base.device} · 机器人每步只处理一帧图像，反量化开销可能抵消省下的访存。`+
    (faster.length ? `有 ${faster.length} 个低比特算子的 P50 快于 FP16。` : '实测的低比特算子都没有快过 FP16。');
  const ms = niceTicks(0,Math.max(...rows.map(r => r.p95_ms)));
  const mem = niceTicks(0,Math.max(...rows.map(r => r.peak_vram_mib))/1024);
  const axis = (x,ticks,label) => `<text class="ttl" x="${x}" y="21">${label}</text>${ticks.map(t =>
    `<text class="ax" x="${x+t/ticks.at(-1)*265}" y="49" text-anchor="middle">${t}</text>
     <path d="M${x+t/ticks.at(-1)*265} 58 v${rows.length*53}" stroke="${t ? '#f1f0eb' : '#d2d0c8'}"/>`).join('')}`;
  const w = n => 265*n/ms.at(-1), g = n => 265*n/1024/mem.at(-1);
  host.innerHTML = `<svg class="story-svg" viewBox="0 0 1100 ${rows.length*53+76}" role="img" aria-label="每步延迟与显存">
    ${axis(160,ms,'每步延迟 (ms)')}${axis(695,mem,'峰值显存 (GiB)')}
    ${rows.map((k,i) => {
      const ratio = k.p50_ms/base.p50_ms;
      const y = i*53+83;
      const label = ratio === 1 ? '' : `　${ratio>1?'慢':'快'} ${num(Math.max(ratio,1/ratio),2)}×`;
      return `<g transform="translate(0 ${y})"><text class="lab" y="4">${esc(prettyMethod(k.kernel_id))}</text>
        <rect x="160" width="${w(k.p50_ms)}" y="-6" height="12" rx="2" fill="#5c5b56"/>
        <path d="M${160+w(k.p50_ms)} 0 H${160+w(k.p95_ms)} M${160+w(k.p95_ms)} -5 v10" stroke="#111110" stroke-width="1.25"><title>P95 ${num(k.p95_ms)} ms</title></path>
        <text class="lab" x="443" y="4">${num(k.p50_ms,0)} ms<tspan fill="${ratio>1?'#e66432':'#138a52'}">${label}</tspan></text>
        <rect x="695" y="-6" width="${g(k.peak_vram_mib)}" height="12" rx="2" fill="#dedcd5"/>
        <rect x="695" y="-6" width="${g(k.weights_mib)}" height="12" rx="2" fill="#5c5b56"><title>权重 ${num(k.weights_mib/1024,2)} GiB</title></rect>
        <text class="lab" x="978" y="4">${num(k.peak_vram_mib/1024,2)} GiB</text></g>`;
    }).join('')}
    <path d="M${160+w(base.p50_ms)} 58 v${rows.length*53}" stroke="#111110" stroke-dasharray="4 3"/>
    </svg><p>实心条是 P50，细线延伸到 P95，虚线是 FP16 的 P50；快慢倍数都相对 FP16 的 P50。显存条中深色是权重，浅色是运行时的其他占用。</p>`;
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
  if (id !== activeReportId || $('leaderboard').hidden) return;
  const pick = key => rep.entries.find(e => e.method_id === query.get(key))?.method_id;
  h2hA = pick('a') || rep.entries.find(e => e.is_baseline)?.method_id || rep.entries[0]?.method_id;
  h2hB = pick('b') || rep.entries.find(e => e.canonical_id === 'rtn_uniform')?.method_id;
  if (!h2hB || h2hA === h2hB) h2hB = rep.entries.find(e => e.method_id !== h2hA)?.method_id || '';
  h2hBucket = Object.hasOwn(groups,query.get('bucket')) ? query.get('bucket') : 'n10';
  kernelModelFamily = rep.entries[0]?.model_family;
  analysisReport = rep;
  renderBoard();
  drawAnalysis();
}
async function loadLeaderboardView(query, rev) {
  boardData = await api('leaderboard');
  if (rev !== routeRevision) return;
  const benchmarks = boardData.benchmarks;
  for (const el of all('#leaderboard > :not(.hero), .jump-links')) el.hidden = !benchmarks.length;
  if (!benchmarks.length) {
    $('scale').textContent = '还没有评测记录。';
    $('findings').innerHTML = '<a href="#assets">提交结果 →</a>';
    return;
  }
  const context = boardData.contexts.find(c => c.context_id === query.get('ctx') || c.model_family+'__'+c.benchmark.toLowerCase().replaceAll('-','_') === query.get('ctx'));
  const reportId = query.get('report') || context?.report_id;
  bench = benchmarks.find(b => b.benchmark_id === query.get('bench')) ||
    benchmarks.find(b => b.models.some(m => m.report_id === reportId)) || benchmarks[0];
  view = ['matrix','shift'].includes(query.get('view')) ? query.get('view') : 'table';
  model = bench.models.find(m => [m.report_id,m.model_family,m.model].includes(query.get('models')))?.report_id || '';
  const id = model || bench.models.find(m => m.report_id === reportId)?.report_id || bench.models[0].report_id;
  filterBits = query.get('bits') || '';
  filterCalib = query.get('calib') || '';
  filterMaxVramGib = Number(query.get('vram')) || null;
  filterMaxLatMs = Number(query.get('lat')) || null;
  $('filter-vram-gib').value = filterMaxVramGib ?? '';
  $('filter-lat-ms').value = filterMaxLatMs ?? '';
  sortField = Object.hasOwn(sortValues,query.get('sort')) ? query.get('sort') : '';
  sortDir = Number(query.get('dir')) === 1 ? 1 : -1;
  expanded = query.get('expanded') === '1';
  paretoAxis = Object.hasOwn(costs,query.get('axis')) ? query.get('axis') : 'peak_vram';
  renderIntro();
  activeReportId = id;
  renderBoard();
  await selectReport(id,query);
  const focus = query.get('focus');
  if (rev === routeRevision && focus) (focus === 'matrix' ? $('context-tabs') : byId(focus+'-section'))?.scrollIntoView();
}
$('leaderboard').addEventListener('click', event => {
  const target = event.target;
  const anchor = target.closest('.jump-links a');
  if (anchor?.hash.endsWith('-section')) {
    event.preventDefault();
    byId(anchor.hash.slice(1))?.scrollIntoView({behavior:'smooth'});
    return;
  }
  const row = target.closest('.clickable-row');
  if (row && !target.closest('a')) location.hash = row.querySelector('a').hash;
  const button = target.closest('button');
  if (!button) return;
  const d = button.dataset;
  let next;
  if (d.bench) {
    bench = boardData.benchmarks.find(b => b.benchmark_id === d.bench);
    model = '';
    expanded = false;
    next = bench.models[0].report_id;
  } else if ('model' in d) {
    if (button.closest('#model-pills')) model = d.model;
    next = d.model || activeReportId;
  } else if (d.view) {
    view = d.view;
    if (view === 'matrix') model = '';
  } else if ('bits' in d) filterBits = d.bits;
  else if ('calib' in d) filterCalib = d.calib;
  else if (d.limit) riskLimit = Number(d.limit);
  else if (button.id === 'perturb-toggle') expanded = !expanded;
  else if (d.field) {
    sortDir = sortField === d.field ? -sortDir : ['sr','delta'].includes(d.field) ? -1 : 1;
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
  if (next) selectReport(next).catch(e => notice(e.message));
  else {
    renderBoard();
    if (d.limit) renderIntro();
    if (button.closest('.story-section') || d.limit) drawAnalysis();
  }
});
$('h2h-a').onchange = $('h2h-b').onchange = e => {
  if ($('h2h-a').value === $('h2h-b').value) [h2hA,h2hB] = [h2hB,h2hA];
  else if (e.target.id === 'h2h-a') h2hA = e.target.value;
  else h2hB = e.target.value;
  h2hBucket = 'n10';
  drawAnalysis();
};
function updateBudgetFilter() {
  filterMaxVramGib = Number($('filter-vram-gib').value) || null;
  filterMaxLatMs = Number($('filter-lat-ms').value) || null;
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
      const major = Math.abs(d)>=6, color = major ? (d>0 ? '#e66432' : '#2874d4') : '#dcdad3';
      return `<g><title>${esc(n)} · #${ir ?? '—'} → #${rr ?? '—'}</title>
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
    <defs><linearGradient id="heat-scale"><stop stop-color="#2874d4"/><stop offset=".5" stop-color="#f2f1ed"/><stop offset="1" stop-color="#e66432"/></linearGradient></defs>
    ${names.map((n,i) => `<text x="101" y="${127+i*60}" text-anchor="end">${esc(shortLayer(n))}</text>
      <text class="ax" transform="translate(${138+i*60} 86) rotate(-45)">${esc(shortLayer(n))}</text>
      <rect x="${111+i*60}" y="${94+i*60}" width="58" height="58" rx="4" fill="none" stroke="#e6e4dd" stroke-dasharray="3 3"/>`).join('')}
    ${cells.map(({i,j,value}) => {
      const t = Math.abs(value)/(max || 1);
      return `<g transform="translate(${111+j*60} ${94+i*60})">
        <rect width="58" height="58" rx="4" fill="#f2f1ed"/>
        <rect width="58" height="58" rx="4" fill="${value<0?'#2874d4':'#e66432'}" opacity="${t}"/>
        <text x="29" y="33" text-anchor="middle" fill="${t>.6?'#fff':'#111110'}" font-weight="500">${num(value,2)}</text></g>`;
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
        ${ticks.map(t => `<text class="ax" x="${X(t)}" y="18" text-anchor="middle">${num(t)}×</text><path d="M${X(t)} 28 v${rows.length*30}" stroke="#f1f0eb"/>`).join('')}
        <text class="ttl" x="680" y="18" text-anchor="end">FP16</text><text class="ttl" x="800" y="18" text-anchor="end">量化后</text>
        <path d="M${X(1)} 28 v${rows.length*30}" stroke="#85837c" stroke-dasharray="4 3"/>
        ${rows.map((r,i) => `<g transform="translate(0 ${46+i*30})"><title>${esc(r.name)}</title>
          <text y="4">${esc(shortLayer(r.name))}</text>
          <line x1="${X(r.fp)}" x2="${X(r.q)}" stroke="#cfcdc5" stroke-width="2"/>
          <circle cx="${X(r.q)}" r="4.5" fill="#52514c"/><circle cx="${X(r.fp)}" r="4.5" fill="#fff" stroke="#111110" stroke-width="1.75"/>
          <text x="680" y="4" text-anchor="end"${r.fp>=r.q ? ' class="lab" font-weight="600"' : ''}>${num(r.fp,2)}×</text>
          <text x="800" y="4" text-anchor="end"${r.q>r.fp ? ' class="lab" font-weight="600"' : ''}>${num(r.q,2)}×</text></g>`).join('')}
        </svg></div>${high ? `<p>${esc(shortLayer(high.name))} 的 FP16 本身就达到校准最大值的 ${num(high.fp,2)}×，量化后并没有更高。</p>` : ''}`;
    }
  }
  return empty('暂无同一场景的闭环激活记录。');
}

async function loadMethodView(query, rev) {
  if (!boardData) boardData = await api('leaderboard');
  const reportId = query.get('report') || boardData.primary_report_id || boardData.reports?.[0]?.report_id;
  const tolParam = Number(query.get('tol'));
  if ([0.02, 0.05, 0.10].includes(tolParam)) riskLimit = tolParam;

  const [rep, doc] = await Promise.all([getReportDetail(reportId), getDoctor(reportId).catch(() => null)]);
  if (rev !== routeRevision) return;
  if (!rep || !rep.entries?.length) {
    $('method-detail-root').innerHTML = empty('未找到对应实验报告。');
    return;
  }

  const entries = rep.entries;
  const methodId = query.get('method') || entries.find(e => !e.is_baseline)?.method_id || entries[0].method_id;
  const entryIdx = Math.max(0, entries.findIndex(e => e.method_id === methodId));
  const entry = entries[entryIdx];
  const prevEntry = entries[(entryIdx - 1 + entries.length) % entries.length];
  const nextEntry = entries[(entryIdx + 1) % entries.length];

  const alternatives = entries.filter(e => e !== entry);
  let vsMethod = (alternatives.find(e => e.method_id === query.get('vs')) ||
    alternatives.find(e => e.is_baseline) || alternatives[0] || entry).method_id;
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
    const cmp = compareMethodsLocal(rep, vsMethod, entry.method_id);
    const manifest = rep.episodes_manifest || [];
    const outVs = rep.method_outcomes?.[vsMethod] || {};
    const outCur = rep.method_outcomes?.[entry.method_id] || {};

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
              if (b?.ok) succ++;
              if (!a || !b) return '<span class="missing-ep" title="未配对">—</span>';
              const bucket = (!a || !b) ? 'n00' : (a.ok && b.ok) ? 'n11' : (a.ok && !b.ok) ? 'n10' : (!a.ok && b.ok) ? 'n01' : 'n00';
              const sqCls = {n11: 'sq-both', n10: 'sq-lost', n01: 'sq-gain', n00: 'sq-none'}[bucket];
              const dimmed = sqFilter !== 'all' && sqFilter !== bucket ? 'dimmed' : '';
              const vids = findEpisodeVideos(rep, vsMethod, entry.method_id, ep.task_id, ep.episode_idx);
              const hasVid = Boolean(vids.videoA && vids.videoB);
              const tip = `${ep.category ? `${ep.category_label} · ` : ''}任务 ${ep.task_id} 第 ${ep.episode_idx} 局\n${ep.task_description}\n对照 (${prettyMethod(vsMethod)}): ${a?.ok ? '成功' : '失败'}${a?.steps ? ` (${a.steps}步)` : ''}\n当前 (${shortMethod(entry)}): ${b?.ok ? '成功' : '失败'}${b?.steps ? ` (${b.steps}步)` : ''}${hasVid ? '\n[含双视频录像，点击同步对看]' : ''}`;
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
    const vramMib = entry.kernel?.peak_vram_mib;
    const p95Ms = entry.kernel?.p95_ms;
    const effBits = entry.weight_bits === 16 ? 16 : (entry.weight_bits || 4) + (16 - (entry.weight_bits || 4)) * (entry.budget_bf16 || 0);

    root.innerHTML = `
      <div class="breadcrumb-bar">
        <div>
          <a href="#leaderboard?report=${encodeURIComponent(rep.report_id)}&tol=${riskLimit}">评测榜单</a>
          <span> › </span>
          <a href="#leaderboard?report=${encodeURIComponent(rep.report_id)}&tol=${riskLimit}">${esc(entry.model)} · ${esc(entry.benchmark)}</a>
          <span> › </span>
          <strong>${esc(shortMethod(entry))}</strong>
        </div>
        <div>
          <a href="#method?report=${encodeURIComponent(rep.report_id)}&method=${encodeURIComponent(prevEntry.method_id)}&tol=${riskLimit}">← ${esc(shortMethod(prevEntry))}</a>
          <span class="crumb-sep">|</span>
          <a href="#method?report=${encodeURIComponent(rep.report_id)}&method=${encodeURIComponent(nextEntry.method_id)}&tol=${riskLimit}">${esc(shortMethod(nextEntry))} →</a>
        </div>
      </div>

      <header class="detail-header">
        <div>
          <h1>${esc(shortMethod(entry))}</h1>
          <div class="tag-row">
            <span class="neutral-tag">${esc(entry.precision)}${entry.budget_bf16 ? ` · 平均 ${num(effBits)} bit` : ''}</span>
            <span class="neutral-tag">${entry.calibration_kind === 'calibrated' ? '需校准数据' : entry.calibration_kind === 'none' ? '无需校准' : '校准信息未提供'}</span>
            <span class="neutral-tag">${esc(entry.hardware)}</span>
            <button type="button" id="scroll-to-doctor" class="pill-btn">
              实现检查 <span class="gate-icon ${failed ? 'fail' : passed ? 'pass' : 'warn'}">${doctorLabel}</span>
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
        <div class="kpi-cell">
          <div class="kpi-label">成功率</div><div class="kpi-val">${pct(entry.sr)}</div>
          <div class="kpi-sub">${entry.success} / ${entry.n} 局</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">相对 FP16</div><div class="kpi-val">${entry.is_baseline || !entry.paired ? '—' : signedPp(entry.paired.delta_sr)+' pp'}</div>
          <div class="kpi-sub">${entry.is_baseline || !entry.paired ? '' : `新增成功 ${entry.paired.n01} 局`}</div>
        </div>
        <div class="kpi-cell click-ptr" id="kpi-filter-n10">
          <div class="kpi-label">退化局数</div><div class="kpi-val">${entry.is_baseline || !gate.nFpOk ? '—' : `${entry.paired.n10} / ${gate.nFpOk}`}</div>
          <div class="kpi-sub">${gate.ucb == null ? '' : '95% 上界 '+pct(gate.ucb)}</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">结论</div><div class="kpi-val">${conclusion(entry)}</div>
          <div class="kpi-sub">允许退化 ≤ ${pct(riskLimit,0)}</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">峰值显存</div><div class="kpi-val">${vramMib == null ? '未实测' : num(vramMib/1024,2)+' GiB'+shared(entry)}</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">每步延迟 P95</div><div class="kpi-val">${p95Ms == null ? '未实测' : num(p95Ms,0)+' ms'+shared(entry)}</div>
        </div>
      </section>

      ${shared(entry) ? '<p class="muted-txt">† 与同模型 RTN W4 共用 TinyGEMM 算子实测</p>' : ''}
      <section class="story-section">
        <div class="section-head">
          <div>
            <small>每局结果</small><h2>一格一局。</h2>
            <p>点击格子查看两边的回放和步数；带黑框的格子有对比录像。</p>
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
                ['n10', `退化 (${cmp?.n10 ?? 0})`],
                ['n01', `新增成功 (${cmp?.n01 ?? 0})`],
                ['n11', `都成功 (${cmp?.n11 ?? 0})`],
                ['n00', `都失败 (${cmp?.n00 ?? 0})`]
              ].map(([k, lbl]) => `<button type="button" data-sq="${k}" class="${sqFilter === k ? 'active' : ''}">${esc(lbl)}</button>`).join('')}
            </div>
          </div>
        </div>
        <div class="surface-card matrix-card">${matrixHtml}</div>
      </section>

      <!-- Layer Sensitivity & 0-100% Sticky Recipe Builder -->
      <section class="story-section" id="layer-section">
        <div class="section-head">
          <div>
            <small>逐层分析</small><h2>单层打分会选错层。</h2>
            <p>${sel ? `共扫描 ${Object.keys(sel.params || {}).length} 层。单独量化时误差最大的层，在其余层都量化后，未必最值得保留。` : '这份报告没有逐层分析数据。'}</p>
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
            <small>实现检查</small><h2>先查实现，再比算法。</h2>
            <p>检查死通道、校准样本量、模拟量化与真实算子是否一致，以及闭环激活是否超出校准范围。</p>
          </div>
        </div>
        <div class="doctor-grid">
          ${(doc?.checks || []).map(c => {
            const st = {PASS: ['✓', 'pass', '通过'], WARN: ['?', 'warn', '注意'], FAIL: ['✕', 'fail', '未通过'], SKIP: ['·', '', '未采集']}[c.status] || ['·', '', c.status];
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
        location.hash = `#replay?report=${encodeURIComponent(rep.report_id)}&sample=${encodeURIComponent(sq.dataset.sample)}&a=${encodeURIComponent(vsMethod)}&b=${encodeURIComponent(entry.method_id)}&bucket=${encodeURIComponent(sq.dataset.bucket)}`;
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
      byId('layer-workbench-host').innerHTML = `<div class="surface-card pad-card ink2-txt">
        可在服务器执行 <code>python tools/run_selector_probe.py --report ${esc(rep.report_id)}</code> 为该检查点生成全候选层双向敏感度与二阶交互扫描。
      </div>`;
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
    // Fix W4G128 misdetection: strictly match explicit weight_bits or format prefix w8/fp8/int8
    const baseBits = Number.isFinite(raw.weight_bits)
      ? raw.weight_bits
      : (/^(?:fp8|w8|int8)/i.test(String(raw.format || '')) ? 8 : 4);

    const defaultBudgetFrac = raw.budget ?? 0.05;
    const initialSet = curEntry.method_id === 'rtn_isolated_5pct' && isoSet.size ? isoSet : fineSet;
    const selected = recipeState?.selected ?? new Set(initialSet);
    let budgetPct = Math.round(defaultBudgetFrac * 1000) / 10;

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
            ${[0, 5, 10, 25, 50].map(p => `<button type="button" data-bpreset="${p}">${p}%</button>`).join('')}
            </div>
          <div class="recipe-links">
            <button class="link-btn" data-bpreset="100">100%</button>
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
    for (const box of all('#layer-check-table input[data-layer]', host)) {
      box.onchange = () => {
        if (box.checked) selected.add(box.dataset.layer);
        else selected.delete(box.dataset.layer);
        let kept = 0;
        for (const n of selected) kept += (params[n] || 0);
        slider.value = String(totalParams > 0 ? Math.min(100, Math.round((kept / totalParams) * 200) / 2) : 0);
        syncBoxesAndReadout();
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
      downloadTextFile(`${repObj.report_id}_keep_${Math.round(Number(slider.value))}pct.json`, JSON.stringify(buildRecipePayload(), null, 2) + '\n');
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
  if (query.get('focus') === 'layers') byId('layer-section').scrollIntoView();
}

/* ---------- VIEW 3: SYNCED DUAL-VIDEO EPISODE REPLAY (#replay) ---------- */
let keyNavHandler = null;

async function loadReplayView(query, rev) {
  if (!boardData) boardData = await api('leaderboard');
  const reportId = query.get('report') || boardData.primary_report_id || boardData.reports?.[0]?.report_id;
  const rep = await getReportDetail(reportId);
  if (rev !== routeRevision) return;
  const root = $('replay-root');
  if (!rep || !rep.episodes_manifest?.length) {
    root.innerHTML = empty('该报告未包含逐局样本清单。');
    return;
  }

  const entries = rep.entries || [];
  const baselineId = entries.find(e => e.is_baseline)?.method_id || entries[0].method_id;
  let mA = query.get('a') || baselineId;
  let mB = query.get('b') || entries.find(e => !e.is_baseline)?.method_id || entries[0]?.method_id;
  if (!entries.some(e => e.method_id === mA)) mA = baselineId;
  if (mA === mB || !entries.some(e => e.method_id === mB)) mB = entries.find(e => e.method_id !== mA)?.method_id;
  let bucketKey = query.get('bucket') || 'n10';
  const manifest = rep.episodes_manifest;
  let sampleId = query.get('sample') || manifest[0].sample_id;

  function renderReplay() {
    const ep = manifest.find(x => x.sample_id === sampleId) || manifest[0];
    sampleId = ep.sample_id;
    const cmp = compareMethodsLocal(rep, mA, mB);
    const navPool = (cmp?.buckets?.[bucketKey]?.some(item => item.sample_id === sampleId) ? cmp.buckets[bucketKey] : manifest);
    const curIdx = Math.max(0, navPool.findIndex(x => x.sample_id === sampleId));
    const prevEp = navPool[(curIdx - 1 + navPool.length) % navPool.length];
    const nextEp = navPool[(curIdx + 1) % navPool.length];

    const outA = rep.method_outcomes?.[mA]?.[sampleId];
    const outB = rep.method_outcomes?.[mB]?.[sampleId];
    const ea = entries.find(e => e.method_id === mA);
    const eb = entries.find(e => e.method_id === mB);
    const {videoA, videoB} = findEpisodeVideos(rep, mA, mB, ep.task_id, ep.episode_idx);
    const hasAnyVideo = Boolean(videoA || videoB);
    const maxSteps = Math.max(1,outA?.steps || 0,outB?.steps || 0);
    const timeline = [outA,outB].map((o,i) => {
      const name = i ? 'B' : 'A';
      if (o?.steps == null) return `<p>${name} 暂无步数记录</p>`;
      const label = o.ok ? `第 ${o.steps} 步完成 ✓` : o.status === 'timeout' ? `第 ${o.steps} 步超时 ✕` : `跑到第 ${o.steps} 步仍失败 ✕`;
      return `<div><b>${name}</b>${label}<svg width="100%" height="12">
        <rect width="100%" y="2" height="8" rx="4" fill="#f0efe9"/>
        <rect width="${100*o.steps/maxSteps}%" y="2" height="8" rx="4" fill="${o.ok ? '#cfe8d9' : '#e66432'}"/></svg></div>`;
    }).join('');
    let inspTab = 'summary';

    root.innerHTML = `
      <div class="breadcrumb-bar">
        <div>
          <a href="#leaderboard?report=${encodeURIComponent(rep.report_id)}&tol=${riskLimit}">评测榜单</a>
          <span> › </span>
          <a href="#method?report=${encodeURIComponent(rep.report_id)}&method=${encodeURIComponent(mB)}&tol=${riskLimit}">${esc(shortMethod(eb))}</a>
          <span> › </span>
          <strong>任务 ${ep.task_id} · 第 ${ep.episode_idx} 局</strong>
        </div>
        <div class="h2h-controls">
          <button type="button" id="rep-prev" class="ghost-btn">← 上一局 (K)</button>
          <span class="tnum muted-txt">${curIdx + 1} / ${navPool.length}</span>
          <button type="button" id="rep-next" class="ghost-btn">下一局 (J) →</button>
        </div>
      </div>

      <header class="detail-header">
        <div>
          <h1>${esc(ep.task_description)}</h1>
          <div class="tag-row">
            <span class="neutral-tag mono">${esc(ep.sample_id)}</span>
            ${ep.category ? `<span class="neutral-tag">${esc(ep.category_label)} (${esc(ep.category)})</span>` : ''}
            ${ep.init_sha ? `<span class="neutral-tag" title="${esc(ep.init_sha)}">初始状态 #${esc(ep.init_sha.slice(0,6))}</span>` : ''}
          </div>
        </div>
      </header>

      <div class="replay-switcher-row">
        <span class="ink2-txt">同一初始状态下的其他方案</span>
        ${entries.map(e => {
          const o = rep.method_outcomes?.[e.method_id]?.[sampleId];
          return `<span class="replay-chip"><i class="sq ${o?.ok ? 'sq-both' : 'sq-none'}"></i>${esc(methodName(e))}
            ${['A','B'].map(side => {
              const on = (side === 'A' ? mA : mB) === e.method_id;
              return `<button class="method-switch-pill" data-mid="${esc(e.method_id)}" data-side="${side}" aria-pressed="${on}" title="${on ? '当前为 '+side : '设为 '+side}" aria-label="${esc(methodName(e))} ${on ? '当前为 '+side : '设为 '+side}" ${o ? '' : 'disabled'}>${side}</button>`;
            }).join('')}</span>`;
        }).join('')}
      </div>

      <div class="replay-layout">
        <div class="surface-card dual-stage">
          ${hasAnyVideo ? `
            <div class="video-pair">
              <div class="video-pane">
                <div class="video-pane-head">
                  <span>A · <strong>${esc(shortMethod(ea))}</strong></span>
                  <span>${outA?.ok ? '✓ 成功' : '✕ 失败'}${outA?.steps ? ` · ${outA.steps} 步` : ''}</span>
                </div>
                ${videoA ? `<video id="vid-a" playsinline preload="metadata" src="${esc(videoA)}"></video>` : `<div class="video-missing">这一局没有录像。</div>`}
              </div>
              <div class="video-pane">
                <div class="video-pane-head">
                  <span>B · <strong>${esc(shortMethod(eb))}</strong></span>
                  <span>${outB?.ok ? '✓ 成功' : '✕ 失败'}${outB?.steps ? ` · ${outB.steps} 步` : ''}</span>
                </div>
                ${videoB ? `<video id="vid-b" playsinline preload="metadata" src="${esc(videoB)}"></video>` : `<div class="video-missing">这一局没有录像。</div>`}
              </div>
            </div>
            <div class="sync-bar">
              <button type="button" id="sync-play" class="primary-btn">▶ 同步播放</button>
              <button type="button" id="sync-step-back" class="ghost-btn" title="后退一帧">◀</button>
              <button type="button" id="sync-step-fwd" class="ghost-btn" title="前进一帧">▶</button>
              <input type="range" id="sync-scrub" min="0" max="1000" value="0" aria-label="同步播放进度">
              <span id="sync-time" class="mono ink2-txt">0.0s</span>
              <div class="seg-group" id="sync-rate">
                <button type="button" data-rate="0.5">0.5×</button>
                <button type="button" data-rate="1" class="active">1×</button>
                <button type="button" data-rate="2">2×</button>
              </div>
            </div>
          ` : `
            <div class="video-missing">
              <strong>这一局没有录像。</strong>
              ${rep.sample_videos?.length ? `<p>查看其他录像记录
                ${rep.sample_videos.map(sv => `<button class="link-btn jump-rec-sample" data-sid="${esc(`${ep.suite}:t${sv.task_id}:e${sv.episode_idx}`)}">任务 ${sv.task_id} · 第 ${sv.episode_idx} 局</button>`).join(' ')}
              </p>` : ''}
              ${!readOnly ? `<button type="button" id="replay-rerun-record" class="primary-btn">开启失败录制新建评测</button>` : ''}
            </div>
          `}
          <div class="timeline"><h3>步数</h3>${timeline}</div>
        </div>

        <aside class="surface-card pad-card">
          <div class="seg-group mb-16" id="replay-insp-tabs">
            <button type="button" data-itab="summary" class="active">单局执行对比</button>
            <button type="button" data-itab="all">同初态全方案</button>
            <button type="button" data-itab="raw">原始 JSON</button>
          </div>
          <div id="replay-insp-body"></div>
        </aside>
      </div>
    `;

    function renderInspector() {
      const body = byId('replay-insp-body');
      if (inspTab === 'raw') {
        body.innerHTML = `<pre class="raw-pre">${esc(JSON.stringify({episode: ep, [mA]: outA, [mB]: outB}, null, 2))}</pre>`;
        return;
      }
      if (inspTab === 'all') {
        body.innerHTML = `<table class="data-table">
          <thead><tr><th>方案</th><th>结果</th><th class="num">仿真步数</th></tr></thead>
          <tbody>${entries.map(e => {
            const o = rep.method_outcomes?.[e.method_id]?.[sampleId];
            return `<tr>
              <td><strong>${esc(shortMethod(e))}</strong></td>
              <td><i class="sq ${o?.ok ? 'sq-both' : 'sq-none'}"></i> ${!o ? '缺失' : o.ok ? '成功' : '失败'}</td>
              <td class="num">${o?.steps ?? '-'}</td>
            </tr>`;
          }).join('')}</tbody>
        </table>`;
        return;
      }
      body.innerHTML = `
        <div class="recipe-kv">
          <div><span>基准</span><strong>${esc(entries[0].benchmark)} · 任务 ${ep.task_id} · 第 ${ep.episode_idx} 局</strong></div>
          <div><span>A · ${esc(shortMethod(ea))}</span><strong>${!outA ? '缺失' : outA.ok ? '成功' : '失败'}${outA?.steps ? ` · ${outA.steps} 步` : ''}</strong></div>
          <div><span>B · ${esc(shortMethod(eb))}</span><strong>${!outB ? '缺失' : outB.ok ? '成功' : '失败'}${outB?.steps ? ` · ${outB.steps} 步` : ''}</strong></div>
          <div><span>配对结果</span><strong>${!outA || !outB ? '未配对' : groups['n'+Number(outA.ok)+Number(outB.ok)][0]}</strong></div>
        </div>
      `;
    }
    renderInspector();

    for (const b of all('#replay-insp-tabs button', root)) {
      b.onclick = () => {
        inspTab = b.dataset.itab;
        for (const x of all('#replay-insp-tabs button', root)) x.classList.toggle('active', x === b);
        renderInspector();
      };
    }

    for (const pill of all('.method-switch-pill', root)) {
      pill.onclick = () => {
        const mid = pill.dataset.mid;
        if (pill.dataset.side === 'A') {
          if (mid === mB) mB = mA;
          mA = mid;
        } else {
          if (mid === mA) mA = mB;
          mB = mid;
        }
        bucketKey = 'all';
        history.replaceState(null, '', replayUrl(rep,sampleId,mA,mB,bucketKey));
        renderReplay();
      };
    }

    for (const jb of all('.jump-rec-sample', root)) {
      jb.onclick = () => {
        sampleId = jb.dataset.sid;
        mA = baselineId;
        mB = entries.find(e => e.canonical_id === 'rtn_uniform')?.method_id || mB;
        goSample(sampleId);
      };
    }

    const rerunBtn = byId('replay-rerun-record');
    if (rerunBtn) {
      rerunBtn.onclick = () => openCreateDrawer({model: entries[0].model_family, method: mB, suite: entries[0].task_set, record: 'failures'});
    }

    const goSample = sid => {
      sampleId = sid;
      history.replaceState(null, '', `#replay?report=${encodeURIComponent(rep.report_id)}&sample=${encodeURIComponent(sampleId)}&a=${encodeURIComponent(mA)}&b=${encodeURIComponent(mB)}&bucket=${encodeURIComponent(bucketKey)}`);
      renderReplay();
    };
    byId('rep-prev').onclick = () => goSample(prevEp.sample_id);
    byId('rep-next').onclick = () => goSample(nextEp.sample_id);

    if (keyNavHandler) window.removeEventListener('keydown', keyNavHandler);
    keyNavHandler = e => {
      if ($('replay').hidden || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.key === 'j' || e.key === 'J') goSample(nextEp.sample_id);
      if (e.key === 'k' || e.key === 'K') goSample(prevEp.sample_id);
    };
    window.addEventListener('keydown', keyNavHandler);

    // Dual-video sync controller
    if (hasAnyVideo) {
      const va = byId('vid-a'), vb = byId('vid-b');
      const vids = [va, vb].filter(Boolean);
      const playBtn = byId('sync-play');
      const scrub = byId('sync-scrub');
      const timeOut = byId('sync-time');
      let maxDur = 1;

      const updateMeta = () => {
        maxDur = Math.max(...vids.map(v => Number.isFinite(v.duration) ? v.duration : 0), 1);
      };
      vids.forEach(v => v.addEventListener('loadedmetadata', updateMeta));

      playBtn.onclick = async () => {
        const paused = vids.every(v => v.paused);
        if (paused) {
          if (vids.every(v => v.hidden || v.currentTime >= (v.duration || maxDur) - 0.05)) {
            vids.forEach(v => { v.currentTime = 0; });
          }
          await Promise.all(vids.map(v => v.play().catch(() => {})));
          playBtn.textContent = '❚❚ 暂停';
        } else {
          vids.forEach(v => v.pause());
          playBtn.textContent = '▶ 同步播放';
        }
      };

      for (const v of vids) {
        v.addEventListener('error', () => {
          v.hidden = true;
          v.insertAdjacentHTML('afterend','<div class="video-missing">录像文件不可用，请查看下方步数。</div>');
          if (vids.every(video => video.hidden)) playBtn.closest('.sync-bar').hidden = true;
        });
      }
      for (const master of vids) {
      master.addEventListener('timeupdate', () => {
        updateMeta();
        if (master !== vids.find(v => !v.hidden && !v.ended)) return;
        const t = master.currentTime;
        if (vb && va && !vb.paused && Math.abs(vb.currentTime - Math.min(t, vb.duration || t)) > 0.14) {
          vb.currentTime = Math.min(t, vb.duration || t);
        }
        scrub.value = String(Math.min(1000, Math.round((t / maxDur) * 1000)));
        timeOut.textContent = `${num(t, 1)}s / ${num(maxDur, 1)}s`;
      });
      master.addEventListener('ended', () => {
        if (vids.every(v => v.ended || v.hidden)) playBtn.textContent = '▶ 重新播放';
      });
      }

      scrub.oninput = () => {
        updateMeta();
        const t = (Number(scrub.value) / 1000) * maxDur;
        vids.forEach(v => { v.currentTime = Math.min(t, v.duration || t); });
        timeOut.textContent = `${num(t, 1)}s / ${num(maxDur, 1)}s`;
      };

      const stepFrame = delta => {
        vids.forEach(v => {
          v.pause();
          v.currentTime = Math.max(0, Math.min(v.duration || maxDur, v.currentTime + delta));
        });
        playBtn.textContent = '▶ 同步播放';
      };
      byId('sync-step-back').onclick = () => stepFrame(-0.05);
      byId('sync-step-fwd').onclick = () => stepFrame(0.05);

      for (const rb of all('#sync-rate button', root)) {
        rb.onclick = () => {
          const rate = Number(rb.dataset.rate);
          vids.forEach(v => { v.playbackRate = rate; });
          for (const x of all('#sync-rate button', root)) x.classList.toggle('active', x === rb);
        };
      }
    }
  }

  renderReplay();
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
const createSubmit = $('create-submit'); // Fixed P0 bug: explicit ID, never collides with #select-fit-gpus!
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
    // P0 safety fix: never auto-select a GPU whose memory failed to read!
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
      const checked = locked || (want && list.includes(want) ? val === want : idx === 0);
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
  // Auto-check only verified-fit GPUs on open (or first GPU if memory monitor unavailable in CPU test fixtures)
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
  populateCreateDrawer(prefill).catch(err => notice(err.message));
}

function closeCreateDrawer() {
  $('create-backdrop').hidden = true;
  $('create').hidden = true;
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
  for (const video of all('#replay video')) video.pause();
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
