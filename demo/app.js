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
  fp16: 'FP16 基线',
  bf16: 'BF16 基线',
  fp_fp: 'FP16 基线',
  rtn: 'Uniform RTN',
  rtn_uniform: 'Uniform RTN',
  rtn_mixed: 'RTN · 混合精度配方',
  rtn_fine_5pct: 'RTN · 跨层交互 5%',
  rtn_isolated_5pct: 'RTN · 单层敏感度 5%',
  gptq: 'GPTQ',
  gptq_512: 'GPTQ',
  awq: 'AWQ',
  awq_512: 'AWQ',
  fp8: 'FP8 E4M3',
  smoothquant: 'SmoothQuant',
  smoothquant_guarded_512: 'SmoothQuant',
  smoothquant_fine_5pct: 'SmoothQuant · 交互 5%',
  rtn_tinygemm: 'RTN W4 · TinyGEMM 打包核',
  rtn_triton: 'RTN W4 · Triton 融合核',
  smoothquant_int8: 'SmoothQuant · INT8 算子核',
  fp8_e4m3fn: 'FP8 · E4M3FN 算子核'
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
  if (fallback && fallback !== id && !fallback.includes('_')) return fallback;
  if (!id) return '-';
  return METHOD_NAMES[id] || fallback || id.replaceAll('_', ' ');
}

function shortMethod(row) {
  return row?.short_label || METHOD_NAMES[row?.method_id] || prettyMethod(row?.method_id, row?.method_label);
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

/* ---------- Statistical & Pairing Helpers ---------- */
function binomCdf(k, n, p) {
  if (p <= 0) return 1;
  if (p >= 1) return k >= n ? 1 : 0;
  const lp = Math.log(p), lq = Math.log(1 - p);
  const logFact = m => {
    let s = 0;
    for (let i = 2; i <= m; i++) s += Math.log(i);
    return s;
  };
  const ln = logFact(n);
  let total = 0;
  for (let i = 0; i <= k; i++) {
    total += Math.exp(ln - logFact(i) - logFact(n - i) + i * lp + (n - i) * lq);
  }
  return Math.min(1, total);
}

function clopperPearsonUcb95(k, n) {
  if (!(n > 0)) return null;
  if (k >= n) return 1;
  if (k <= 0) return 1 - Math.pow(0.05, 1 / n);
  let lo = k / n, hi = 1;
  for (let i = 0; i < 50; i++) {
    const mid = 0.5 * (lo + hi);
    if (binomCdf(k, n, mid) > 0.05) lo = mid;
    else hi = mid;
  }
  return hi;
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
  const half = 1.959964 * Math.sqrt(v);
  return [Math.max(-1, delta - half), Math.min(1, delta + half)];
}

function evaluateGate(row, limit) {
  if (row.is_baseline) return {status: 'baseline', label: '基线', icon: '·', tone: '', tip: '原版全精度对照基线'};
  const p = row.paired;
  if (!p || row.provenance?.validation_status === 'INVALID' || p.gate?.status === 'invalid') {
    return {status: 'invalid', label: '未配对', icon: '!', tone: 'warn', tip: '缺少有效的同初态逐局配对记录'};
  }
  const key = Number(limit).toFixed(2);
  const pre = p.gates_by_limit?.[key];
  const nFpOk = pre?.n_fp_ok ?? ((p.n11 || 0) + (p.n10 || 0));
  const n10 = p.n10 ?? 0;
  const crr = nFpOk > 0 ? n10 / nFpOk : null;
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
      tip: `原任务退化 ${n10}/${nFpOk} (${pct(crr, 1)})，95% 单侧上界 ${pct(ucb, 1)} ≤ ${limPct}%`
    };
  }
  if (status === 'fail') {
    return {
      status, crr, ucb, nFpOk,
      label: '超限', icon: '✕', tone: 'fail',
      tip: `原任务退化 ${n10}/${nFpOk} (${pct(crr, 1)})，超出 ${limPct}% 容忍门限`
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
let activeContextId = '';
let activeReportId = '';
let riskLimit = 0.05;
let filterBits = '';
let filterCalib = '';
let filterMaxVramGib = null;
let filterMaxLatMs = null;
let showCi = false;
let sortField = 'sr';
let sortDir = -1;

let h2hA = 'fp16';
let h2hB = '';
let h2hBucket = 'n10';
let paretoAxis = 'peak_vram';
let fragilitySort = 'drop';
let kernelModelFamily = '';

let integrateMode = 'checkpoint';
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

  if (manifest.length && outA && outB) {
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
  if (readOnly) {
    pill.innerHTML = '<span class="status-dot readonly-dot"></span>只读快照';
    pop.innerHTML = '<p class="pop-note">离线快照模式不轮询实时显卡；在服务器运行 <code>embodiq web</code> 后可实时监控多卡显存并并行跑分。</p>';
    return;
  }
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

/* ---------- URL State Sync ---------- */
function syncLeaderboardUrl() {
  const p = new URLSearchParams();
  if (activeContextId) p.set('ctx', activeContextId);
  if (riskLimit !== 0.05) p.set('tol', String(riskLimit));
  if (filterBits) p.set('bits', filterBits);
  if (filterCalib) p.set('calib', filterCalib);
  if (h2hA && h2hA !== 'fp16') p.set('a', h2hA);
  if (h2hB) p.set('b', h2hB);
  if (paretoAxis !== 'peak_vram') p.set('axis', paretoAxis);
  const qs = p.toString();
  history.replaceState(null, '', '#leaderboard' + (qs ? '?' + qs : ''));
}

/* ---------- VIEW 1: LEADERBOARD & EDITORIAL SECTIONS ---------- */
function buildContexts(board) {
  if (board.contexts?.length) return board.contexts;
  const primary = (board.reports || []).filter(r => r.is_primary !== false);
  return primary.map(r => ({
    context_id: `${r.model_family}__${r.benchmark.toLowerCase().replaceAll('-', '_')}`,
    report_id: r.report_id,
    model: r.model,
    model_family: r.model_family,
    benchmark: r.benchmark,
    task_set: r.task_set,
    n: r.max_n,
    fp_ok: r.fp_ok ?? r.max_n,
    n_methods: r.n_entries,
    group_by: r.benchmark.toLowerCase().includes('plus') ? 'perturbation' : 'task',
    subtitle: r.benchmark.toLowerCase().includes('plus') ? '6 类扰动 × 12 局' : `${r.max_n} 局同初态配对`,
    preview_5pct: (r.fp_ok ?? r.max_n) < 59,
    hardware: r.hardware,
    hardware_tier: r.hardware_tier,
    seed: r.seed,
    date: r.date
  }));
}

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

function pairedMicroBarHtml(row) {
  const p = row.paired;
  if (!p || row.is_baseline) return '<span class="muted-txt">基线参照</span>';
  const total = Math.max(1, (p.n11 || 0) + (p.n10 || 0) + (p.n01 || 0) + (p.n00 || 0));
  const segs = [
    [p.n11 || 0, '#1baf7a'],
    [p.n10 || 0, '#e66432'],
    [p.n01 || 0, '#2874d4'],
    [p.n00 || 0, '#d4d2ca']
  ].filter(([c]) => c > 0);
  let x = 0;
  const gap = segs.length > 1 ? 1 : 0;
  const avail = 68 - gap * (segs.length - 1);
  const rects = segs.map(([c, col], idx) => {
    const w = Math.max(1.5, (c / total) * avail);
    const rx = x;
    x += w + (idx < segs.length - 1 ? gap : 0);
    return `<rect x="${rx.toFixed(1)}" y="0" width="${w.toFixed(1)}" height="7" fill="${col}"/>`;
  }).join('');
  const fpOk = (p.n11 || 0) + (p.n10 || 0);
  return `<span class="micro-pair" title="同成 ${p.n11} · 退化 ${p.n10} · 新增 ${p.n01} · 同败 ${p.n00}">
    <svg class="micro-svg" viewBox="0 0 68 7" aria-hidden="true">${rects}</svg>
    <span class="tnum">${p.n10} / ${fpOk}</span>
  </span>`;
}

function renderContextTabs(contexts) {
  $('context-tabs').innerHTML = contexts.map(c => {
    const active = c.context_id === activeContextId;
    const minNeed = minZeroEpisodes(riskLimit);
    const shortSample = (c.fp_ok || c.n) < minNeed;
    return `<button type="button" role="tab" class="ctx-tab" aria-selected="${active}" data-ctx="${esc(c.context_id)}">
      <div class="ctx-top">
        <span class="ctx-title">${esc(c.model)} · ${esc(c.benchmark)}</span>
        ${shortSample ? `<span class="neutral-tag" title="当前 FP16 成功 ${c.fp_ok} 局，低于 ≤${Math.round(riskLimit * 100)}% 门控零退化所需的 ${minNeed} 局统计下限">样本 n=${c.n}</span>` : `<span class="neutral-tag">${c.n_methods} 种配置</span>`}
      </div>
      <div class="ctx-meta">${esc(c.subtitle)} · ${c.n_methods} 种精度方案同台配对</div>
    </button>`;
  }).join('');

  for (const btn of all('#context-tabs .ctx-tab')) {
    btn.onclick = async () => {
      activeContextId = btn.dataset.ctx;
      const ctx = contexts.find(x => x.context_id === activeContextId);
      activeReportId = ctx.report_id;
      h2hA = 'fp16';
      h2hB = '';
      kernelModelFamily = ctx.model_family;
      syncLeaderboardUrl();
      await renderActiveContext();
    };
  }
}

function renderProtocolBar(ctx, rep) {
  const raw = rep?.raw || {};
  const entries = rep?.entries || [];
  const base = entries.find(e => e.is_baseline);
  const tier = TIER_LABELS[ctx.hardware_tier] || ctx.hardware_tier || '';
  const sel = rep?.attached_selector;
  const scopeCount = sel?.candidate_layers || (sel?.params ? Object.keys(sel.params).length : null);
  $('context-protocol').innerHTML = `
    <div class="protocol-facts">
      <span>同初态逐局校验 <b>通过 (${ctx.n} 局)</b></span>
      ${base ? `<span>FP16 成功基数 <b>${base.success} / ${base.n} 局</b></span>` : ''}
      ${raw.seed != null ? `<span>随机种子 <b>seed=${esc(raw.seed)}</b></span>` : ''}
      ${scopeCount ? `<span>候选量化线性层 <b>${scopeCount} 层</b></span>` : ''}
      ${ctx.hardware ? `<span>实测硬件 <b>${esc(ctx.hardware)}</b>${tier ? ` (${esc(tier)})` : ''}</span>` : ''}
    </div>
    <span>更新于 ${esc(ctx.date || '-')}</span>
  `;
}

function renderLeaderboardTable(rep) {
  const allRows = (rep?.entries || []).filter(rowMatchesFilters);
  const baseline = allRows.find(r => r.is_baseline);
  const variants = allRows.filter(r => !r.is_baseline);

  const getter = {
    sr: r => r.sr ?? -1,
    delta: r => r.paired?.delta_sr ?? -99,
    lost: r => r.paired?.n10 ?? 9999,
    vram: r => r.kernel?.peak_vram_mib ?? 1e9,
    p95: r => r.kernel?.p95_ms ?? 1e9
  }[sortField] || (r => r.sr ?? -1);

  variants.sort((a, b) => {
    const va = getter(a), vb = getter(b);
    if (va !== vb) return sortDir * (va - vb);
    return (a.paired?.n10 ?? 999) - (b.paired?.n10 ?? 999);
  });

  const ordered = [...(baseline ? [baseline] : []), ...variants];
  const cols = [
    {key: null, label: '#', cls: 'rank-cell'},
    {key: null, label: '量化方案', cls: ''},
    {key: 'sr', label: '成功率', cls: 'num'},
    {key: 'delta', label: '相对 FP16 (pp)', cls: 'num'},
    {key: 'lost', label: '原任务退化 (配对构成)', cls: ''},
    {key: null, label: `退化门控 (≤${Math.round(riskLimit * 100)}%)`, cls: ''},
    {key: 'vram', label: '核峰值显存', cls: 'num'},
    {key: 'p95', label: '单步核 P95', cls: 'num'},
    {key: null, label: '操作', cls: 'num'}
  ];

  $('scores').tHead.innerHTML = `<tr>${cols.map(c => {
    if (!c.key) return `<th class="${c.cls}">${esc(c.label)}</th>`;
    const active = sortField === c.key;
    const arrow = active ? (sortDir < 0 ? '↓' : '↑') : '';
    return `<th class="${c.cls}"><button type="button" data-sort="${c.key}">${esc(c.label)}${arrow ? ` <span>${arrow}</span>` : ''}</button></th>`;
  }).join('')}</tr>`;

  let rank = 0;
  $('scores').tBodies[0].innerHTML = ordered.map(r => {
    const isBase = r.is_baseline;
    if (!isBase) rank++;
    const gate = evaluateGate(r, riskLimit);
    const vramMib = r.kernel?.peak_vram_mib;
    const p95Ms = r.kernel?.p95_ms;
    const isRefKernel = r.kernel_match === 'reference';
    const ciHtml = showCi && r.ci95 ? `<span class="ci-sub">${pct(r.ci95[0], 1)} ~ ${pct(r.ci95[1], 1)}</span>` : '';
    const dCi = r.paired?.delta_ci95;
    const sigStar = (!isBase && dCi && (dCi[0] > 0 || dCi[1] < 0)) ? '*' : '';
    const dCiHtml = (!isBase && showCi && dCi) ? `<span class="ci-sub">${signedPp(dCi[0], 1)} ~ ${signedPp(dCi[1], 1)}</span>` : '';

    return `<tr class="clickable-row ${isBase ? 'baseline-row' : ''}" data-method="${esc(r.method_id)}">
      <td class="rank-cell">${isBase ? '基线' : rank}</td>
      <td>
        <div class="method-cell">
          <span class="method-name">${esc(shortMethod(r))}</span>
          <span class="neutral-tag">${esc(r.precision)}</span>
        </div>
      </td>
      <td class="num"><strong>${pct(r.sr, 1)}</strong>${ciHtml}</td>
      <td class="num">${isBase ? '-' : `${signedPp(r.paired?.delta_sr, 1)}${sigStar}${dCiHtml}`}</td>
      <td class="pair-jump" data-pair-b="${esc(r.method_id)}">${pairedMicroBarHtml(r)}</td>
      <td title="${esc(gate.tip)}">
        ${isBase ? '<span class="muted-txt">参照基准</span>' : `<span class="gate-status"><span class="gate-icon ${gate.tone}">${gate.icon}</span>${esc(gate.label)}</span>`}
      </td>
      <td class="num" title="${isRefKernel ? '共享同架构 W4 TinyGEMM 算子参考实测' : '该精度独立算子实测'}">
        ${vramMib != null ? `${num(vramMib / 1024, 2)} GiB${isRefKernel ? '<span class="ref-mark" title="W4 算子参考值">参</span>' : ''}` : '<span class="muted-txt">未实测</span>'}
      </td>
      <td class="num">
        ${p95Ms != null ? `${num(p95Ms, 0)} ms${isRefKernel ? '<span class="ref-mark" title="W4 算子参考值">参</span>' : ''}` : '<span class="muted-txt">未实测</span>'}
      </td>
      <td class="num">
        <button type="button" class="watch-pill" data-inspect="${esc(r.method_id)}">${isBase ? '矩阵' : '▶ 诊断'}</button>
      </td>
    </tr>`;
  }).join('') || `<tr><td colspan="9">${empty('当前筛选或预算条件下无匹配方案，请放宽筛选条件。')}</td></tr>`;

  $('count').textContent = `共展示 ${ordered.length} 种精度配置（样本 n=${rep?.entries?.[0]?.n ?? 0}）`;

  for (const btn of all('#scores thead button[data-sort]')) {
    btn.onclick = () => {
      const k = btn.dataset.sort;
      if (sortField === k) sortDir = -sortDir;
      else {
        sortField = k;
        sortDir = (k === 'vram' || k === 'p95' || k === 'lost') ? 1 : -1;
      }
      renderLeaderboardTable(rep);
    };
  }

  for (const tr of all('#scores tbody tr[data-method]')) {
    tr.onclick = e => {
      const pairCell = e.target.closest('[data-pair-b]');
      const mid = tr.dataset.method;
      if (pairCell && mid !== 'fp16') {
        h2hA = 'fp16';
        h2hB = mid;
        h2hBucket = 'n10';
        renderHeadToHead(rep);
        renderFragilityDotPlot(rep);
        $('h2h-section').scrollIntoView({behavior: 'smooth', block: 'start'});
        return;
      }
      location.hash = `#method?report=${encodeURIComponent(rep.report_id)}&method=${encodeURIComponent(mid)}&tol=${riskLimit}`;
    };
  }
}

/* ---------- Section A: Head-to-Head ---------- */
function renderHeadToHead(rep) {
  const entries = rep?.entries || [];
  if (entries.length < 2) {
    $('h2h-card').innerHTML = empty('当前报告不足 2 个方案，无法进行逐局对照。');
    return;
  }
  const ids = entries.map(e => e.method_id);
  if (!ids.includes(h2hA)) h2hA = entries.find(e => e.is_baseline)?.method_id || ids[0];
  if (!ids.includes(h2hB) || h2hB === h2hA) {
    h2hB = ids.includes('rtn_uniform') && h2hA !== 'rtn_uniform'
      ? 'rtn_uniform'
      : (ids.find(x => x !== h2hA) || ids[0]);
  }

  $('h2h-a').innerHTML = entries.map(e => `<option value="${esc(e.method_id)}" ${e.method_id === h2hA ? 'selected' : ''}>${esc(shortMethod(e))}</option>`).join('');
  $('h2h-b').innerHTML = entries.map(e => `<option value="${esc(e.method_id)}" ${e.method_id === h2hB ? 'selected' : ''}>${esc(shortMethod(e))}</option>`).join('');

  // Dynamic quick preset pairs
  const presets = [];
  if (ids.includes('fp16') && ids.includes('rtn_uniform')) presets.push(['fp16', 'rtn_uniform', 'FP16 vs Uniform RTN']);
  if (ids.includes('fp16') && ids.includes('rtn_fine_5pct')) presets.push(['fp16', 'rtn_fine_5pct', 'FP16 vs 跨层交互 5%']);
  if (ids.includes('rtn_isolated_5pct') && ids.includes('rtn_fine_5pct')) presets.push(['rtn_isolated_5pct', 'rtn_fine_5pct', '单层敏感度 5% vs 跨层交互 5%']);
  if (ids.includes('gptq_512') && ids.includes('awq_512')) presets.push(['gptq_512', 'awq_512', 'GPTQ vs AWQ']);
  if (ids.includes('fp16') && ids.includes('fp8')) presets.push(['fp16', 'fp8', 'FP16 vs FP8 E4M3']);

  $('h2h-presets').innerHTML = presets.map(([pa, pb, label]) =>
    `<button type="button" class="quick-chip ${h2hA === pa && h2hB === pb ? 'active' : ''}" data-pa="${pa}" data-pb="${pb}">${esc(label)}</button>`
  ).join('');
  for (const chip of all('#h2h-presets .quick-chip')) {
    chip.onclick = () => {
      h2hA = chip.dataset.pa;
      h2hB = chip.dataset.pb;
      h2hBucket = 'n10';
      syncLeaderboardUrl();
      renderHeadToHead(rep);
      renderFragilityDotPlot(rep);
    };
  }

  const cmp = compareMethodsLocal(rep, h2hA, h2hB);
  if (!cmp) {
    $('h2h-card').innerHTML = empty('所选两组方案缺少逐局日志，无法反推任意方案间的逐局交集。');
    return;
  }

  const aIsBase = Boolean(cmp.ea?.is_baseline);
  const lostTitle = aIsBase ? '原任务退化 n10' : `仅 ${shortMethod(cmp.ea)} 成功`;
  const gainTitle = aIsBase ? '翻转新增 n01' : `仅 ${shortMethod(cmp.eb)} 成功`;

  // If current bucket is empty and another divergence bucket has items, keep user choice only if clicked
  if (!['n10', 'n01', 'n11', 'n00'].includes(h2hBucket)) h2hBucket = 'n10';

  const total = Math.max(1, cmp.n);
  const segDefs = [
    {k: 'n11', c: cmp.n11, col: '#1baf7a'},
    {k: 'n10', c: cmp.n10, col: '#e66432'},
    {k: 'n01', c: cmp.n01, col: '#2874d4'},
    {k: 'n00', c: cmp.n00, col: '#d4d2ca'}
  ].filter(s => s.c > 0);

  const barW = 860;
  const barGap = segDefs.length > 1 ? 3 : 0;
  const availBarW = barW - barGap * (segDefs.length - 1);
  let curX = 0;
  const svgSegs = segDefs.map((s, idx) => {
    const w = Math.max(3, (s.c / total) * availBarW);
    const rx = curX;
    curX += w + (idx < segDefs.length - 1 ? barGap : 0);
    return `<rect x="${rx.toFixed(1)}" y="18" width="${w.toFixed(1)}" height="14" rx="3.5" fill="${s.col}"/>`;
  }).join('');

  let tolSvg = '';
  if (aIsBase && cmp.aOk > 0) {
    const allowedLost = riskLimit * cmp.aOk;
    const tx = Math.min(barW - 4, Math.max(4, ((cmp.n11 + allowedLost) / total) * barW));
    const anchor = tx > barW - 120 ? 'end' : tx < 120 ? 'start' : 'middle';
    tolSvg = `
      <line x1="${tx.toFixed(1)}" y1="13" x2="${tx.toFixed(1)}" y2="37" stroke="#111110" stroke-width="2"/>
      <text x="${tx.toFixed(1)}" y="10" text-anchor="${anchor}" font-size="12" font-weight="500" fill="#111110">≤${Math.round(riskLimit * 100)}% 容忍线 (${num(allowedLost, 1)} 局)</text>
    `;
  }

  const bucketMeta = [
    {
      k: 'n11', sq: 'sq-both', title: '双方同成 n11', count: cmp.n11,
      sub: `占全部样本 ${pct(cmp.n11 / total, 1)}`
    },
    {
      k: 'n10', sq: 'sq-lost', title: lostTitle, count: cmp.n10,
      sub: cmp.aOk > 0 ? `占 ${shortMethod(cmp.ea)} 成功局 ${pct(cmp.n10 / cmp.aOk, 1)}` : '0.0%'
    },
    {
      k: 'n01', sq: 'sq-gain', title: gainTitle, count: cmp.n01,
      sub: `占全部样本 ${pct(cmp.n01 / total, 1)}`
    },
    {
      k: 'n00', sq: 'sq-none', title: '双方同败 n00', count: cmp.n00,
      sub: `占全部样本 ${pct(cmp.n00 / total, 1)}`
    }
  ];

  const items = cmp.buckets[h2hBucket] || [];
  const grouped = new Map();
  for (const ep of items) {
    const gKey = ep.category ? ep.category : `task_${ep.task_id}`;
    const gTitle = ep.category
      ? `${ep.category_label || ep.category} (${ep.category})`
      : `任务 ${ep.task_id} · ${ep.task_description}`;
    if (!grouped.has(gKey)) grouped.set(gKey, {title: gTitle, list: []});
    grouped.get(gKey).list.push(ep);
  }
  const sortedGroups = [...grouped.values()].sort((a, b) => b.list.length - a.list.length);

  const outA = rep.method_outcomes?.[h2hA] || {};
  const outB = rep.method_outcomes?.[h2hB] || {};

  const episodesHtml = !cmp.exact
    ? '<p class="empty">该外部报告仅含汇总配对表，未附带单局明细文件。</p>'
    : !sortedGroups.length
      ? `<p class="empty">当前分桶（${esc(bucketMeta.find(b => b.k === h2hBucket)?.title)}）共有 0 局。</p>`
      : sortedGroups.map(g => `<div class="ep-group">
          <div class="ep-group-head">
            <strong>${esc(g.title)}</strong>
            <span>${g.list.length} 局</span>
          </div>
          <div class="ep-chips">
            ${g.list.slice(0, 24).map(ep => {
              const aOk = outA[ep.sample_id]?.ok;
              const bOk = outB[ep.sample_id]?.ok;
              const vids = findEpisodeVideos(rep, h2hA, h2hB, ep.task_id, ep.episode_idx);
              const hasVid = Boolean(vids.videoA || vids.videoB);
              return `<button type="button" class="ep-pill" data-sample="${esc(ep.sample_id)}">
                <span class="mono">T${ep.task_id}·E${ep.episode_idx}</span>
                <span>A <i class="sq ${aOk ? 'sq-both' : 'sq-none'}"></i></span>
                <span>B <i class="sq ${bOk ? 'sq-both' : 'sq-none'}"></i></span>
                ${hasVid ? '<span class="vid-tag">▶ 双视频</span>' : '<span>查看</span>'}
              </button>`;
            }).join('')}
          </div>
        </div>`).join('');

  $('h2h-card').innerHTML = `
    <div class="h2h-bar-wrap">
      <svg class="h2h-svg" viewBox="0 0 ${barW} 40" role="img" aria-label="同初态四桶配对构成比例">
        ${svgSegs}
        ${tolSvg}
      </svg>
    </div>
    <div class="bucket-grid">
      ${bucketMeta.map(b => `<button type="button" class="bucket-tab ${h2hBucket === b.k ? 'active' : ''}" data-bucket="${b.k}">
        <span class="bucket-title"><i class="sq ${b.sq}"></i>${esc(b.title)}</span>
        <span class="bucket-count">${b.count}</span>
        <span class="bucket-sub">${esc(b.sub)}</span>
      </button>`).join('')}
    </div>
    <div class="h2h-stats-line">
      <span>净成功率差 ΔSR (${esc(shortMethod(cmp.eb))} - ${esc(shortMethod(cmp.ea))}) = <strong class="tnum">${signedPp(cmp.deltaSr, 2)} pp</strong>${cmp.deltaCi95 ? ` [95% CI ${signedPp(cmp.deltaCi95[0], 1)}, ${signedPp(cmp.deltaCi95[1], 1)}]` : ''} · 双侧精确 McNemar <span class="tnum">p = ${num(cmp.pValue, 4)}</span></span>
      <span>配对校验：${cmp.n} / ${rep.episodes_manifest?.length || cmp.n} 局同初态对齐</span>
    </div>
    <div class="h2h-episodes">${episodesHtml}</div>
  `;

  for (const b of all('#h2h-card .bucket-tab')) {
    b.onclick = () => {
      h2hBucket = b.dataset.bucket;
      renderHeadToHead(rep);
    };
  }
  for (const epBtn of all('#h2h-card .ep-pill')) {
    epBtn.onclick = () => {
      location.hash = `#replay?report=${encodeURIComponent(rep.report_id)}&sample=${encodeURIComponent(epBtn.dataset.sample)}&a=${encodeURIComponent(h2hA)}&b=${encodeURIComponent(h2hB)}&bucket=${encodeURIComponent(h2hBucket)}`;
    };
  }
}

$('h2h-a').onchange = async () => {
  h2hA = $('h2h-a').value;
  if (h2hB === h2hA) {
    const rep = await getReportDetail(activeReportId);
    h2hB = rep.entries.find(e => e.method_id !== h2hA)?.method_id || h2hA;
  }
  syncLeaderboardUrl();
  const rep = await getReportDetail(activeReportId);
  renderHeadToHead(rep);
  renderFragilityDotPlot(rep);
};

$('h2h-b').onchange = async () => {
  h2hB = $('h2h-b').value;
  if (h2hA === h2hB) {
    const rep = await getReportDetail(activeReportId);
    h2hA = rep.entries.find(e => e.method_id !== h2hB)?.method_id || h2hB;
  }
  syncLeaderboardUrl();
  const rep = await getReportDetail(activeReportId);
  renderHeadToHead(rep);
  renderFragilityDotPlot(rep);
};

$('h2h-swap').onclick = async () => {
  [h2hA, h2hB] = [h2hB, h2hA];
  syncLeaderboardUrl();
  const rep = await getReportDetail(activeReportId);
  renderHeadToHead(rep);
  renderFragilityDotPlot(rep);
};

/* ---------- Section B: Gate-Aware Deployable Cost Pareto (Single-Source SVG) ---------- */
function renderCostPareto(rep) {
  const entries = rep?.entries || [];
  const axisSpecs = {
    peak_vram: {
      label: '核实测峰值显存 (GiB)',
      unit: 'GiB',
      digits: 2,
      get: r => r.kernel?.peak_vram_mib != null ? r.kernel.peak_vram_mib / 1024 : null
    },
    kernel_p95: {
      label: '单步核耗时 P95 (ms)',
      unit: 'ms',
      digits: 0,
      get: r => r.kernel?.p95_ms ?? null
    },
    weights: {
      label: '静态权重体积 (GiB)',
      unit: 'GiB',
      digits: 2,
      get: r => (r.weights_mib ?? r.kernel?.weights_mib) != null ? (r.weights_mib ?? r.kernel?.weights_mib) / 1024 : null
    },
    query_p50: {
      label: '闭环步均查询耗时 P50 (ms)',
      unit: 'ms',
      digits: 1,
      get: r => r.query_p50_ms ?? null
    }
  };
  const spec = axisSpecs[paretoAxis] || axisSpecs.peak_vram;
  const measured = [];
  const unmeasured = [];
  for (const r of entries) {
    const x = spec.get(r);
    if (Number.isFinite(x) && Number.isFinite(r.sr)) measured.push({row: r, x, y: r.sr, gate: evaluateGate(r, riskLimit)});
    else unmeasured.push(shortMethod(r));
  }

  const tray = $('pareto-unmeasured');
  if (unmeasured.length) {
    tray.hidden = false;
    tray.textContent = `当前坐标轴未实测（不跨物理量回退补数）：${unmeasured.join('、')}`;
  } else {
    tray.hidden = true;
  }

  if (!measured.length) {
    $('pareto-svg-host').innerHTML = empty('当前指标暂无同口径实测数据。');
    return;
  }

  const W = 940, H = 330, padL = 58, padR = 130, padT = 26, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xs = measured.map(p => p.x), ys = measured.map(p => p.y);
  let minX = Math.min(...xs), maxX = Math.max(...xs);
  if (maxX - minX < 1e-6) { minX *= 0.85; maxX *= 1.15 || 1; }
  else { const dx = (maxX - minX) * 0.12; minX = Math.max(0, minX - dx); maxX += dx; }

  let minY = Math.max(0, Math.floor((Math.min(...ys) - 0.06) * 20) / 20);
  let maxY = Math.min(1.0, Math.ceil((Math.max(...ys) + 0.04) * 20) / 20);
  if (maxY - minY < 0.15) minY = Math.max(0, maxY - 0.2);

  const sx = v => padL + ((v - minX) / (maxX - minX || 1)) * plotW;
  const sy = v => padT + (1 - (v - minY) / (maxY - minY || 1)) * plotH;

  // Stepped Gate-Aware Pareto Frontier (lower cost X, higher SR Y) among gate-passing + baseline
  const eligible = measured
    .filter(p => p.row.is_baseline || p.gate.status === 'pass')
    .sort((a, b) => a.x - b.x || b.y - a.y);
  const frontier = [];
  let bestY = -1;
  for (const p of eligible) {
    if (p.y > bestY + 1e-6) {
      frontier.push(p);
      bestY = p.y;
    }
  }
  let frontierPath = '';
  if (frontier.length >= 2) {
    const cmds = [`M ${sx(frontier[0].x).toFixed(1)} ${sy(frontier[0].y).toFixed(1)}`];
    for (let i = 1; i < frontier.length; i++) {
      const prev = frontier[i - 1], cur = frontier[i];
      cmds.push(`L ${sx(cur.x).toFixed(1)} ${sy(prev.y).toFixed(1)}`);
      cmds.push(`L ${sx(cur.x).toFixed(1)} ${sy(cur.y).toFixed(1)}`);
    }
    frontierPath = `<path d="${cmds.join(' ')}" fill="none" stroke="#111110" stroke-width="2" />`;
  }

  const basePt = measured.find(p => p.row.is_baseline);
  const baseLine = basePt
    ? `<line x1="${padL}" y1="${sy(basePt.y).toFixed(1)}" x2="${W - padR}" y2="${sy(basePt.y).toFixed(1)}" stroke="#85837c" stroke-dasharray="4 4" stroke-width="1"/>`
    : '';

  // Y gridlines
  const yTicks = 4;
  const grids = [];
  for (let i = 0; i <= yTicks; i++) {
    const v = minY + ((maxY - minY) * i) / yTicks;
    const py = sy(v).toFixed(1);
    grids.push(`<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="#e6e4dd" stroke-width="1"/>`);
    grids.push(`<text x="${padL - 10}" y="${Number(py) + 4}" text-anchor="end" font-size="12" fill="#85837c" class="tnum">${pct(v, 0)}</text>`);
  }
  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {
    const v = minX + ((maxX - minX) * i) / xTicks;
    const px = sx(v).toFixed(1);
    grids.push(`<text x="${px}" y="${H - 18}" text-anchor="middle" font-size="12" fill="#85837c" class="tnum">${num(v, spec.digits)}</text>`);
  }

  // Group identical/near-identical coordinates so shared kernel points list cleanly without overlap
  const clusters = [];
  for (const p of measured) {
    const px = sx(p.x), py = sy(p.y);
    const hit = clusters.find(c => Math.hypot(c.px - px, c.py - py) < 12);
    if (hit) hit.items.push(p);
    else clusters.push({px, py, items: [p]});
  }
  // Nudge vertical label Y positions to avoid text collisions
  clusters.sort((a, b) => a.py - b.py);
  for (let i = 1; i < clusters.length; i++) {
    if (Math.abs(clusters[i].px - clusters[i - 1].px) < 130 && clusters[i].py - clusters[i - 1].labelY < 16) {
      clusters[i].labelY = clusters[i - 1].labelY + 16;
    } else {
      clusters[i].labelY = clusters[i].py;
    }
    if (i === 1 && clusters[0].labelY == null) clusters[0].labelY = clusters[0].py;
  }
  if (clusters.length === 1) clusters[0].labelY = clusters[0].py;

  const shapeFor = (p, cx, cy) => {
    const r = p.row;
    const passOrBase = r.is_baseline || p.gate.status === 'pass';
    const fail = p.gate.status === 'fail';
    const fill = r.is_baseline ? '#111110' : passOrBase ? '#1baf7a' : fail ? '#ffffff' : '#ffffff';
    const stroke = r.is_baseline ? '#111110' : passOrBase ? '#138a52' : fail ? '#c93838' : '#85837c';
    if (fail) {
      return `<g stroke="${stroke}" stroke-width="2"><line x1="${cx - 5}" y1="${cy - 5}" x2="${cx + 5}" y2="${cy + 5}"/><line x1="${cx + 5}" y1="${cy - 5}" x2="${cx - 5}" y2="${cy + 5}"/></g>`;
    }
    if (r.budget_bf16 > 0) {
      return `<polygon points="${cx},${cy - 6} ${cx + 6},${cy} ${cx},${cy + 6} ${cx - 6},${cy}" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>`;
    }
    if (r.weight_bits === 8) {
      return `<polygon points="${cx},${cy - 6} ${cx + 6},${cy + 5} ${cx - 6},${cy + 5}" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>`;
    }
    return `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>`;
  };

  const nodesHtml = clusters.map(c => {
    const lead = c.items[0];
    const names = c.items.map(x => shortMethod(x.row)).join(' / ');
    const tip = c.items.map(x => `${shortMethod(x.row)}: 成功率 ${pct(x.y, 1)}, ${spec.label} ${num(x.x, spec.digits)} ${spec.unit}, 门控${x.gate.label}`).join(' | ');
    const ly = (c.labelY ?? c.py) + 4;
    return `<g class="pareto-node click-ptr" data-method="${esc(lead.row.method_id)}">
      <title>${esc(tip)}</title>
      ${shapeFor(lead, c.px.toFixed(1), c.py.toFixed(1))}
      <text x="${(c.px + 10).toFixed(1)}" y="${ly.toFixed(1)}" font-size="12.5" fill="${lead.gate.status === 'fail' ? '#85837c' : '#111110'}">${esc(names)}</text>
    </g>`;
  }).join('');

  $('pareto-svg-host').innerHTML = `
    <div class="chart-legend-bar">
      <span><strong>黑色阶梯线</strong>：当前退化容忍 (≤${Math.round(riskLimit * 100)}%) 下的可部署成本前沿</span>
      <span>● 基线/W4 通过 　◆ 混合精度 　▲ 8-bit 　○ 样本不足 　✕ 退化超限</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="部署成本与成功率帕累托前沿">
      ${grids.join('')}
      ${baseLine}
      ${frontierPath}
      ${nodesHtml}
      <text x="${padL + plotW / 2}" y="${H - 2}" text-anchor="middle" font-size="12.5" fill="#52514c">${esc(spec.label)}</text>
    </svg>
  `;

  for (const g of all('#pareto-svg-host .pareto-node')) {
    g.onclick = () => {
      location.hash = `#method?report=${encodeURIComponent(rep.report_id)}&method=${encodeURIComponent(g.dataset.method)}&tol=${riskLimit}`;
    };
  }
}

/* ---------- Section C: Task / Perturbation Vulnerability Dot-Plot ---------- */
function renderFragilityDotPlot(rep) {
  const rows = [...(rep?.task_breakdown || [])];
  if (!rows.length) {
    $('fragility-host').innerHTML = empty('当前报告未包含分任务或分扰动逐局明细。');
    return;
  }
  const isPerturb = rows[0].group_by === 'perturbation';
  const focusMethod = h2hB && h2hB !== 'fp16' ? h2hB : (rep.entries.find(e => !e.is_baseline)?.method_id || 'fp16');
  const focusEntry = rep.entries.find(e => e.method_id === focusMethod);

  $('fragility-sub').textContent = isPerturb
    ? `按 6 类 LIBERO-Plus 环境扰动拆分（每类 12 局）：空心圆为 FP16 基线，橙色叉号为当前对照方案 ${shortMethod(focusEntry)}。`
    : `按 ${rows.length} 个长程操作任务拆分：空心圆为 FP16 基线，橙色叉号为当前对照方案 ${shortMethod(focusEntry)}。`;

  rows.sort((a, b) => {
    if (fragilitySort === 'fp') return (a.fp_sr ?? 1) - (b.fp_sr ?? 1);
    const da = a.methods?.[focusMethod]?.delta_sr ?? a.worst_delta ?? 0;
    const db = b.methods?.[focusMethod]?.delta_sr ?? b.worst_delta ?? 0;
    return da - db || (a.worst_delta ?? 0) - (b.worst_delta ?? 0);
  });

  $('fragility-host').innerHTML = `
    <div class="fragility-list">
      <div class="frag-head-bar">
        <span>◯ FP16 基线 　✕ ${esc(shortMethod(focusEntry))} 　· 同台其余量化方案</span>
        <span>基线 SR / 方案退化局数</span>
      </div>
      ${rows.map(r => {
        const mInfo = r.methods?.[focusMethod];
        const otherDots = Object.entries(r.methods || {})
          .filter(([mid]) => mid !== 'fp16' && mid !== focusMethod && Number.isFinite(r.methods[mid]?.sr))
          .map(([mid, info]) => {
            const x = 12 + info.sr * 476;
            return `<circle cx="${x.toFixed(1)}" cy="14" r="3.2" fill="#b8b5ab"><title>${esc(prettyMethod(mid))}: ${pct(info.sr, 1)}</title></circle>`;
          }).join('');
        const fpX = Number.isFinite(r.fp_sr) ? 12 + r.fp_sr * 476 : null;
        const bX = Number.isFinite(mInfo?.sr) ? 12 + mInfo.sr * 476 : null;
        const connectLine = (fpX != null && bX != null && Math.abs(fpX - bX) > 2)
          ? `<line x1="${fpX.toFixed(1)}" y1="14" x2="${bX.toFixed(1)}" y2="14" stroke="${mInfo.sr < r.fp_sr ? '#e66432' : '#2874d4'}" stroke-width="2" opacity="0.55"/>`
          : '';
        const firstSample = mInfo?.n10_sample_ids?.[0];
        return `<div class="frag-row">
          <div class="frag-title">
            <strong>${esc(r.label)}</strong>
            <small title="${esc(r.subtitle)}">${esc(r.subtitle)}</small>
          </div>
          <div>
            <svg class="frag-svg" viewBox="0 0 500 28">
              <line x1="12" y1="14" x2="488" y2="14" stroke="#e6e4dd" stroke-width="1.5"/>
              ${[0, 0.25, 0.5, 0.75, 1].map(t => `<line x1="${(12 + t * 476).toFixed(1)}" y1="10" x2="${(12 + t * 476).toFixed(1)}" y2="18" stroke="#e6e4dd"/>`).join('')}
              ${connectLine}
              ${otherDots}
              ${fpX != null ? `<circle cx="${fpX.toFixed(1)}" cy="14" r="5" fill="#ffffff" stroke="#111110" stroke-width="2"><title>FP16 基线: ${pct(r.fp_sr, 1)}</title></circle>` : ''}
              ${bX != null ? `<g stroke="#e66432" stroke-width="2.2"><title>${esc(shortMethod(focusEntry))}: ${pct(mInfo.sr, 1)}</title><line x1="${(bX - 4.5).toFixed(1)}" y1="9.5" x2="${(bX + 4.5).toFixed(1)}" y2="18.5"/><line x1="${(bX + 4.5).toFixed(1)}" y1="9.5" x2="${(bX - 4.5).toFixed(1)}" y2="18.5"/></g>` : ''}
            </svg>
          </div>
          <div class="frag-stats tnum">
            <span>FP16 ${pct(r.fp_sr, 0)}</span>
            <span class="${(mInfo?.n10 || 0) > 0 ? 'bad-txt' : 'muted-txt'}">丢 ${mInfo?.n10 ?? 0}/${r.fp_ok}</span>
            ${firstSample ? `<button type="button" class="watch-pill" data-jump-sample="${esc(firstSample)}" data-jump-b="${esc(focusMethod)}">▶</button>` : ''}
          </div>
        </div>`;
      }).join('')}
    </div>
  `;

  for (const btn of all('#fragility-host [data-jump-sample]')) {
    btn.onclick = () => {
      location.hash = `#replay?report=${encodeURIComponent(rep.report_id)}&sample=${encodeURIComponent(btn.dataset.jumpSample)}&a=fp16&b=${encodeURIComponent(btn.dataset.jumpB)}&bucket=n10`;
    };
  }
}

/* ---------- Section D: Batch=1 Kernel Small-Multiples ---------- */
function renderKernelBreakdown() {
  const kernels = boardData?.kernels || [];
  if (!kernels.length) {
    $('kernel-host').innerHTML = empty('当前未加载算子微基准实测结果。');
    return;
  }
  const families = unique(kernels.map(k => k.model_family));
  if (!families.includes(kernelModelFamily)) kernelModelFamily = families[0];

  $('kernel-model-tabs').innerHTML = families.map(f => {
    const sample = kernels.find(k => k.model_family === f);
    return `<button type="button" data-kfam="${esc(f)}" class="${f === kernelModelFamily ? 'active' : ''}">${esc(sample?.model || f)}</button>`;
  }).join('');
  for (const btn of all('#kernel-model-tabs button')) {
    btn.onclick = () => {
      kernelModelFamily = btn.dataset.kfam;
      renderKernelBreakdown();
    };
  }

  const rows = kernels.filter(k => k.model_family === kernelModelFamily);
  const base = rows.find(k => k.kernel_id === 'fp16');
  const maxLat = Math.max(...rows.map(k => k.p95_ms || k.p50_ms || 1));
  const maxMem = Math.max(...rows.map(k => k.peak_vram_mib || k.weights_mib || 1));
  const tier = TIER_LABELS[rows[0]?.hardware_tier] || rows[0]?.hardware_tier || '';

  $('kernel-host').innerHTML = `
    <div class="kernel-wrap">
      <div class="kernel-meta-bar">
        <span>测量设备：<strong>${esc(rows[0]?.device)}</strong> ${tier ? `<span class="neutral-tag">${esc(tier)}</span>` : ''}</span>
        <span>协议：<code>batch=${rows[0]?.batch_size ?? 1}</code> · 单卡独占无争用 · ${rows[0]?.iters ? `${rows[0].iters} 次迭代统计` : '实测分位数'}</span>
      </div>
      <div class="kernel-grid">
        <div class="kernel-col-head">算子实现</div>
        <div class="kernel-col-head">单步推理延迟（P50 实心点 → P95 端点，虚线为 FP16 基线）</div>
        <div class="kernel-col-head">显存分解（深色：常驻权重 　浅灰：峰值其余运行时分配）</div>
        ${rows.map(k => {
          const p50x = 10 + ((k.p50_ms || 0) / maxLat) * 320;
          const p95x = 10 + ((k.p95_ms || k.p50_ms || 0) / maxLat) * 320;
          const fpX = base?.p50_ms ? 10 + (base.p50_ms / maxLat) * 320 : null;
          const wMib = k.weights_mib || 0;
          const peakMib = k.peak_vram_mib || wMib;
          const overMib = Math.max(0, peakMib - wMib);
          const wWidth = (wMib / maxMem) * 360;
          const oWidth = (overMib / maxMem) * 360;
          const spd = k.speedup_vs_fp16;
          return `
            <div class="kernel-name">
              <strong>${esc(prettyMethod(k.kernel_id, k.label))}</strong>
              <small>${spd != null ? `相对 FP16 速度 ${num(spd, 2)}×` : ''}</small>
            </div>
            <div>
              <svg class="kern-svg" viewBox="0 0 360 28">
                <rect x="10" y="6" width="330" height="16" rx="4" fill="#f3f2ee"/>
                ${fpX != null ? `<line x1="${fpX.toFixed(1)}" y1="2" x2="${fpX.toFixed(1)}" y2="26" stroke="#85837c" stroke-dasharray="3 3"/>` : ''}
                <line x1="${p50x.toFixed(1)}" y1="14" x2="${p95x.toFixed(1)}" y2="14" stroke="#111110" stroke-width="2.5"/>
                <line x1="${p95x.toFixed(1)}" y1="9" x2="${p95x.toFixed(1)}" y2="19" stroke="#111110" stroke-width="2"/>
                <circle cx="${p50x.toFixed(1)}" cy="14" r="4.5" fill="#111110"/>
              </svg>
              <div class="bar-readout tnum">
                <span>P50 ${num(k.p50_ms, 1)} ms</span>
                <span>P95 ${num(k.p95_ms, 1)} ms</span>
              </div>
            </div>
            <div>
              <svg class="mem-svg" viewBox="0 0 360 24">
                <rect x="0" y="0" width="360" height="24" rx="6" fill="#f3f2ee"/>
                <rect x="0" y="0" width="${wWidth.toFixed(1)}" height="24" fill="#232321"><title>权重 ${num(wMib / 1024, 2)} GiB</title></rect>
                <rect x="${wWidth.toFixed(1)}" y="0" width="${oWidth.toFixed(1)}" height="24" fill="#b8b5ab"><title>运行时其余峰值开销 ${num(overMib / 1024, 2)} GiB</title></rect>
              </svg>
              <div class="bar-readout tnum">
                <span>权重 ${num(wMib / 1024, 2)} GiB</span>
                <span>峰值合计 ${num(peakMib / 1024, 2)} GiB</span>
              </div>
            </div>
          `;
        }).join('')}
      </div>
    </div>
  `;
}

async function renderActiveContext() {
  const contexts = buildContexts(boardData);
  if (!contexts.length) return;
  const ctx = contexts.find(c => c.context_id === activeContextId) || contexts[0];
  activeContextId = ctx.context_id;
  activeReportId = ctx.report_id;
  renderContextTabs(contexts);

  const rep = await getReportDetail(activeReportId);
  if (!rep) return;
  renderProtocolBar(ctx, rep);
  renderLeaderboardTable(rep);
  renderHeadToHead(rep);
  renderCostPareto(rep);
  renderFragilityDotPlot(rep);
  renderKernelBreakdown();
}

async function loadLeaderboardView(query, rev) {
  if (!boardData) boardData = await api('leaderboard');
  if (rev !== routeRevision) return;

  const contexts = buildContexts(boardData);
  const qCtx = query.get('ctx');
  const qRep = query.get('report');
  if (qCtx && contexts.some(c => c.context_id === qCtx)) {
    activeContextId = qCtx;
  } else if (qRep && contexts.some(c => c.report_id === qRep)) {
    activeContextId = contexts.find(c => c.report_id === qRep).context_id;
  } else if (!activeContextId || !contexts.some(c => c.context_id === activeContextId)) {
    activeContextId = contexts[0]?.context_id || '';
  }

  const tolParam = Number(query.get('tol') || query.get('risk_limit'));
  if ([0.02, 0.05, 0.10].includes(tolParam)) riskLimit = tolParam;
  for (const b of all('#gate-pills button')) b.classList.toggle('active', Number(b.dataset.limit) === riskLimit);

  if (query.get('a')) h2hA = query.get('a');
  if (query.get('b')) h2hB = query.get('b');
  if (query.get('axis')) paretoAxis = query.get('axis');
  for (const b of all('#pareto-axis button')) b.classList.toggle('active', b.dataset.axis === paretoAxis);

  $('generated').textContent = boardData.generated_at ? `数据快照生成于 ${boardData.generated_at.slice(0, 10)}` : '';
  const activeCtxObj = contexts.find(c => c.context_id === activeContextId) || contexts[0];
  if (activeCtxObj && !kernelModelFamily) kernelModelFamily = activeCtxObj.model_family;

  await renderActiveContext();
}

/* Toolbar Listeners */
for (const btn of all('#bit-pills button')) {
  btn.onclick = async () => {
    filterBits = btn.dataset.bits;
    for (const b of all('#bit-pills button')) b.classList.toggle('active', b === btn);
    syncLeaderboardUrl();
    renderLeaderboardTable(await getReportDetail(activeReportId));
  };
}
for (const btn of all('#calib-pills button')) {
  btn.onclick = async () => {
    filterCalib = btn.dataset.calib;
    for (const b of all('#calib-pills button')) b.classList.toggle('active', b === btn);
    syncLeaderboardUrl();
    renderLeaderboardTable(await getReportDetail(activeReportId));
  };
}
for (const btn of all('#gate-pills button')) {
  btn.onclick = async () => {
    riskLimit = Number(btn.dataset.limit);
    for (const b of all('#gate-pills button')) b.classList.toggle('active', b === btn);
    syncLeaderboardUrl();
    await renderActiveContext();
  };
}
for (const btn of all('#pareto-axis button')) {
  btn.onclick = async () => {
    paretoAxis = btn.dataset.axis;
    for (const b of all('#pareto-axis button')) b.classList.toggle('active', b === btn);
    syncLeaderboardUrl();
    renderCostPareto(await getReportDetail(activeReportId));
  };
}
for (const btn of all('#fragility-sort button')) {
  btn.onclick = async () => {
    fragilitySort = btn.dataset.sort;
    for (const b of all('#fragility-sort button')) b.classList.toggle('active', b === btn);
    renderFragilityDotPlot(await getReportDetail(activeReportId));
  };
}

function updateBudgetFilter() {
  const v = $('filter-vram-gib').valueAsNumber;
  const l = $('filter-lat-ms').valueAsNumber;
  filterMaxVramGib = Number.isFinite(v) && v > 0 ? v : null;
  filterMaxLatMs = Number.isFinite(l) && l > 0 ? l : null;
  const active = filterMaxVramGib != null || filterMaxLatMs != null;
  $('budget-pop-btn').classList.toggle('active-budget', active);
  $('budget-pop-btn').textContent = active
    ? `预算: ${[filterMaxVramGib && `≤${filterMaxVramGib}G`, filterMaxLatMs && `≤${filterMaxLatMs}ms`].filter(Boolean).join(' · ')}`
    : '资源预算';
  getReportDetail(activeReportId).then(rep => rep && renderLeaderboardTable(rep));
}
$('filter-vram-gib').oninput = updateBudgetFilter;
$('filter-lat-ms').oninput = updateBudgetFilter;
$('budget-clear').onclick = () => {
  $('filter-vram-gib').value = '';
  $('filter-lat-ms').value = '';
  updateBudgetFilter();
};
$('toggle-ci').onchange = async () => {
  showCi = $('toggle-ci').checked;
  renderLeaderboardTable(await getReportDetail(activeReportId));
};
$('export-csv').onclick = async () => {
  const rep = await getReportDetail(activeReportId);
  if (!rep) return;
  const header = ['method_id', 'label', 'precision', 'n', 'success', 'sr', 'delta_sr', 'n10', 'n_fp_ok', 'gate_status', 'peak_vram_mib', 'kernel_p95_ms'];
  const lines = [header.join(',')];
  for (const r of rep.entries) {
    const g = evaluateGate(r, riskLimit);
    lines.push([
      r.method_id, `"${shortMethod(r)}"`, `"${r.precision}"`, r.n, r.success, r.sr,
      r.paired?.delta_sr ?? '', r.paired?.n10 ?? '', g.nFpOk ?? '', g.status,
      r.kernel?.peak_vram_mib ?? '', r.kernel?.p95_ms ?? ''
    ].join(','));
  }
  downloadTextFile(`${rep.report_id}.csv`, '\ufeff' + lines.join('\n') + '\n', 'text/csv;charset=utf-8');
};

/* ---------- VIEW 2: METHOD DETAIL DRILL-DOWN (#method) ---------- */
function renderRankSlopeSvg(isoRank, resRank, fineSet, isoSet, params) {
  const common = [...resRank.keys()].filter(k => isoRank.has(k));
  common.sort((a, b) => resRank.get(a) - resRank.get(b));
  const top = common.slice(0, 18);
  if (!top.length) return empty('当前选层扫描未包含双向验证短名单数据。');

  const maxR = Math.max(...top.flatMap(n => [isoRank.get(n), resRank.get(n)]), 18);
  const W = 660, H = Math.max(260, top.length * 24 + 54);
  const xL = 175, xR = 475, padT = 36, usableH = H - padT - 20;
  const yFor = rank => padT + ((rank - 1) / Math.max(1, maxR - 1)) * usableH;

  // Compute non-overlapping label slots on left & right
  const leftItems = [...top].sort((a, b) => isoRank.get(a) - isoRank.get(b));
  const rightItems = [...top].sort((a, b) => resRank.get(a) - resRank.get(b));
  const placeSlots = (list, getR) => {
    const map = new Map();
    let prevY = -99;
    for (const n of list) {
      let y = Math.max(yFor(getR(n)), prevY + 18);
      map.set(n, y);
      prevY = y;
    }
    return map;
  };
  const leftY = placeSlots(leftItems, n => isoRank.get(n));
  const rightY = placeSlots(rightItems, n => resRank.get(n));
  const finalH = Math.max(H, ...leftY.values(), ...rightY.values()) + 22;

  const lines = top.map(n => {
    const ir = isoRank.get(n), rr = resRank.get(n);
    const y1 = leftY.get(n), y2 = rightY.get(n);
    const promoted = fineSet.has(n) && isoSet.size && !isoSet.has(n);
    const dropped = isoSet.has(n) && !fineSet.has(n);
    const stroke = promoted ? '#e66432' : dropped ? '#b8b5ab' : (fineSet.has(n) ? '#111110' : '#9c9a92');
    const width = (promoted || fineSet.has(n)) ? 2 : 1.1;
    const dash = dropped ? 'stroke-dasharray="4 3"' : '';
    const tag = promoted ? ' (交互提拔)' : dropped ? ' (跨层抵消)' : '';
    return `<g>
      <title>${esc(n)}\n单层孤立排名 #${ir} → 全量化恢复排名 #${rr}\n参数量 ${num((params[n] || 0) / 1e6, 2)}M</title>
      <line x1="${xL}" y1="${y1.toFixed(1)}" x2="${xR}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="${width}" ${dash}/>
      <circle cx="${xL}" cy="${y1.toFixed(1)}" r="3" fill="${stroke}"/>
      <circle cx="${xR}" cy="${y2.toFixed(1)}" r="3" fill="${stroke}"/>
      <text x="${xL - 10}" y="${(y1 + 4).toFixed(1)}" text-anchor="end" font-size="12" fill="${dropped ? '#85837c' : '#52514c'}" class="mono">#${ir} ${esc(shortLayer(n))}</text>
      <text x="${xR + 10}" y="${(y2 + 4).toFixed(1)}" text-anchor="start" font-size="12" font-weight="${fineSet.has(n) ? '600' : '400'}" fill="${promoted ? '#c93838' : fineSet.has(n) ? '#111110' : '#85837c'}" class="mono">#${rr} ${esc(shortLayer(n))}${esc(tag)}</text>
    </g>`;
  }).join('');

  return `<svg viewBox="0 0 ${W} ${finalH}" role="img" aria-label="单层孤立敏感度排名与全量化恢复排名斜率对比">
    <text x="${xL - 10}" y="18" text-anchor="end" font-size="12.5" font-weight="600" fill="#52514c">单层孤立量化排名</text>
    <text x="${xR + 10}" y="18" text-anchor="start" font-size="12.5" font-weight="600" fill="#111110">全量化背景下恢复排名</text>
    ${lines}
  </svg>`;
}

function renderInteractionHeatmapSvg(sel) {
  const sceneEntry = Object.entries(sel?.diagnostics?.scenes || {})[0];
  if (!sceneEntry || !sceneEntry[1]?.interactions) return empty('当前扫描文件未包含跨层二阶交互矩阵。');
  const [, scene] = sceneEntry;
  const matrix = scene.interactions;
  const names = sel.diagnostics.top_k || Object.keys(matrix);
  const k = names.length;
  if (!k) return empty('交互矩阵为空。');

  let maxAbs = 0;
  for (const r of names) for (const c of names) {
    const v = matrix[r]?.[c];
    if (Number.isFinite(v)) maxAbs = Math.max(maxAbs, Math.abs(v));
  }
  maxAbs = maxAbs || 1;

  const cell = 46, padL = 105, padT = 82;
  const W = padL + k * cell + 24, H = padT + k * cell + 20;
  const lerpColor = v => {
    const t = Math.max(-1, Math.min(1, v / maxAbs));
    if (t >= 0) {
      const r = Math.round(242 + (223 - 242) * t);
      const g = Math.round(241 + (74 - 241) * t);
      const b = Math.round(237 + (74 - 237) * t);
      return `rgb(${r},${g},${b})`;
    }
    const a = -t;
    const r = Math.round(242 + (40 - 242) * a);
    const g = Math.round(241 + (116 - 241) * a);
    const b = Math.round(237 + (212 - 237) * a);
    return `rgb(${r},${g},${b})`;
  };

  const cellsHtml = [];
  names.forEach((rn, yi) => {
    const y = padT + yi * cell;
    cellsHtml.push(`<text x="${padL - 8}" y="${y + cell / 2 + 4}" text-anchor="end" font-size="11.5" fill="#111110" class="mono">${esc(shortLayer(rn))}</text>`);
    cellsHtml.push(`<text x="${padL + yi * cell + cell / 2}" y="${padT - 10}" text-anchor="start" transform="rotate(-35 ${padL + yi * cell + cell / 2} ${padT - 10})" font-size="11.5" fill="#111110" class="mono">${esc(shortLayer(rn))}</text>`);
    names.forEach((cn, xi) => {
      const v = matrix[rn]?.[cn];
      const x = padL + xi * cell;
      if (!Number.isFinite(v)) {
        cellsHtml.push(`<rect x="${x}" y="${y}" width="${cell - 2}" height="${cell - 2}" rx="4" fill="#f3f2ee"/>`);
        return;
      }
      const darkText = Math.abs(v) < maxAbs * 0.58;
      cellsHtml.push(`<g>
        <title>${esc(rn)} × ${esc(cn)}\n二阶交互项 I_ij = ${v.toPrecision(4)}\n${v > 0 ? '正值：同时压低比特会叠加放大动作误差' : '负值：同时量化误差相互抵消'}</title>
        <rect x="${x}" y="${y}" width="${cell - 2}" height="${cell - 2}" rx="4" fill="${lerpColor(v)}"/>
        <text x="${x + (cell - 2) / 2}" y="${y + (cell - 2) / 2 + 4}" text-anchor="middle" font-size="10.5" fill="${darkText ? '#111110' : '#ffffff'}" class="tnum">${Number(v.toPrecision(2))}</text>
      </g>`);
    });
  });

  return `
    <p class="heat-note">红色正值（I<sub>ij</sub> &gt; 0）代表两层同时量化会产生误差协同放大，应避免同时压低比特；蓝色负值（I<sub>ij</sub> &lt; 0）代表误差相互抵消。</p>
    <div class="heat-scroll"><svg class="heat-svg" viewBox="0 0 ${W} ${H}">${cellsHtml.join('')}</svg></div>
  `;
}

function renderDriftDumbbellSvg(sel) {
  if (!sel?.fp_drift) return empty('当前扫描文件未采集闭环激活量程漂移数据。');
  let rows = [];
  let sceneTitle = '';
  for (const [m, item] of Object.entries(sel.methods || {})) {
    for (const [sc, qMap] of Object.entries(item.drift || {})) {
      const fp = sel.fp_drift[sc] || Object.values(sel.fp_drift)[0];
      if (!fp) continue;
      rows = Object.entries(qMap)
        .map(([name, v]) => ({name, fp: fp[name]?.max_ratio, quant: v?.max_ratio}))
        .filter(r => Number.isFinite(r.fp) && Number.isFinite(r.quant))
        .sort((a, b) => b.quant - a.quant)
        .slice(0, 12);
      if (rows.length) {
        sceneTitle = `${prettyMethod(m)} · ${prettyScene(sc)}`;
        break;
      }
    }
    if (rows.length) break;
  }
  if (!rows.length) return empty('暂无可配对的闭环激活漂移记录。');

  const maxV = Math.max(...rows.flatMap(r => [r.fp, r.quant]), 1.2) * 1.08;
  const minV = Math.min(...rows.flatMap(r => [r.fp, r.quant]), 0.9) * 0.94;
  const W = 680, rowH = 30, padL = 115, padR = 115, padT = 30;
  const H = padT + rows.length * rowH + 20;
  const sx = v => padL + ((v - minV) / (maxV - minV || 1)) * (W - padL - padR);

  return `
    <div class="chart-legend-bar">
      <span>对照场景：<strong>${esc(sceneTitle)}</strong>（相对离线校准极值的闭环激活溢出倍率）</span>
      <span>● FP16 自然轨迹漂移 　● 量化后闭环漂移</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}">
      ${rows.map((r, i) => {
        const y = padT + i * rowH + 10;
        const x1 = sx(r.fp), x2 = sx(r.quant);
        return `<g>
          <title>${esc(r.name)}\nFP16 自然漂移: ${num(r.fp, 3)}×\n量化后闭环漂移: ${num(r.quant, 3)}×</title>
          <text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="12" fill="#111110" class="mono">${esc(shortLayer(r.name))}</text>
          <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#f0efe9" stroke-width="1"/>
          <line x1="${x1.toFixed(1)}" y1="${y}" x2="${x2.toFixed(1)}" y2="${y}" stroke="#b8b5ab" stroke-width="2.2"/>
          <circle cx="${x1.toFixed(1)}" cy="${y}" r="4.5" fill="#52514c"/>
          <circle cx="${x2.toFixed(1)}" cy="${y}" r="4.8" fill="#e66432"/>
          <text x="${W - padR + 10}" y="${y + 4}" font-size="12" fill="#52514c" class="tnum">${num(r.fp, 2)}× → <tspan fill="#111110" font-weight="600">${num(r.quant, 2)}×</tspan></text>
        </g>`;
      }).join('')}
    </svg>
  `;
}

async function loadMethodView(query, rev) {
  if (!boardData) boardData = await api('leaderboard');
  const reportId = query.get('report') || boardData.primary_report_id || boardData.reports?.[0]?.report_id;
  const tolParam = Number(query.get('tol'));
  if ([0.02, 0.05, 0.10].includes(tolParam)) riskLimit = tolParam;

  const [rep, doc] = await Promise.all([getReportDetail(reportId), getDoctor(reportId)]);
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

  let vsMethod = query.get('vs') || (entry.is_baseline ? (entries.find(e => !e.is_baseline)?.method_id || 'fp16') : 'fp16');
  if (vsMethod === entry.method_id && entries.length > 1) {
    vsMethod = entries.find(e => e.method_id !== entry.method_id).method_id;
  }
  let sqFilter = query.get('sq') || 'all';
  let layerTab = query.get('ltab') || 'slope';
  let showAllLayers = false;

  const gate = evaluateGate(entry, riskLimit);
  const passChecks = (doc?.checks || []).filter(c => c.status === 'PASS').length;
  const totalChecks = (doc?.checks || []).length;
  const ctxId = `${entry.model_family}__${entry.benchmark.toLowerCase().replaceAll('-', '_')}`;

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
          ${[...rowMap.values()].map(r => {
            let succ = 0;
            const cells = r.items.map(ep => {
              const a = outVs[ep.sample_id], b = outCur[ep.sample_id];
              if (b?.ok) succ++;
              const bucket = (!a || !b) ? 'n00' : (a.ok && b.ok) ? 'n11' : (a.ok && !b.ok) ? 'n10' : (!a.ok && b.ok) ? 'n01' : 'n00';
              const sqCls = {n11: 'sq-both', n10: 'sq-lost', n01: 'sq-gain', n00: 'sq-none'}[bucket];
              const dimmed = sqFilter !== 'all' && sqFilter !== bucket ? 'dimmed' : '';
              const vids = findEpisodeVideos(rep, vsMethod, entry.method_id, ep.task_id, ep.episode_idx);
              const hasVid = Boolean(vids.videoA || vids.videoB);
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
          <a href="#leaderboard?ctx=${encodeURIComponent(ctxId)}&tol=${riskLimit}">评测榜单</a>
          <span> › </span>
          <a href="#leaderboard?ctx=${encodeURIComponent(ctxId)}&tol=${riskLimit}">${esc(entry.model)} · ${esc(entry.benchmark)}</a>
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
            <span class="neutral-tag">${esc(entry.precision)}</span>
            <span class="neutral-tag">${entry.calibration_kind === 'calibrated' ? '离线校准 (512 帧)' : '免校准'}</span>
            <span class="neutral-tag">${esc(entry.hardware)}</span>
            <button type="button" id="scroll-to-doctor" class="pill-btn">
              实现体检 <span class="gate-icon ${doc?.overall === 'FAIL' ? 'fail' : 'pass'}">${doc?.overall === 'FAIL' ? '✕' : '✓'}</span> ${passChecks}/${totalChecks}
            </button>
          </div>
        </div>
        <div class="detail-actions">
          <button type="button" id="detail-launch-eval" class="primary-btn">以此配置新建评测</button>
        </div>
      </header>

      <details class="disclosure-box">
        <summary>评测协议与溯源信息：同初态配对 (${entry.n} 局) · seed=${esc(raw.seed ?? 42)} · 来源 ${esc(entry.provenance?.file)} · 更新于 ${esc(entry.provenance?.date)}</summary>
        <div class="disclosure-grid">
          <div><strong>模型与基准：</strong>${esc(entry.model)} · ${esc(entry.benchmark)} (${esc(entry.task_set)})</div>
          <div><strong>方案说明：</strong>${esc(entry.protocol_note || entry.method_label)}</div>
          <div><strong>配对校验状态：</strong>${esc(entry.provenance?.validation_status)}</div>
          <div><strong>硬件级别：</strong>${esc(TIER_LABELS[entry.provenance?.hardware_tier] || entry.provenance?.hardware_tier)}</div>
          ${sel?.checkpoint ? `<div><strong>权重路径：</strong><code>${esc(sel.checkpoint)}</code></div>` : ''}
          ${sel?.candidate_layers ? `<div><strong>量化候选范围：</strong>${sel.candidate_layers} 个线性层 (${num((sel.candidate_params || 0) / 1e9, 2)}B 参数)</div>` : ''}
        </div>
      </details>

      <section class="kpi-strip" aria-label="核心评测指标">
        <div class="kpi-cell">
          <div class="kpi-label">闭环成功率</div>
          <div class="kpi-val">${pct(entry.sr, 1)}</div>
          <div class="kpi-sub">${entry.success} / ${entry.n} 局${entry.ci95 ? ` · CI ${pct(entry.ci95[0], 0)}~${pct(entry.ci95[1], 0)}` : ''}</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">相对 FP16 净变化</div>
          <div class="kpi-val">${entry.is_baseline ? '基线' : `${signedPp(entry.paired?.delta_sr, 1)} pp`}</div>
          <div class="kpi-sub">${entry.is_baseline ? '原版对照基准' : `翻转新增 ${entry.paired?.n01 ?? 0} 局`}</div>
        </div>
        <div class="kpi-cell click-ptr" id="kpi-filter-n10" title="点击在下方矩阵中筛选退化局">
          <div class="kpi-label">原任务退化 (n10)</div>
          <div class="kpi-val">${entry.is_baseline ? '0' : `${entry.paired?.n10 ?? '-'} / ${gate.nFpOk ?? '-'}`}</div>
          <div class="kpi-sub">${entry.is_baseline ? '无退化' : `95% 单侧上界 ${pct(gate.ucb, 1)}`}</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">退化门控 (≤${Math.round(riskLimit * 100)}%)</div>
          <div class="kpi-val"><span class="gate-icon ${gate.tone}">${gate.icon}</span> ${esc(gate.label)}</div>
          <div class="kpi-sub">切换门限即时重算</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">核实测峰值显存</div>
          <div class="kpi-val">${vramMib != null ? `${num(vramMib / 1024, 2)} G` : '未实测'}</div>
          <div class="kpi-sub">${entry.kernel_match === 'reference' ? 'W4 算子参考实测' : '独占 batch=1 实测'}</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-label">单步核耗时 P95</div>
          <div class="kpi-val">${p95Ms != null ? `${num(p95Ms, 0)} ms` : '未实测'}</div>
          <div class="kpi-sub">效用等效约 ${num(effBits, 1)} bit</div>
        </div>
      </section>

      <!-- Every Episode, One Square -->
      <section class="story-section">
        <div class="section-head">
          <div>
            <h2><span class="lead-muted">每一局，一个方格：</span>全样本四态配对矩阵</h2>
            <p>点击任一方格查看该初态下双方的仿真回放与执行步数；带深色描边的方格已录制同步双视频。</p>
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
                ['n01', `新增 (${cmp?.n01 ?? 0})`],
                ['n11', `同成 (${cmp?.n11 ?? 0})`],
                ['n00', `同败 (${cmp?.n00 ?? 0})`]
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
            <h2><span class="lead-muted">不是每一层都怕压低比特：</span>双向敏感度与混合精度配方台</h2>
            <p>${sel ? `耗时 ${num(sel.selection_seconds, 1)} 秒完成 ${Object.keys(sel.params || {}).length} 个候选线性层双向扫描，区分“跨层抵消的假敏感层”与“误差叠加的真瓶颈层”。` : '当前模型报告未附带逐层敏感度扫描文件。'}</p>
          </div>
          ${sel ? `<div class="seg-group" id="layer-subtabs">
            <button type="button" data-ltab="slope" class="${layerTab === 'slope' ? 'active' : ''}">双向排名与选层</button>
            <button type="button" data-ltab="interact" class="${layerTab === 'interact' ? 'active' : ''}">跨层交互热力图</button>
            <button type="button" data-ltab="drift" class="${layerTab === 'drift' ? 'active' : ''}">闭环激活漂移</button>
          </div>` : ''}
        </div>
        <div id="layer-workbench-host"></div>
      </section>

      <!-- Implementation Doctor 4-Column Cards -->
      <section class="story-section" id="doctor-anchor">
        <div class="section-head">
          <div>
            <h2><span class="lead-muted">先排除工程实现缺陷，</span>再归因量化算法优劣</h2>
            <p>自动核查死通道缩放爆炸、离线校准欠秩、模拟量化与真核偏差及闭环激活溢出。</p>
          </div>
        </div>
        <div class="doctor-grid">
          ${(doc?.checks || []).map(c => {
            const st = {PASS: ['✓', 'pass', '通过'], WARN: ['?', 'warn', '需留意'], FAIL: ['✕', 'fail', '未通过'], SKIP: ['·', '', '未采集']}[c.status] || ['·', '', c.status];
            return `<article class="doctor-card">
              <div class="doctor-head">
                <strong>${esc(String(c.title || '').replace(/^\d+\.\s*/, ''))}</strong>
                <span class="gate-status"><span class="gate-icon ${st[1]}">${st[0]}</span>${st[2]}</span>
              </div>
              <p><strong>实测证据：</strong>${esc(c.evidence)}</p>
              <p><strong>FP16 参照：</strong>${esc(c.fp16_ref)}</p>
              <details><summary>查看处置建议</summary><p>${esc(c.recommendation)}</p></details>
            </article>`;
          }).join('')}
        </div>
      </section>

      <!-- Horizontal Sibling Method Switcher -->
      <div class="sibling-bar">
        <span class="ink2-txt">同基准其他参评方案：</span>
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

    // Fix budget=0% truthiness bug: use ?? instead of ||
    const defaultBudgetFrac = curEntry.method_id === 'rtn_isolated_5pct'
      ? (raw.budget ?? 0.05)
      : (raw.budget ?? 0.05);
    const initialSet = curEntry.method_id === 'rtn_isolated_5pct' && isoSet.size ? isoSet : fineSet;
    const selected = new Set(initialSet);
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
          ${renderRankSlopeSvg(isoRank, resRank, fineSet, isoSet, params)}
        </div>
        <div class="surface-card">
          <div class="table-wrap">
            <table class="data-table" id="layer-check-table">
              <thead>
                <tr>
                  <th>保留 BF16</th>
                  <th>线性层路径</th>
                  <th class="num">参数量</th>
                  <th class="num">孤立排名</th>
                  <th class="num">全量化恢复排名</th>
                  <th>交互诊断</th>
                </tr>
              </thead>
              <tbody>
                ${visibleLayers.map(name => {
                  const ir = isoRank.get(name), rr = resRank.get(name);
                  const promoted = fineSet.has(name) && isoSet.size && !isoSet.has(name);
                  const dropped = isoSet.has(name) && !fineSet.has(name);
                  const note = promoted
                    ? '<span class="bad-txt">跨层误差放大 · 提拔保护</span>'
                    : dropped
                    ? '<span class="muted-txt">跨层误差抵消 · 释放预算</span>'
                    : fineSet.has(name)
                    ? '<span class="good-txt">核心高敏层</span>'
                    : (rr != null ? '双向验证候选' : '<span class="muted-txt">低敏层</span>');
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
          <h3>混合精度 BF16 预算配方</h3>
          <p class="recipe-note">按目标显存连续调节保留为 BF16 的参数比例（0% 为纯 ${baseBits}-bit，100% 为全 BF16）。</p>
          <div class="budget-readout">
            <span class="ink2-txt">目标参数预算</span>
            <span id="recipe-pct-out" class="budget-big tnum">${num(budgetPct, 1)}%</span>
          </div>
          <input type="range" id="recipe-slider" min="0" max="100" step="0.5" value="${budgetPct}" aria-label="BF16 参数保留预算百分比">
          <div class="preset-row">
            ${[0, 5, 10, 25, 50, 100].map(p => `<button type="button" data-bpreset="${p}">${p}%</button>`).join('')}
            <button type="button" id="recipe-restore-btn">恢复报告配方</button>
          </div>
          <div class="recipe-kv" id="recipe-kv-box"></div>
          <div class="recipe-actions">
            <button type="button" id="recipe-save-run" class="primary-btn full-btn" ${readOnly ? 'disabled' : ''}>保存配方并多卡复跑</button>
            <button type="button" id="recipe-download" class="ghost-btn full-btn">下载 keep_bf16.json</button>
          </div>
          <p id="recipe-msg" class="recipe-msg">${readOnly ? '离线快照可直接下载 JSON；在线模式可一键带入多卡评测。' : ''}</p>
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
      pctOut.textContent = `${num(Number(slider.value), 1)}%`;
      kvBox.innerHTML = `
        <div><span>保留 BF16 层数</span><strong class="tnum">${selected.size} / ${layers.length} 层</strong></div>
        <div><span>实际保留参数占比</span><strong class="tnum">${num(ratio * 100, 2)}% (${num(keptParams / 1e6, 1)}M)</strong></div>
        <div><span>候选层等效位宽</span><strong class="tnum">${num(effB, 2)} bit</strong></div>
        <div><span>候选层裸权重估算</span><strong class="tnum">${num(qMib / 1024, 2)} / ${num(fpMib / 1024, 2)} GiB</strong></div>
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
  let mA = query.get('a') || 'fp16';
  let mB = query.get('b') || entries.find(e => !e.is_baseline)?.method_id || entries[0]?.method_id;
  const bucketKey = query.get('bucket') || 'n10';
  const manifest = rep.episodes_manifest;
  let sampleId = query.get('sample') || manifest[0].sample_id;

  function renderReplay() {
    const ep = manifest.find(x => x.sample_id === sampleId) || manifest[0];
    sampleId = ep.sample_id;
    const cmp = compareMethodsLocal(rep, mA, mB);
    const navPool = (cmp?.buckets?.[bucketKey]?.length ? cmp.buckets[bucketKey] : manifest);
    const curIdx = Math.max(0, navPool.findIndex(x => x.sample_id === sampleId));
    const prevEp = navPool[(curIdx - 1 + navPool.length) % navPool.length];
    const nextEp = navPool[(curIdx + 1) % navPool.length];

    const outA = rep.method_outcomes?.[mA]?.[sampleId];
    const outB = rep.method_outcomes?.[mB]?.[sampleId];
    const ea = entries.find(e => e.method_id === mA);
    const eb = entries.find(e => e.method_id === mB);
    const {videoA, videoB} = findEpisodeVideos(rep, mA, mB, ep.task_id, ep.episode_idx);
    const hasAnyVideo = Boolean(videoA || videoB);
    const ctxId = `${entries[0].model_family}__${entries[0].benchmark.toLowerCase().replaceAll('-', '_')}`;

    let inspTab = 'summary';

    root.innerHTML = `
      <div class="breadcrumb-bar">
        <div>
          <a href="#leaderboard?ctx=${encodeURIComponent(ctxId)}&tol=${riskLimit}">评测榜单</a>
          <span> › </span>
          <a href="#method?report=${encodeURIComponent(rep.report_id)}&method=${encodeURIComponent(mB)}&tol=${riskLimit}">${esc(shortMethod(eb))}</a>
          <span> › </span>
          <strong class="mono">任务 ${ep.task_id} · 第 ${ep.episode_idx} 局</strong>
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
            ${ep.init_sha ? `<span class="neutral-tag mono">初态校验 ${esc(ep.init_sha)}</span>` : ''}
          </div>
        </div>
      </header>

      <div class="replay-switcher-row">
        <span class="ink2-txt">同初态全部方案（单击设右窗 B，Shift+单击设左窗 A）：</span>
        ${entries.map(e => {
          const o = rep.method_outcomes?.[e.method_id]?.[sampleId];
          const isA = e.method_id === mA, isB = e.method_id === mB;
          return `<button type="button" class="pill-btn method-switch-pill ${isA || isB ? 'pill-selected' : ''}" data-mid="${esc(e.method_id)}">
            <i class="sq ${o?.ok ? 'sq-both' : 'sq-none'}"></i>
            ${isA ? 'A · ' : isB ? 'B · ' : ''}${esc(shortMethod(e))}
          </button>`;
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
                ${videoA ? `<video id="vid-a" playsinline preload="metadata" src="${esc(videoA)}"></video>` : `<div class="video-missing">该方案此局未单独录制视频</div>`}
              </div>
              <div class="video-pane">
                <div class="video-pane-head">
                  <span>B · <strong>${esc(shortMethod(eb))}</strong></span>
                  <span>${outB?.ok ? '✓ 成功' : '✕ 失败'}${outB?.steps ? ` · ${outB.steps} 步` : ''}</span>
                </div>
                ${videoB ? `<video id="vid-b" playsinline preload="metadata" src="${esc(videoB)}"></video>` : `<div class="video-missing">该方案此局未单独录制视频</div>`}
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
              <strong>本局未开启 MP4 视频录制（已完成逐局状态与步数对齐）</strong>
              <p>
                左窗 A（${esc(shortMethod(ea))}）：<strong>${outA?.ok ? '成功' : '失败'}</strong>（${outA?.steps ?? '-'} 仿真步）
                　vs　
                右窗 B（${esc(shortMethod(eb))}）：<strong>${outB?.ok ? '成功' : '失败'}</strong>（${outB?.steps ?? '-'} 仿真步）
              </p>
              ${rep.sample_videos?.length ? `<p>本报告已录制 5 组典型退化双视频（T0·E4、T3·E1、T3·E6、T9·E4、T9·E8）：
                ${rep.sample_videos.map(sv => `<button type="button" class="link-btn jump-rec-sample" data-sid="${esc(`${ep.suite}:t${sv.task_id}:e${sv.episode_idx}`)}">T${sv.task_id}·E${sv.episode_idx}</button>`).join('')}
              </p>` : ''}
              ${!readOnly ? `<button type="button" id="replay-rerun-record" class="primary-btn">开启失败录制新建评测</button>` : ''}
            </div>
          `}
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
              <td><i class="sq ${o?.ok ? 'sq-both' : 'sq-none'}"></i> ${o?.ok ? '成功' : (o?.status || '失败')}</td>
              <td class="num">${o?.steps ?? '-'}</td>
            </tr>`;
          }).join('')}</tbody>
        </table>`;
        return;
      }
      body.innerHTML = `
        <div class="recipe-kv">
          <div><span>任务套件与编号</span><strong class="mono">${esc(ep.suite)} · task ${ep.task_id} · ep ${ep.episode_idx}</strong></div>
          ${ep.category ? `<div><span>环境扰动类别</span><strong>${esc(ep.category_label)}</strong></div>` : ''}
          <div><span>参照 A (${esc(shortMethod(ea))})</span><strong>${outA?.ok ? '✓ 成功' : '✕ 失败'} (${outA?.steps ?? '-'} 步)</strong></div>
          <div><span>对比 B (${esc(shortMethod(eb))})</span><strong>${outB?.ok ? '✓ 成功' : '✕ 失败'} (${outB?.steps ?? '-'} 步)</strong></div>
          <div><span>配对归属分桶</span><strong>${
            (outA?.ok && outB?.ok) ? '双方同成 (n11)'
              : (outA?.ok && !outB?.ok) ? '原任务退化 / B 丢失 (n10)'
              : (!outA?.ok && outB?.ok) ? '翻转新增 / B 新增 (n01)'
              : '双方同败 (n00)'
          }</strong></div>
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
      pill.onclick = e => {
        const mid = pill.dataset.mid;
        if (e.shiftKey) {
          if (mid !== mB) mA = mid;
        } else if (mid !== mA) {
          mB = mid;
        }
        history.replaceState(null, '', `#replay?report=${encodeURIComponent(rep.report_id)}&sample=${encodeURIComponent(sampleId)}&a=${encodeURIComponent(mA)}&b=${encodeURIComponent(mB)}&bucket=${encodeURIComponent(bucketKey)}`);
        renderReplay();
      };
    }

    for (const jb of all('.jump-rec-sample', root)) {
      jb.onclick = () => {
        sampleId = jb.dataset.sid;
        mA = 'fp16';
        mB = 'rtn_uniform';
        renderReplay();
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
          if (vids.every(v => v.currentTime >= (v.duration || maxDur) - 0.05)) {
            vids.forEach(v => { v.currentTime = 0; });
          }
          await Promise.all(vids.map(v => v.play().catch(() => {})));
          playBtn.textContent = '❚❚ 暂停';
        } else {
          vids.forEach(v => v.pause());
          playBtn.textContent = '▶ 同步播放';
        }
      };

      const master = va || vb;
      master.addEventListener('timeupdate', () => {
        updateMeta();
        const t = master.currentTime;
        if (vb && va && !vb.paused && Math.abs(vb.currentTime - Math.min(t, vb.duration || t)) > 0.14) {
          vb.currentTime = Math.min(t, vb.duration || t);
        }
        scrub.value = String(Math.min(1000, Math.round((t / maxDur) * 1000)));
        timeOut.textContent = `${num(t, 1)}s / ${num(maxDur, 1)}s`;
      });
      master.addEventListener('ended', () => { playBtn.textContent = '▶ 重新播放'; });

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
                  const ctxId = `${r.model_family}__${r.benchmark.toLowerCase().replaceAll('-', '_')}`;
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
                      <a class="watch-pill" href="#leaderboard?ctx=${encodeURIComponent(ctxId)}">查看榜单</a>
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
        fp16: {label: 'FP16 基线', n: 100, success: 90, sr: 0.90, query_p50_ms: 120.0, peak_vram_mib: 14200.0},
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
      checkpoint: '/workspace/emb_env/checkpoints/LIBERO-Long-Pro',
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
    {file: '*.safetensors / *.pt', tag: '必需', desc: '视觉编码器、语言主干与动作头权重分片（支持多文件分片自动拼装）。', filename: 'directory_tree.txt', code: 'LIBERO-Long-Pro/\n├── config.json\n├── preprocessor_config.json\n├── tokenizer.model\n├── tokenizer_config.json\n├── dataset_statistics.json\n├── model-00001-of-00004.safetensors\n└── model-00004-of-00004.safetensors\n'}
  ],
  quant: [
    {file: '@register_method(...)', tag: '核心入口', desc: '声明量化方法唯一 ID、目标权重位宽 w_bit 与存储格式，上传后立即可在新建评测中勾选。', filename: TEMPLATES.quant[0], code: TEMPLATES.quant[1]},
    {file: 'QuantSpec 参数约定', tag: '接口契约', desc: '统一传入 group_size、keep_bf16 高精度保留层集合与自定义扩展参数。', filename: 'quant_spec_doc.py', code: '# spec 字段结构：\n# spec.group_size: int = 128\n# spec.keep_bf16: set[str]  # 命中集合的层自动跳过低比特替换，保留原 BF16\n# calib_inputs: Tensor | None  # 512 帧校准激活输入（免校准方法为 None）\n'},
    {file: 'forward() 数值契约', tag: 'Doctor 校验', desc: '输出张量 dtype 与 shape 须与原 nn.Linear 一致，体检模块将自动校验真核与模拟量化 MAE。', filename: TEMPLATES.quant[0], code: TEMPLATES.quant[1]}
  ],
  adapter: [
    {file: 'PolicySpec 元数据', tag: '必需', desc: '声明相机视角名称、图像分辨率、chunk_size、重规划步数与夹爪二值化约定。', filename: TEMPLATES.model[0], code: TEMPLATES.model[1]},
    {file: 'quantization_roots()', tag: '必需', desc: '返回允许统一量化器递归扫描并替换 nn.Linear 的根模块字典。', filename: TEMPLATES.model[0], code: TEMPLATES.model[1]},
    {file: '跨环境 WebSocket 远程策略', tag: '可选异构', desc: '针对依赖冲突的独立环境（如 π0 / GR00T），无需合并依赖，直接以 --model remote 评测。', filename: 'remote_policy_note.sh', code: '# 在模型自身 Conda 环境中启动策略推理端：\npython -m embodiq.remote.serve_policy --port 8000 --checkpoint /path/to/ckpt\n\n# 在 EmbodiQ 中直接发起同初态闭环评测：\nembodiq evaluate --model remote --remote-url ws://127.0.0.1:8000 --suite libero_10\n'}
  ],
  report: [
    {file: 'closed_loop_v1 顶层与 groups', tag: '必需', desc: '声明模型、基准、硬件设备、seed 以及各精度方案的样本数 n、成功数与耗时显存。', filename: TEMPLATES.report[0], code: TEMPLATES.report[1]},
    {file: 'paired_comparisons 四格计数', tag: '必需', desc: '提供同初态 n11 / n10 / n01 / n00 计数（四项之和须严格等于 n），自动触发 95% 二项门控。', filename: TEMPLATES.report[0], code: TEMPLATES.report[1]}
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

  $('contract-copy').onclick = async () => {
    await navigator.clipboard?.writeText(previewText);
    $('contract-copy').textContent = '✓ 已复制';
    setTimeout(() => { $('contract-copy').textContent = '复制内容'; }, 1200);
  };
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
  const isCkpt = mode === 'checkpoint';
  $('integrate-checkpoint-pane').hidden = !isCkpt;
  $('upload').hidden = isCkpt;
  if (!isCkpt) {
    const kindMap = {quant: 'method', adapter: 'model', report: 'report', recipe: 'recipe'};
    $('kind').value = kindMap[mode] || 'method';
    syncUploadAccept();
  }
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
      <thead><tr><th>目录名（点击右侧预览结构）</th><th>识别架构</th><th class="num">权重体积</th><th>契约校验详情</th><th class="num">操作</th></tr></thead>
      <tbody>${items.map((it, idx) => `<tr data-preview-scan="${idx}" class="click-ptr">
        <td><code>${esc(it.name)}</code></td>
        <td><span class="neutral-tag">${esc(it.family)}</span></td>
        <td class="num">${num(it.size_gib, 2)} GiB</td>
        <td><span class="gate-icon ${it.ready ? 'pass' : 'warn'}">${it.ready ? '✓' : '?'}</span> ${esc(it.detail)}</td>
        <td class="num">${
          it.registered
            ? '<span class="good-txt">✓ 已注册</span>'
            : it.ready
              ? `<button type="button" class="primary-btn" data-reg-idx="${idx}">零拷贝注册</button>`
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

/* Plugin / Report / Recipe Upload (P0 bug fixed: explicit $('upload-submit') selector!) */
const uploadForm = $('upload'), fileInput = $('file'), uploadSubmit = $('upload-submit');
function syncUploadAccept() {
  const k = $('kind').value;
  fileInput.accept = k === 'report' ? '.json,.jsonl' : k === 'recipe' ? '.json' : '.py';
  fileInput.value = '';
  uploadSubmit.disabled = true;
  $('upload-status').textContent = '';
}
$('kind').onchange = syncUploadAccept;
fileInput.onchange = () => {
  const f = fileInput.files?.[0];
  const exts = fileInput.accept.split(',');
  const ok = Boolean(f && exts.some(ext => f.name.toLowerCase().endsWith(ext)));
  $('upload-status').textContent = f && !ok ? `请选择 ${fileInput.accept} 格式文件` : '';
  uploadSubmit.disabled = readOnly || !ok;
};
uploadForm.onsubmit = async e => {
  e.preventDefault();
  if (readOnly || uploadSubmit.disabled) return;
  const f = fileInput.files?.[0];
  if (!f) return;
  uploadSubmit.disabled = true;
  const st = $('upload-status');
  try {
    const content = await f.text();
    if (!content.trim()) throw new Error('文件内容为空');
    if (/\.json$/i.test(f.name)) {
      const parsed = JSON.parse(content);
      if ($('kind').value === 'recipe') {
        if (!Array.isArray(parsed.keep_bf16)) throw new Error('配方 JSON 须包含 keep_bf16 数组字段');
        const saved = await api('recipes', {...parsed, name: f.name});
        st.textContent = `✓ 已注册混合精度配方 ${saved.name}（保留 ${saved.n_layers} 层）`;
        fileInput.value = '';
        await refreshAssetsList();
        return;
      }
    }
    if (/\.jsonl$/i.test(f.name)) {
      content.split(/\r?\n/).filter(s => s.trim()).forEach((line, idx) => {
        try { JSON.parse(line); }
        catch { throw new Error(`第 ${idx + 1} 行 JSONL 语法错误`); }
      });
    }
    const saved = await api('plugins', {name: f.name, content});
    fileInput.value = '';
    st.textContent = `✓ 已注册 ${saved.path || f.name}`;
    caps = await api('capabilities');
    boardData = null;
    await refreshAssetsList();
  } catch (err) {
    st.textContent = err instanceof SyntaxError ? 'JSON 语法校验未通过，请检查括号与逗号' : err.message;
    uploadSubmit.disabled = false;
  }
};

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

async function loadAssetsView(query, rev) {
  $('scan-btn').disabled = readOnly;
  $('scan-path').disabled = readOnly;
  folderInput.disabled = readOnly;
  fileInput.disabled = readOnly;
  $('kind').disabled = readOnly;

  const mode = query.get('mode') || integrateMode || 'checkpoint';
  setIntegrateMode(CONTRACT_SPECS[mode] ? mode : 'checkpoint');
  await refreshAssetsList();
  if (rev !== routeRevision) return;
  if (!readOnly && !lastScannedModels.length) await scanLocalModels();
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
    methods: fd.getAll('methods'),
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
    est.textContent = '请至少勾选 1 个模型、1 种量化方案、1 个任务集与 1 张计算显卡。';
    return;
  }
  if (body.recipe && !body.methods.some(m => m.includes('mixed')) &&
      all('#methods input:enabled').some(i => i.value.includes('mixed'))) {
    est.textContent = '指定 keep_bf16 配方时，请勾选混合精度方法（RTN · 混合精度配方）。';
    return;
  }
  est.textContent = '正在校验评测计划与阶段规模…';
  try {
    const plan = await api('preview', body);
    if (seq !== previewSeq) return;
    const mins = plan.estimated_seconds ? Math.max(1, Math.round(plan.estimated_seconds / 60)) : null;
    est.innerHTML = `
      <div>总计评测：<strong class="tnum">${num(plan.episodes, 0)} 回合</strong>（${num(plan.total_stages, 0)} 个执行阶段）</div>
      <div class="mt-4">并行算力：<strong class="tnum">${body.gpus.length} 张 GPU</strong> 独占分片调度${mins ? ` · 预计约 ${mins} 分钟` : ''}</div>
    `;
    createSubmit.disabled = false;
  } catch (err) {
    if (seq === previewSeq) est.textContent = err.message;
  }
}

async function populateCreateDrawer(prefill = null) {
  createSubmit.disabled = true;
  if (gpuPollTimer) { clearInterval(gpuPollTimer); gpuPollTimer = null; }
  const [{recipes}, devices] = await Promise.all([api('recipes'), api('gpus')]);

  const availMethods = unique([...Object.keys(caps.methods || {}), ...(caps.quant_methods || [])]);
  const cfgMap = {models: caps.models || [], methods: availMethods, suites: caps.suites || []};

  for (const key of CHOICE_GROUPS) {
    const list = cfgMap[key];
    const want = prefill?.[key.slice(0, -1)];
    byId(key).innerHTML = list.map((val, idx) => {
      const pending = key === 'methods' && caps.methods?.[val] && caps.methods[val] !== 'ready';
      const checked = !pending && (want ? (val === want || (key === 'methods' && val === 'fp16')) : idx === 0);
      const label = key === 'methods' ? prettyMethod(val) : val;
      return `<label class="choice-pill">
        <input type="checkbox" name="${key}" value="${esc(val)}" ${pending ? 'disabled' : checked ? 'checked' : ''}>
        <span>${esc(label)}${pending ? ' (未就绪)' : ''}</span>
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
  let anyChecked = false;
  for (const box of all('#gpus input[name="gpus"]')) {
    const m = latestGpuMems.get(Number(box.value));
    if (m && m.free_gib >= reqGib) {
      box.checked = true;
      anyChecked = true;
    }
  }
  if (!anyChecked && gpuList.length && [...latestGpuMems.values()].every(v => v === null)) {
    const first = $('gpus').querySelector('input[name="gpus"]');
    if (first) first.checked = true;
  }

  if (readOnly) {
    for (const el of createForm.elements) el.disabled = true;
    $('estimate').textContent = '只读快照模式不可提交任务；在服务器启动 embodiq web 后即可运行。';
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
    openCreateDrawer(createPrefill);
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
  for (const banner of all('.snapshot, .readonly')) banner.hidden = !readOnly;
  caps = await api('capabilities');
  refreshTopGpuStatus();
  window.addEventListener('hashchange', route);
  await route();
}

boot().catch(err => notice(err.message));
