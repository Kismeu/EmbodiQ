'use strict';

const $ = id => document.getElementById(id);
const byId = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const readOnly = Boolean(window.EMBODIQ_DEMO?.read_only);
const esc = value => String(value ?? '—').replaceAll('&', '&amp;').replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');
const num = (n, decimals = 1) => Number.isFinite(n) ? n.toLocaleString('en-US', {
  maximumFractionDigits: decimals, minimumFractionDigits: decimals
}) : '—';
const percent = v => Number.isFinite(v) ? num(v * 100, 2) + '%' : '—';
const option = (value, label = value) => `<option value="${esc(value)}">${esc(label)}</option>`;
const empty = message => `<p class="empty">${esc(message)}</p>`;
const unique = list => [...new Set(list)];
let caps, revision = 0;

// Display names only. Keep the original IDs in API requests, links and downloads.
const methodNames = {
  fp16: 'FP16 基线', bf16: 'BF16 基线', fp_fp: 'FP16 基线',
  rtn: 'Uniform RTN (W4G128)', rtn_uniform: 'Uniform RTN (W4G128)',
  rtn_mixed: 'RTN W4 + 混合精度配方',
  rtn_fine_5pct: 'RTN W4 + 跨层交互选层 (5% BF16)',
  rtn_isolated_5pct: 'RTN W4 + 单层敏感度选层 (5% BF16)',
  gptq: 'GPTQ (W4G128)', gptq_512: 'GPTQ (W4G128)',
  awq: 'AWQ (W4G128)', awq_512: 'AWQ (W4G128)',
  fp8: 'FP8 (E4M3)', smoothquant: 'SmoothQuant (W8A8)',
  smoothquant_dynamic: 'SmoothQuant 动态 (W8A8)', smoothquant_static: 'SmoothQuant 静态 (W8A8)',
  smoothquant_guarded_5pct: 'SmoothQuant (W8A8)', smoothquant_guarded_512: 'SmoothQuant (W8A8)',
  smoothquant_fine_5pct: 'SmoothQuant + 跨层交互选层 (5% BF16)',
  rtn_tinygemm: 'RTN W4 · TinyGEMM 打包核', rtn_triton: 'RTN W4 · Triton 融合核',
  smoothquant_int8: 'SmoothQuant · INT8 算子', fp8_e4m3fn: 'FP8 · E4M3FN 算子'
};
const tierLabels = {
  datacenter_ref: '数据中心参考显卡（非端侧边缘芯片）',
  edge: '端侧边缘计算设备',
  unknown: '未标注硬件级别'
};
const validationLabels = {
  VALID: '同初态逐局校验通过',
  INVALID: '初态或样本数不匹配',
  UNPAIRED: '无同初态逐局对照'
};
const prettyTier = v => tierLabels[v] || v || '—';
const prettyValidation = v => validationLabels[v] || v || '—';
function prettyMethod(id, label) {
  if (label?.trim() && label !== id) return label;
  if (!id) return '—';
  if (id.includes(' ')) return id;
  return methodNames[id] || id.replaceAll('_', ' ').toUpperCase();
}
const methodLabel = r => prettyMethod(r.method_id, r.method_label);
function prettyScene(id) {
  const steps = id.match(/rollout_(\d+)steps/);
  if (steps) return `闭环 ${steps[1]} 步采样`;
  const names = {calibration: '校准集', heldout: '验证集', wrist: '腕部相机',
    long_fp: 'LIBERO-Long 闭环采样帧', liberoplus_fp: 'LIBERO-Plus 扰动闭环采样帧',
    openvla_long_fp: 'OpenVLA-7B LIBERO-Long 闭环采样帧',
    bread_global: '面包任务 · 全局相机', bread_wrist: '面包任务 · 腕部相机'};
  return names[id] || id.replaceAll('_', ' ').toUpperCase();
}

async function api(path, body) {
  const response = await fetch('/api/' + path, body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Embodiq-Token': caps.csrf_token},
    body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败（${response.status}）`);
  return data;
}

function notice(message = '') {
  $('notice').textContent = message;
  $('notice').hidden = !message;
}

function table(headers, rows) {
  return `<div class="scroll"><table><thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function facts(items) {
  return `<dl>${Object.entries(items).map(([key, value]) =>
    `<div><dt>${key}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>`;
}

function badge(label, tone = '', tip = '') {
  return `<span class="badge ${esc(tone)}"${tip ? ` title="${esc(tip)}"` : ''}>${esc(label)}</span>`;
}

function rate(value, n, ci, unit = '%', upper = null) {
  if (!Number.isFinite(value)) return '—';
  const interval = ci ? ci.map(v => num(v * 100, 2)).join(' ~ ') :
    Number.isFinite(upper) ? '单侧 ≤ ' + percent(upper) : '未提供';
  const sign = unit !== '%' && value > 0 ? '+' : '';
  return `<div class="rate"><span class="estimate">${sign}${num(value * 100, 2)}${unit} <span class="sample">n=${esc(n)}</span></span>
    <small>95% CI <span>${interval}${ci && unit === '%' ? '%' : ''}</span></small></div>`;
}

const latency = row => row.kernel?.p95_ms ?? row.query_p50_ms;
const memory = row => row.kernel?.peak_vram_mib ?? row.peak_vram_mib ?? row.weights_mib;
const memoryTag = row => row.kernel?.peak_vram_mib != null ? '核实测峰值' : row.peak_vram_mib != null ? '闭环峰值' : row.weights_mib != null ? '权重体积' : '';
const success = row => rate(row.sr, row.n, row.ci95);
const invalid = row => row.paired?.gate?.status === 'invalid' || row.provenance?.validation_status === 'INVALID';
const delta = pair => rate(pair?.delta_sr, pair?.n, pair?.delta_ci95, ' 点');
function regression(row) {
  if (row.is_baseline) return '—（基线）';
  const gate = row.paired?.gate;
  return invalid(row) ? '—' : rate(gate?.crr, gate?.n_fp_ok, gate?.ci95, '%', gate?.ucb95);
}
const activeRiskLimit = () => Number(filters?.elements?.risk_limit?.value || board?.risk_limit || 0.05);
const riskHeader = '退化门控判定';
function minZeroEpisodes(limit) {
  return Math.ceil(Math.log(0.05) / Math.log(1 - limit));
}
function riskInfo(row) {
  const gate = row.paired?.gate;
  const limPct = Math.round((gate?.limit || activeRiskLimit()) * 100);
  const n = gate?.n_fp_ok;
  const lost = `${row.paired?.n10}/${n}`;
  const ucbTxt = Number.isFinite(gate?.ucb95) ? `，95% 单侧上界 ${percent(gate.ucb95)}` : '';
  switch (invalid(row) ? 'invalid' : gate?.status) {
    case 'baseline': return ['FP16 基线', '', '原版全精度对照基线'];
    case 'pass': return [`低风险 (≤${limPct}%)`, 'pass', `原任务退化 ${lost} 局${ucbTxt}，点估计与 95% 置信上界均 ≤ ${limPct}%`];
    case 'fail': return [`退化超 ${limPct}%`, 'fail', `原版 FP16 能成功的任务里，量化后弄坏了 ${lost} 局（超 ${limPct}% 容忍线）`];
    case 'insufficient': return ['局数不足判定', 'warn', `退化 ${lost} 局${ucbTxt}：点估计虽未超 ${limPct}%，但总成功局数尚不足以给出 95% 统计把握（零退化至少需 ${minZeroEpisodes(limPct / 100)} 个 FP16 成功局）`];
    default: return ['无逐局对照', '', '缺少同任务同初态的 FP16 逐局对照记录，无法计算原任务退化率'];
  }
}
const risk = row => badge(...riskInfo(row));

// The API supplies all estimates, intervals, paired counts and risk decisions.
const columns = [
  ['模型', r => r.model], ['数据集', r => r.benchmark], ['实验 / 日期', r => r.provenance?.date],
  ['量化方法', methodLabel],
  ['精度/范围', r => r.precision], ['成功率 (n · 95% CI)', r => r.sr],
  ['相对 FP16', r => invalid(r) ? null : r.paired?.delta_sr],
  ['原任务退化率', r => r.is_baseline ? null : r.paired?.gate?.crr, '基线成功、量化后失败的回合数，除以基线成功的回合数。'],
  ['单步耗时 (ms)', latency], ['峰值显存 (MiB)', memory], [riskHeader, r => riskInfo(r)[0]]
];
let board, referenceRows, sortKey = -1, direction = 1, budgeted = false, filterTimer;
const filters = $('filters');
const filterKeys = {benchmark: 'benchmarks', model: 'models', hardware: 'hardware', method: 'methods'};

const palette = getComputedStyle(document.documentElement);
const blue = palette.getPropertyValue('--accent').trim();
const graphite = palette.getPropertyValue('--graphite').trim();
const coral = palette.getPropertyValue('--fail').trim();
const barColor = r => r.is_baseline ? graphite : r.paired?.gate?.status === 'fail' ? coral : blue;
const shortName = r => [r.model, r.benchmark, methodLabel(r)].join(' · ');
const compactPercent = value => percent(value).replace(/\.?0+%$/, '%');
const compactRate = r => compactPercent(r.sr);
const ciText = r => r.ci95 ? r.ci95.map(percent).join('–') : '未提供';
const rateText = r => `${compactRate(r)} (n=${r.n})   95% CI ${ciText(r)}`;

// Pick records by their reported values. Ties keep API order, independent of table sorting.
function summaryValue(rows, get, format, order = 1) {
  const [first] = rows.filter(r => Number.isFinite(get(r))).sort((a, b) => order * (get(a) - get(b)));
  if (!first) return '<strong>—</strong><small>暂无数据</small>';
  const tied = rows.filter(r => get(r) === get(first));
  const title = tied.map(r => shortName(r) + ' · ' + rateText(r)).join('\n');
  const note = tied.length > 1 ? `<span class="tie">并列 ${tied.length} 条</span>` : '';
  return `<div title="${esc(title)}">${format(first)}<small>${note}${esc(methodLabel(first))}</small></div>`;
}

function renderSummary(rows) {
  const models = unique(rows.map(r => r.model)).length;
  const benchmarks = unique(rows.map(r => r.benchmark)).length;
  $('summary-count').innerHTML = `<strong>${rows.length}</strong> 条<small>${models} 模型 / ${benchmarks} 数据集</small>`;
  $('summary-success').innerHTML = summaryValue(rows, r => r.sr,
    r => `<strong>${compactRate(r)}</strong> (n=${esc(r.n)})
      <span class="summary-ci">95% CI ${r.ci95 ? r.ci95.map(compactPercent).join('–') : '未提供'}</span>`, -1);
  $('summary-latency').innerHTML = summaryValue(rows, latency,
    r => `<strong>${num(latency(r))}</strong> ms · ${r.kernel?.p95_ms != null ? '核 P95' : '查询 P50'}`);
  $('summary-memory').innerHTML = summaryValue(rows, memory, r => `<strong>${num(memory(r))}</strong> MiB`);
}

function renderRows() {
  const rows = [...board.entries];
  if (sortKey >= 0) {
    const get = columns[sortKey][1];
    rows.sort((a, b) => {
      const x = get(a), y = get(b);
      if (x == null || y == null) return Number(x == null) - Number(y == null);
      return direction * (typeof x === 'number' ? x - y : x.localeCompare(y, 'zh-CN'));
    });
  }
  $('scores').tHead.innerHTML = '<tr>' + columns.map(([title, , tip], i) => {
    const active = sortKey === i;
    const sort = active ? (direction === 1 ? 'ascending' : 'descending') : 'none';
    const label = title.replace(' (', ' <wbr>(').replace('95% CI', '95%&nbsp;CI');
    return `<th aria-sort="${sort}"><button data-sort="${i}" ${tip ? `title="${tip}"` : ''}>${label}
      <span aria-hidden="true">${active ? (direction === 1 ? '↑' : '↓') : '↕'}</span></button></th>`;
  }).join('') + '<th>详情</th></tr>';
  $('scores').tBodies[0].innerHTML = rows.map(r => `<tr>
    <td title="${esc(r.hardware)}">${esc(r.model)}</td><td>${esc(r.benchmark)}</td>
    <td class="experiment" title="${esc(r.provenance?.date)}">n=${esc(r.n)} · ${esc(r.provenance?.date?.slice(5, 10))}
      ${r.is_primary === false ? '<small class="old-version">[旧版]</small>' : ''}</td>
    <td>${esc(methodLabel(r))}${r.protocol_note ? `<small class="proto-note">${esc(r.protocol_note)}</small>` : ''}</td><td>${esc(r.precision)}</td>
    <td class="meter" style="--fill:${percent(r.sr)};--bar:${barColor(r)}">${success(r)}</td>
    <td>${invalid(r) ? '—' : delta(r.paired)}</td><td>${regression(r)}</td>
    <td>${num(latency(r))}<small>${r.kernel?.p95_ms != null ? '核 P95' : r.query_p50_ms != null ? '查询 P50' : ''}</small></td>
    <td title="${r.kernel ? esc(r.kernel.kernel_id) : '闭环实测显存'}">${num(memory(r))}${memoryTag(r) ? `<small>${memoryTag(r)}</small>` : ''}</td>
    <td>${risk(r)}</td>
    <td><a class="detail" href="#runs?report=${encodeURIComponent(r.report_id)}">详情</a></td>
  </tr>`).join('') || `<tr><td colspan="${columns.length + 1}">${empty('没有符合条件的记录，请调整筛选或预算。')}</td></tr>`;
  $('count').textContent = rows.length + ' 条';
}

$('scores').tHead.onclick = event => {
  const button = event.target.closest('button');
  if (!button) return;
  const key = Number(button.dataset.sort);
  direction = key === sortKey ? -direction : (key < 5 ? 1 : -1);
  sortKey = key;
  renderRows();
  $('scores').parentElement.scrollTop = 0;
  $('scores').tHead.querySelector(`[data-sort="${key}"]`).focus({preventScroll: true});
};

function applyClientRiskGate(rows, lim) {
  return rows.map(r => {
    if (!r.paired?.gate || r.is_baseline || r.paired.gate.status === 'invalid') return r;
    const g = {...r.paired.gate, limit: lim};
    if (Number.isFinite(g.crr)) {
      g.status = g.crr > lim ? 'fail' : (Number.isFinite(g.ucb95) && g.ucb95 <= lim ? 'pass' : 'insufficient');
    }
    return {...r, paired: {...r.paired, gate: g}};
  });
}

async function loadBoard(query, version) {
  for (const input of filters.querySelectorAll('input[type=number]')) input.value = query.get(input.name) || '';
  filters.elements.include_superseded.checked = query.get('include_superseded') === '1';
  const limStr = query.get('risk_limit') || '0.05';
  filters.elements.risk_limit.value = ['0.02', '0.05', '0.10'].includes(limStr) ? limStr : '0.05';
  const lim = Number(filters.elements.risk_limit.value);
  const scope = new URLSearchParams(query);
  scope.delete('max_vram_mib');
  scope.delete('max_latency_ms');
  const hasBudget = (query.has('max_vram_mib') || query.has('max_latency_ms'));
  scope.delete('method');
  const getBoard = params => api('leaderboard' + (params.size ? '?' + params : ''));
  const [filtered, context] = await Promise.all([getBoard(query), scope.toString() === query.toString() ? null : getBoard(scope)]);
  if (version !== revision) return;
  filtered.entries = applyClientRiskGate(filtered.entries, lim);
  const ctxEntries = applyClientRiskGate((context || filtered).entries, lim);
  board = filtered;
  referenceRows = ctxEntries;
  budgeted = hasBudget;
  $('superseded-toggle').hidden = !board.reports.some(r => r.is_primary === false) && !filters.elements.include_superseded.checked;
  const limPct = Math.round(lim * 100);
  $('risk-guide').textContent = `为什么要看原任务退化率？平均成功率差（ΔSR）会把“原版成功→量化失败（n10）”与“原版失败→量化碰巧成功（n01）”相互抵消。当前门控标准：原任务退化率及 95% 单侧置信上界均须 ≤ ${limPct}%（零退化下至少需 ${minZeroEpisodes(lim)} 个 FP16 成功局才能给出 95% 统计把握，避免小样本盲目判安全）。`;
  const labels = new Map(referenceRows.map(r => [r.method_id, r.method_label]));
  for (const [name, key] of Object.entries(filterKeys)) {
    const select = filters.elements[name];
    select.innerHTML = option('', '全部') + board.filters[key].map(value =>
      option(value, name === 'method' ? prettyMethod(value, labels.get(value)) : value)).join('');
    select.value = query.get(name) || '';
  }
  $('generated').textContent = board.generated_at ? '数据生成于 ' + board.generated_at.slice(0, 10) : '';
  renderSummary(board.entries);
  setChartGroups();
  renderRows();
  $('scores').parentElement.scrollTop = 0;
  drawChart();
}

function applyFilters() {
  clearTimeout(filterTimer);
  if (!filters.reportValidity()) return;
  const query = new URLSearchParams([...new FormData(filters)].filter(([, value]) => value));
  history.replaceState(null, '', '#leaderboard' + (query.size ? '?' + query : ''));
  route();
}
filters.onchange = applyFilters;
filters.oninput = event => {
  if (event.target.type !== 'number') return;
  clearTimeout(filterTimer);
  filterTimer = setTimeout(applyFilters, 300);
};
filters.onsubmit = event => { event.preventDefault(); applyFilters(); };
filters.onreset = event => {
  event.preventDefault();
  for (const field of filters.elements) {
    if (field.type === 'checkbox') field.checked = false;
    else if (field.name === 'risk_limit') field.value = '0.05';
    else if (field.name) field.value = '';
  }
  applyFilters();
};

// One SVG surface. The group picker affects only the success chart.
const groupPicker = $('chart-group');
let chart, chartType = 'success';
const observer = new ResizeObserver(entries => {
  for (const {target} of entries) {
    if (target.clientWidth) echarts.getInstanceByDom(target)?.resize();
  }
});

function setChartGroups() {
  const groups = new Map();
  for (const row of board.entries) {
    if (!groups.has(row.report_id)) groups.set(row.report_id, []);
    groups.get(row.report_id).push(row);
  }
  const meta = new Map(board.reports.map(r => [r.report_id, r]));
  groupPicker.innerHTML = [...groups.values()].map(rows => {
    const r = rows[0];
    const info = meta.get(r.report_id);
    const n = info?.min_n != null && info.min_n !== info.max_n ? info.min_n + '–' + info.max_n : r.n;
    const name = [r.model, r.benchmark, 'n=' + n, rows.length + ' 条', r.is_primary === false && '[旧版]'].filter(Boolean);
    return option(r.report_id, name.join(' · '));
  }).join('');
  if (groups.has(board.primary_report_id)) groupPicker.value = board.primary_report_id;
  if (groups.size > 1) groupPicker.add(new Option('全部分组 · ' + board.entries.length + ' 条', ''));
  groupPicker.disabled = groups.size < 2;
}
groupPicker.onchange = drawChart;

const ink = graphite, muted = '#64748B', teal = '#0891B2';
const grid = {left: 8, right: 26, top: 10, bottom: 6, containLabel: true};
const axis = {
  type: 'value', axisLabel: {color: muted, fontSize: 11}, axisTick: {show: false},
  axisLine: {show: false}, splitLine: {lineStyle: {color: '#E2E8F0', type: 'dashed'}}
};
const percentAxis = {...axis, min: 0, max: 1, interval: 0.2,
  axisLabel: {...axis.axisLabel, formatter: v => num(v * 100, 0) + '%'}};
const categoryAxis = {
  type: 'category', inverse: true, axisLine: {show: false}, axisTick: {show: false},
  axisLabel: {interval: 0, margin: 16, fontSize: 12, color: ink, overflow: 'truncate'}
};
const reference = (value, color = ink) => Number.isFinite(value) ? {
  symbol: 'none', silent: true, label: {show: false}, lineStyle: {color, type: 'dashed', width: 1.5},
  data: [{xAxis: value}]
} : undefined;
const key = (color, label, line = false) =>
  `<span><i style="--key:${color}" class="${line ? 'reference' : ''}"></i>${esc(label)}</span>`;
const rounded = {borderRadius: [2, 5, 5, 2]};
// The API supplies both ends of each whisker. Draw them in the bar's own coordinate system.
function intervalMarks(rows, baselines, grouped) {
  return {
    type: 'custom', silent: true, z: 6, data: rows.map((r, i) => [r.sr, i]),
    renderItem({dataIndex: i}, api) {
      const r = rows[i], base = baselines.get(r.report_id);
      const [x, y] = api.coord([r.sr, i]);
      const children = [];
      if (grouped && base) {
        const [ref] = api.coord([base.sr, i]);
        const half = api.size([0, 1])[1] / 2;
        children.push({type: 'line', shape: {x1: ref, y1: y - half, x2: ref, y2: y + half},
          style: {stroke: ink, lineWidth: 1.5, lineDash: [4, 3]}});
      }
      if (r.ci95) {
        const [lo, hi] = r.ci95.map(v => api.coord([v, i])[0]);
        const segs = [
          {x1: lo, y1: y, x2: hi, y2: y},
          {x1: lo, y1: y - 4, x2: lo, y2: y + 4},
          {x1: hi, y1: y - 4, x2: hi, y2: y + 4},
        ];
        for (const shape of segs) children.push({type: 'line', shape, style: {stroke: 'rgba(255,255,255,.78)', lineWidth: 3}});
        for (const shape of segs) children.push({type: 'line', shape, style: {stroke: ink, lineWidth: 1.25}});
        children.push({type: 'circle', shape: {cx: x, cy: y, r: 3}, style: {fill: 'white', stroke: ink, lineWidth: 1.3}});
      }
      return {type: 'group', children};
    }
  };
}

function successChart() {
  const id = groupPicker.value;
  const rows = board.entries.filter(r => (!id || r.report_id === id) && Number.isFinite(r.sr));
  const baselines = new Map(referenceRows.filter(r => r.is_baseline).map(r => [r.report_id, r]));
  const base = baselines.get(id);
  const grouped = !id && groupPicker.options.length > 1;
  const heading = (text, position) => ({type: 'text', top: 5, ...position,
    style: {text, font: '12px system-ui', fill: muted}});
  const legend = [key(blue, '量化方法')];
  if (rows.some(r => r.paired?.gate?.status === 'fail')) legend.push(key(coral, `退化超 ${Math.round(activeRiskLimit() * 100)}%`));
  if (base || grouped && baselines.size) legend.push(key(ink, 'FP16 基线', true));
  return {
    caption: '横条越长，成功率越高，细线表示 95% 置信区间。',
    legend: legend.join(''),
    height: rows.length && Math.max(196, rows.length * 27 + 36),
    option: {
      grid: {...grid, top: 6, right: 254, bottom: 3},
      xAxis: {...percentAxis, position: 'top', axisLabel: {...percentAxis.axisLabel, margin: 12}},
      yAxis: {...categoryAxis, data: rows.map(r => grouped ? shortName(r) : methodLabel(r)),
        axisLabel: {...categoryAxis.axisLabel, width: grouped ? 310 : 186}},
      graphic: [heading(grouped ? '模型 · 数据集 · 方法' : '量化方法', {left: 8}),
        heading('成功率 (n)', {right: 156}), heading('95% CI', {right: 12})],
      tooltip: {trigger: 'axis', axisPointer: {type: 'shadow', shadowStyle: {color: '#2563EB0A'}},
        formatter: ([{dataIndex: i}]) => {
          const r = rows[i], ref = baselines.get(r.report_id);
          return [shortName(r), rateText(r), ref && !r.is_baseline && 'FP16  ' + rateText(ref),
            riskInfo(r)[0]].filter(Boolean).join('\n');
        }},
      series: [{
        type: 'bar', barMaxWidth: 14, showBackground: true, backgroundStyle: {...rounded, color: '#F1F5F9'},
        data: rows.map(r => ({value: r.sr, itemStyle: {color: barColor(r)}})), itemStyle: rounded,
        label: {
          show: true, position: 'right', formatter: ({dataIndex: i}) => {
            const r = rows[i];
            return `{sr|${compactRate(r)}} {n|(n=${r.n})}{ci|${ciText(r)}}`;
          },
          rich: {
            sr: {width: 55, align: 'right', color: ink, fontWeight: 650, fontSize: 13},
            n: {width: 55, color: muted, fontSize: 11},
            ci: {width: 112, align: 'right', color: muted, fontSize: 12}
          }
        },
        labelLayout: () => ({x: $('chart').clientWidth - 238, align: 'left', verticalAlign: 'middle'}),
        markLine: reference(base?.sr)
      }, intervalMarks(rows, baselines, grouped)]
    }
  };
}

function scatterChart() {
  const {method, max_latency_ms, max_vram_mib} = filters.elements;
  const rows = referenceRows.filter(r => (!method.value || r.method_id === method.value) && latency(r) != null && r.sr != null);
  const matches = new Set(board.entries.map(r => r.id));
  const points = rows.map(r => {
    const fits = matches.has(r.id);
    const color = barColor(r);
    return {
      value: [latency(r), r.sr, memory(r)], name: methodLabel(r),
      symbolSize: memory(r) == null ? 11 : Math.min(42, Math.sqrt(memory(r)) / 3),
      itemStyle: {color: memory(r) == null ? 'white' : color, borderColor: color, borderWidth: 1.5,
        opacity: fits ? 0.8 : 0.14},
      label: {show: fits}
    };
  });
  // Leave room for neighbouring bubbles as well as other labels.
  function placeLabel({rect, labelRect, dataIndex}) {
    const y = rect.y + rect.height / 2;
    const start = rect.x - 6, end = rect.x + rect.width + 6;
    let left = start - 42, right = chart.getWidth() - end - 4;
    for (const point of points) {
      const [px, py] = chart.convertToPixel({seriesIndex: 0}, point.value);
      const radius = point.symbolSize / 2 + 3;
      if (Math.abs(py - y) > radius + labelRect.height / 2) continue;
      if (px > rect.x + rect.width) right = Math.min(right, px - radius - end);
      if (px < rect.x) left = Math.min(left, start - px - radius);
    }
    const before = left > right && (rows[dataIndex].is_baseline || right < labelRect.width);
    return {x: before ? start : end, y, align: before ? 'right' : 'left', verticalAlign: 'middle',
      width: Math.max(0, Math.min(labelRect.width + 5, before ? left : right)), hideOverlap: true};
  }
  const limit = max_latency_ms.valueAsNumber;
  const budget = [max_latency_ms.value && '≤ ' + max_latency_ms.value + ' ms',
    max_vram_mib.value && '≤ ' + max_vram_mib.value + ' MiB'].filter(Boolean).join(' · ');
  return {
    caption: '越靠左上，耗时越低、成功率越高，气泡越大表示峰值显存越高，空心点缺少峰值实测。',
    legend: budgeted ? key(blue, '预算内 ' + budget) + key('#DBEAFE', '预算外') :
      key(graphite, 'FP16 基线') + key(blue, '量化方法') + key(coral, `退化超 ${Math.round(activeRiskLimit() * 100)}%`),
    height: rows.length && 338,
    option: {
      grid: {...grid, top: 36, right: 44, bottom: 38},
      xAxis: {...axis, name: '单步耗时 (ms)', nameLocation: 'middle', nameGap: 28},
      yAxis: {...percentAxis, name: '成功率'},
      tooltip: {formatter: ({value: [x, y]}) => rows.filter(r => latency(r) === x && r.sr === y)
        .map(r => `${shortName(r)}\n${rateText(r)}\n${r.kernel?.p95_ms != null ? '核 P95' : '查询 P50'} ${num(x)} ms · 峰值 ${num(memory(r))} MiB`).join('\n\n')},
      series: [{
        type: 'scatter', data: points, emphasis: {scale: 1.2},
        label: {color: ink, formatter: '{b}', fontSize: 11, overflow: 'truncate'},
        labelLayout: placeLabel, markLine: reference(limit, blue),
        markArea: Number.isFinite(limit) ? {silent: true, itemStyle: {color: '#2563EB0D'},
          data: [[{xAxis: 0}, {xAxis: limit}]]} : undefined
      }]
    }
  };
}

function kernelChart() {
  const {hardware, model} = filters.elements;
  const families = new Set(referenceRows.map(r => r.model_family));
  const rows = board.kernels.filter(k => (!hardware.value || k.device === hardware.value) &&
    (!model.value || k.model === model.value || families.has(k.model_family)));
  const multiModel = new Set(rows.map(k => k.model)).size > 1;
  const isBase = k => /^(bf16|fp16)$/i.test(k.kernel_id);
  const base = multiModel ? null : rows.find(isBase);
  const label = k => {
    const m = isBase(k) ? 'FP16 / BF16 基线' : prettyMethod(k.kernel_id, k.label);
    return multiModel ? `${k.model} · ${m}` : m;
  };
  const metrics = [['P50 (ms)', 'p50_ms', blue], ['P95 (ms)', 'p95_ms', '#93C5FD'], ['峰值显存 (MiB)', 'peak_vram_mib', teal]];
  return {
    caption: '左侧比较单步耗时，右侧比较峰值显存，虚线标出基线的中位耗时和峰值显存。',
    legend: metrics.map(([name, , color]) => key(color, name)).join('') + (base ? key(ink, 'FP16 / BF16 基线', true) : ''),
    height: rows.length && Math.max(220, rows.length * 58 + 44),
    option: {
      grid: [{...grid, right: '46%'}, {...grid, left: '61%', right: 58}],
      xAxis: [axis, {...axis, gridIndex: 1}],
      yAxis: [0, 1].map(index => ({...categoryAxis, gridIndex: index, show: !index,
        axisLabel: {...categoryAxis.axisLabel, show: !index}, data: rows.map(label)})),
      tooltip: {formatter: ({dataIndex: i}) => {
        const k = rows[i];
        return [label(k), k.device, ...metrics.map(([name, field]) => name + '  ' + num(k[field])),
          k.speedup_vs_fp16 != null && '相对基线加速  ' + num(k.speedup_vs_fp16, 2) + '×'].filter(Boolean).join('\n');
      }},
      series: metrics.map(([name, field, color], i) => ({
        name, type: 'bar', xAxisIndex: i === 2 ? 1 : 0, yAxisIndex: i === 2 ? 1 : 0,
        data: rows.map(k => k[field]), barMaxWidth: 14, itemStyle: {...rounded, color},
        label: {show: true, position: 'right', color: ink, formatter: p => num(p.value)},
        labelLayout: () => ({x: i === 2 ? $('chart').clientWidth - 51 : $('chart').clientWidth * .54 + 7,
          align: 'left', verticalAlign: 'middle'}),
        markLine: i !== 1 ? reference(base?.[field]) : undefined
      }))
    }
  };
}

function drawChart() {
  const host = $('chart');
  const spec = ({success: successChart, scatter: scatterChart, kernels: kernelChart})[chartType]();
  $('chart-caption').textContent = spec.caption;
  $('chart-key').innerHTML = spec.height ? spec.legend : '';
  groupPicker.hidden = chartType !== 'success' || !spec.height;
  host.setAttribute('aria-label', $('chart-tabs').querySelector('[aria-selected=true]').textContent.trim());
  host.parentElement.scrollTop = 0;
  host.parentElement.scrollLeft = 0;
  host.style.height = (spec.height || 120) + 'px';
  if (!spec.height) {
    chart?.dispose();
    chart = null;
    host.innerHTML = empty('当前条件下没有可绘制的数据。');
    return;
  }
  if (!chart) {
    host.replaceChildren();
    chart = echarts.init(host, null, {renderer: 'svg'});
    observer.observe(host);
  }
  chart.resize();
  chart.setOption({
    animation: false, textStyle: {fontFamily: 'system-ui, sans-serif', color: ink},
    ...spec.option, tooltip: {renderMode: 'richText', confine: true, backgroundColor: '#0F172A',
      borderWidth: 0, padding: 12, textStyle: {fontSize: 12, color: '#fff', lineHeight: 20}, ...spec.option.tooltip}
  }, true);
}

function selectTab(id, active) {
  for (const tab of byId(id).children) tab.setAttribute('aria-selected', tab === active);
}
for (const tab of $('chart-tabs').children) {
  tab.onclick = () => {
    selectTab('chart-tabs', tab);
    chartType = tab.dataset.chart;
    if (board) drawChart();
  };
}

// Evaluation configuration
const createForm = $('create-form');
const submit = createForm.querySelector('button');
const groups = ['models', 'methods', 'suites'];
let savedRecipe, previewVersion = 0, submitting = false;

function selection() {
  const fields = new FormData(createForm);
  const name = fields.get('name').trim();
  const gpus = fields.getAll('gpus').map(Number).filter(Number.isFinite);
  return {
    ...Object.fromEntries(groups.map(key => [key, fields.getAll(key)])),
    profile: 'formal', gpus, wait_seconds: 0,
    ...(name && {name}), record: fields.get('record'), recipe: fields.get('recipe')
  };
}

let gpuPollTimer = null, latestGpuMems = new Map();
const modelRequiredGib = m => m === 'openvla' ? 18 : 10;
function currentRequiredGib() {
  const picked = all('#models input:checked').map(i => i.value);
  return picked.length ? Math.max(...picked.map(modelRequiredGib)) : 10;
}

async function refreshGpuCards(gpuList) {
  const host = $('gpus');
  if (!host || !gpuList.length) return;
  const reqGib = currentRequiredGib();
  const mems = await Promise.all(gpuList.map(id => api(`gpu-memory?gpu=${id}`).catch(() => ({status: 'error', memory: null}))));
  gpuList.forEach((id, idx) => {
    const card = host.querySelector(`[data-gpu="${id}"]`);
    if (!card) return;
    const m = mems[idx]?.memory;
    latestGpuMems.set(id, m || null);
    const freeEl = card.querySelector('.gpu-free');
    const fillEl = card.querySelector('.gpu-bar-fill');
    const metaEl = card.querySelector('.gpu-meta');
    if (m && Number.isFinite(m.total_gib) && m.total_gib > 0) {
      const pct = Math.min(100, Math.max(0, (m.used_gib / m.total_gib) * 100));
      const fit = m.free_gib >= reqGib;
      freeEl.innerHTML = `空闲 ${num(m.free_gib, 1)} GiB · <span class="gpu-fit ${fit ? 'ok' : 'short'}">${fit ? '可运行' : `需 ≥${reqGib}G`}</span>`;
      fillEl.style.width = `${pct.toFixed(1)}%`;
      fillEl.dataset.level = pct > 90 ? 'high' : pct > 70 ? 'mid' : 'ok';
      metaEl.textContent = `已用 ${num(m.used_gib, 1)} / ${num(m.total_gib, 1)} GiB (${num(pct, 0)}%)`;
    } else {
      freeEl.textContent = readOnly ? '只读快照' : '显存未读取';
      fillEl.style.width = '0%';
      metaEl.textContent = mems[idx]?.message || '实时显存暂不可用';
    }
  });
}
$('select-fit-gpus').onclick = () => {
  const reqGib = currentRequiredGib();
  let matched = 0;
  for (const box of all('#gpus input[name="gpus"]')) {
    const m = latestGpuMems.get(Number(box.value));
    const ok = !m || m.free_gib >= reqGib;
    box.checked = ok;
    if (ok) matched++;
  }
  if (!matched) notice(`当前无空闲显存 ≥ ${reqGib} GiB 的显卡，请先释放显存或更换轻量模型。`);
  else notice();
  preview();
};

function useRecipe() {
  if (!$('recipe').value) return;
  const mixed = all('#methods input:enabled').find(input => input.value.includes('mixed'));
  if (mixed) mixed.checked = true;
}

async function loadCreate(_query, version) {
  submit.disabled = true;
  if (gpuPollTimer) { clearInterval(gpuPollTimer); gpuPollTimer = null; }
  const [{recipes}, devices] = await Promise.all([api('recipes'), api('gpus')]);
  if (version !== revision) return;
  const picked = new FormData(createForm);
  const methods = unique([...Object.keys(caps.methods), ...(caps.quant_methods || [])]);
  for (const key of groups) {
    const values = key === 'methods' ? methods : caps[key];
    const previous = picked.getAll(key);
    byId(key).innerHTML = values.map((value, i) => {
      const pending = key === 'methods' && caps.methods[value] && caps.methods[value] !== 'ready';
      const checked = previous.length ? previous.includes(value) : i === 0;
      return `<label><input type="checkbox" name="${key}" value="${esc(value)}"
        ${pending ? 'disabled' : checked ? 'checked' : ''}>${esc(key === 'methods' ? prettyMethod(value) : value)}${pending ? '（未就绪）' : ''}</label>`;
    }).join('');
  }
  const prevGpus = picked.getAll('gpus');
  const gpuList = devices.gpus || [];
  $('gpus').innerHTML = gpuList.length ? gpuList.map(id => {
    const checked = prevGpus.length ? prevGpus.includes(String(id)) : true;
    return `<label class="gpu-card" data-gpu="${id}">
      <div class="gpu-top"><span><input type="checkbox" name="gpus" value="${id}" ${checked ? 'checked' : ''}> <strong>GPU ${id}</strong></span><span class="gpu-free">读取中…</span></div>
      <div class="gpu-bar"><div class="gpu-bar-fill"></div></div>
      <small class="gpu-meta">正在读取显存…</small>
    </label>`;
  }).join('') : empty('未检测到可用显卡');
  $('recipe').innerHTML = option('', '不指定配方') + recipes.map(r =>
    option(r.path, `${r.name} · 保留 ${r.n_layers} 层${r.budget == null ? '' : ' · 预算 ' + percent(r.budget)}`)).join('');
  const path = savedRecipe || picked.get('recipe');
  if (recipes.some(r => r.path === path)) $('recipe').value = path;
  savedRecipe = null;
  useRecipe();
  await refreshGpuCards(gpuList);
  if (readOnly) {
    for (const field of createForm.elements) field.disabled = true;
    return;
  }
  if (gpuList.length) {
    gpuPollTimer = setInterval(() => {
      if ($('create').hidden) { clearInterval(gpuPollTimer); gpuPollTimer = null; return; }
      refreshGpuCards(gpuList);
    }, 5000);
  }
  preview();
}

async function preview() {
  submit.disabled = true;
  const version = ++previewVersion;
  if (readOnly || submitting) return;
  const body = selection();
  const output = $('estimate');
  if (groups.some(key => !body[key].length) || !body.gpus.length) {
    output.textContent = '请选择模型、量化方法、任务集合与至少一张显卡。';
    return;
  }
  if (body.recipe && !body.methods.some(method => method.includes('mixed')) &&
      all('#methods input:enabled').some(input => input.value.includes('mixed'))) {
    output.textContent = '使用配方时请选择混合精度方法。';
    return;
  }
  output.textContent = '正在预览…';
  try {
    const data = await api('preview', body);
    if (version !== previewVersion) return;
    output.textContent = `${num(data.episodes, 0)} 回合 · ${num(data.total_stages, 0)} 个阶段 · ${body.gpus.length} 卡并行`;
    submit.disabled = false;
  } catch (error) {
    if (version === previewVersion) output.textContent = error.message;
  }
}
createForm.onchange = event => {
  if (event.target.name === 'name') return;
  if (event.target === $('recipe')) useRecipe();
  if (event.target.name === 'models') {
    const ids = all('#gpus [data-gpu]').map(el => Number(el.dataset.gpu));
    if (ids.length) refreshGpuCards(ids);
  }
  preview();
};
createForm.onsubmit = async event => {
  event.preventDefault();
  if (readOnly || submit.disabled) return;
  submit.disabled = submitting = true;
  notice();
  try {
    const run = await api('runs', selection());
    location.hash = '#runs?run=' + encodeURIComponent(run.run_id);
  } catch (error) {
    notice(error.message);
    submit.disabled = false;
  } finally {
    submitting = false;
  }
};

// Report overview and server-provided task breakdown
const reportName = r => (r.title || [r.model, r.benchmark].join(' · ')).replace(/^\/\S*\//, '');
const runName = r => r.title || r.name || (r.source === 'archive' && r.created) || r.run_id;
const phases = {complete: '已完成', running: '评测中', planned: '等待开始', stopped: '已停止',
  failed: '失败', interrupted: '中断', waiting_for_gpu: '等待显卡', blocked: '已阻塞'};
const bodyPanel = $('report-body');
let reports, runs, report, run, availableTabs, tabRevision = 0;
const reportLink = id => '#runs?report=' + encodeURIComponent(id);
const pairHead = ['配对数 n', '均成功 n11', '退化 n10', '新增 n01', '均失败 n00'];
const pairCounts = p => [p.n, p.n11, p.n10, p.n01, p.n00].map(v => num(v, 0));

function attribution(summary) {
  if (summary?.mode === 'paired_only') {
    const counts = Object.entries(summary.n10_by_method);
    return `<section class="paired-summary">
      <strong>各方法合计退化 ${esc(summary.total_n10)} 局（n10）</strong>
      ${counts.length ? `<ul>${counts.map(([name, count]) =>
        `<li>${esc(name)} <b>${esc(count)} 局</b></li>`).join('')}</ul>` : ''}
      <p>${esc(summary.note)}</p></section>`;
  }
  const groups = summary?.groups || (summary ? [summary] : []);
  if (!groups.length) return empty('未提供接管分析，无法判定失败类型。');
  return table(['模型 / 方法', '已分析 / 失败', '拖延型', '不可逆转折', '转折中位步', '非量化引入'], groups.map(g => {
    const c = g.categories || g;
    return [esc([g.model, g.method && prettyMethod(g.method), g.suite].filter(Boolean).join(' · ') || '全部'),
      `${esc(g.analysed)} / ${esc(g.recorded_failures)}`, esc(c.recoverable_to_end), esc(c.critical_point),
      esc(g.t_star_median ?? g.median_step), esc(c.not_quantization_induced)];
  }));
}

function taskTable(tasks) {
  return table(['任务集合', '任务', '回合 ID', ...pairHead], tasks.map(t =>
    [esc(t.suite), esc(t.task_id), esc(t.episode_id ?? t.episode_idx), ...pairCounts(t)]));
}

const noRecording = '该历史报告未开启视频录制；在「新建评测」中将录制模式设为“仅失败回合”，即可在此直接回看量化失败视频与原版 FP16 接管视频。';
async function episodeVideos(path, row) {
  const url = path + '/' + [row.model, row.method, row.suite, row.task_id, row.episode_idx].map(encodeURIComponent).join('/');
  const episode = await api(url);
  const video = (title, file) => `<figure><figcaption>${esc(title)}</figcaption>
    <video controls playsinline preload="metadata" src="/api/${url}/${file}"></video></figure>`;
  const main = episode.has_video ? video(prettyMethod(row.method) + ' · 原始回合', 'video') : '';
  const branch = episode.rescue?.has_branch_video ? video('FP16 接管', 'takeover-video') : '';
  return main || branch ? `<div class="videos">${main}${branch}</div>` : '';
}

async function taskReplay(host, entry, task) {
  const runId = task.run_id || entry.run_id || report.run_id || report.raw.run_id ||
    runs.find(r => r.run_id === report.report_id)?.run_id;
  if (readOnly || !runId || task.recorded === false) {
    const sample = report.sample_videos?.findIndex(ep => ep.task_id === task.task_id) ?? -1;
    if (sample < 0) {
      host.textContent = report.sample_videos?.length ? '该任务未单独录制录像，可滚动至下方回看本报告已录制的 5 组典型退化视频。' : noRecording;
      return;
    }
    host.innerHTML = '该退化回合没有接管录像。下方提供同任务的独立对照样例。 <button type="button">查看同任务样例 ↓</button>';
    host.querySelector('button').onclick = () => {
      const select = byId('sample-episode');
      select.value = String(sample);
      select.onchange();
      byId('sample-replays').scrollIntoView({block: 'center'});
    };
    return;
  }
  host.textContent = '正在查找本任务的失败回放…';
  const path = 'runs/' + encodeURIComponent(runId) + '/episodes';
  const fields = {model: task.model || entry.model_family || entry.model,
    method: task.method || entry.method_id, suite: task.suite || entry.task_set};
  try {
    const index = task.episode_idx ?? task.episode_id;
    let episode = index != null && Number.isInteger(Number(index)) ?
      {...fields, task_id: task.task_id, episode_idx: index} : null;
    if (!episode) {
      const params = new URLSearchParams({...fields, status: 'failed', recorded: '1', limit: 100});
      let offset = 0;
      do {
        params.set('offset', offset);
        const data = await api(path + '?' + params);
        if (!host.isConnected) return;
        episode = data.episodes.find(e => e.task_id === task.task_id && (index == null || e.episode_id === index));
        offset += data.episodes.length;
        if (episode || !data.episodes.length || !(offset < data.n)) break;
      } while (!episode);
    }
    host.innerHTML = episode ? await episodeVideos(path, episode) || noRecording : noRecording;
  } catch (error) {
    host.textContent = '回放读取失败。' + error.message;
  }
}

function sampleReplays(episodes) {
  const section = byId('sample-replays');
  const status = value => value ? '成功' : '失败';
  const player = (title, success, src) => `<figure>
    <figcaption>${esc(title)}${badge(status(success), success ? 'pass' : 'fail')}</figcaption>
    <video controls playsinline preload="metadata" aria-label="${esc(title)}" src="${esc(src)}"></video>
  </figure>`;
  section.innerHTML = `<h3></h3>
    <label>选择回合<select id="sample-episode">${episodes.map((ep, i) =>
      option(i, `任务 ${ep.task_id} · 第 ${ep.episode_idx + 1} 局（FP16 ${status(ep.fp16_success)} vs ${prettyMethod(ep.quant_method)} ${status(ep.quant_success)}）`)).join('')}</select></label>
    <p class="task-description" aria-live="polite"></p><div class="videos"></div>`;
  const select = byId('sample-episode');
  select.onchange = () => {
    const ep = episodes[select.value];
    const method = prettyMethod(ep.quant_method);
    section.querySelector('h3').textContent = `闭环仿真回放对比（FP16 vs ${method}）`;
    section.querySelector('p').textContent = ep.task_description;
    for (const video of section.querySelectorAll('video')) video.pause();
    section.querySelector('.videos').innerHTML = player('原版 FP16', ep.fp16_success, ep.fp16_video) +
      player(method, ep.quant_success, ep.quant_video);
  };
  select.onchange();
}

function kernelTable(kernel) {
  return table(['计算核', 'P50 (ms)', 'P95 (ms)', '峰值显存 (MiB)', '测量次数'],
    Object.entries(kernel.results).map(([name, k]) => [esc(prettyMethod(name)), num(k.p50_ms), num(k.p95_ms),
      num(k.peak_alloc_mib ?? k.peak_vram_mib), esc(k.iters)]));
}

function closedLoop(entries, raw) {
  const {sample_videos: episodes, attached_kernel: kernel} = report;
  const rows = entries.map(r => [esc(methodLabel(r)), success(r), invalid(r) ? '—' : delta(r.paired),
    regression(r), risk(r), num(latency(r)), num(memory(r))]);
  const paired = entries.filter(r => !r.is_baseline && r.paired);
  const pairs = paired.map(r => [esc(methodLabel(r)), ...pairCounts(r.paired), esc(prettyValidation(r.provenance.validation_status))]);
  const buttons = paired.map((r, i) => {
    const tasks = r.paired.n10_tasks || [];
    return tasks.length ? `<div class="task-links"><strong>${esc(methodLabel(r))}</strong>
      ${tasks.map((task, j) => `<button data-entry="${i}" data-task="${j}">任务 ${esc(task.task_id ?? task)}</button>`).join('')}</div>` : '';
  }).join('');
  bodyPanel.innerHTML = `
    <p class="risk-guide">${esc($('risk-guide').textContent)}</p>
    ${table(['量化方法', '成功率', '相对 FP16', '原任务退化率', riskHeader, '单步耗时 (ms)', '峰值显存 (MiB)'], rows)}
    <h3>失败归因</h3>${attribution(report.rescue_summary || raw.rescue_summary)}
    <h3>与 FP16 逐局配对</h3>${pairs.length ? table(['方法', ...pairHead, '校验状态'], pairs) : empty('未提供逐局配对。')}
    ${buttons ? `<h3>退化任务</h3><div id="tasks">${buttons}</div><div id="task-detail" role="status"></div>` : ''}
    ${episodes?.length ? '<section id="sample-replays" aria-label="闭环仿真回放对比"></section>' : ''}
    ${kernel?.results ? `<details class="kernel-details"><summary>真实单步核实测 · batch=${esc(kernel.batch_size)} · ${esc(kernel.device)}</summary>
      <p>检查点 · ${esc(kernel.checkpoint?.split('/').pop())}</p>${kernelTable(kernel)}</details>` : ''}
    <h3>来源与复现</h3>${provenance(entries[0], raw)}
    ${paired.map(r => {
      const pc = raw.paired_comparisons?.[r.method_id];
      if (!pc?.by_task?.length) return '';
      return `<details><summary>${esc(methodLabel(r))} · 分任务明细</summary>
        ${(pc.validation?.errors || []).map(e => `<p>${esc(e)}</p>`).join('')}${taskTable(pc.by_task)}</details>`;
    }).join('')}`;
  if (episodes?.length) sampleReplays(episodes);
  if (!buttons) return;
  byId('tasks').onclick = event => {
    const button = event.target.closest('button');
    if (!button) return;
    const row = paired[button.dataset.entry];
    const task = row.paired.n10_tasks[button.dataset.task];
    const id = task.task_id ?? task;
    const details = raw.paired_comparisons?.[row.method_id]?.by_task || [];
    const records = details.filter(t => t.task_id === id && t.n10 > 0);
    const info = {...records[0], ...(typeof task === 'object' ? task : {}), task_id: id};
    const description = info.task_description || info.description || raw.task_descriptions?.[id] ||
      episodes?.find(ep => ep.task_id === id)?.task_description;
    const target = byId('task-detail');
    for (const b of all('#tasks button')) b.setAttribute('aria-pressed', b === button);
    target.innerHTML = `<h3>${esc(methodLabel(row))} · 任务 ID ${esc(id)}</h3>
      ${description ? `<p>${esc(description)}</p>` : ''}
      <p>原版 FP16 成功、量化后失败（n10）　<strong>${esc(info.n10 ?? info.failure_count)} 局</strong></p>
      ${records.length ? taskTable(records) : ''}<div class="replay-note"></div>`;
    taskReplay(target.querySelector('.replay-note'), row, info);
    target.scrollIntoView({block: 'nearest'});
  };
}

function provenance(row, raw) {
  const meta = reports.find(r => r.report_id === report.report_id);
  const source = row?.provenance || raw.provenance || {};
  return facts({
    文件: source.file || meta?.file, 日期: source.date || meta?.date, '随机种子 (seed)': source.seed ?? raw.seed,
    设备: row?.hardware || raw.device, 硬件级别: prettyTier(source.hardware_tier),
    校验状态: row ? unique(report.entries.map(r => prettyValidation(r.provenance.validation_status))).join(' · ') : prettyValidation(source.validation_status || raw.status)
  });
}

function otherReport(raw) {
  let content = '';
  if (report.kind === 'kernel_bench') {
    content = kernelTable(raw);
  } else if (raw.params) {
    content = facts({候选层: raw.candidate_layers ?? Object.keys(raw.params).length, 预算: percent(raw.budget),
      量化格式: raw.format, 检查点: raw.checkpoint});
    if (availableTabs.includes('layers')) content += '<button id="open-layers">查看逐层敏感度与配方</button>';
  } else if (raw.methods) {
    content = table(['量化方法', '权重 (字节)', '实核与模拟的平均绝对误差', '中位耗时 (ms)'],
      Object.entries(raw.methods).map(([id, m]) => [esc(prettyMethod(id)), num(m.bytes, 0),
        num(m.conformance?.real_vs_fake?.mae, 6), num(raw.timing?.[id]?.p50)]));
  }
  bodyPanel.innerHTML = content + '<h3>来源与复现</h3>' + provenance(null, raw) +
    `<details><summary>原始报告</summary><pre>${esc(JSON.stringify(raw, null, 2))}</pre></details>`;
  if (byId('open-layers')) byId('open-layers').onclick = () => $('report-tabs').querySelector('[data-tab=layers]').click();
}

// Only request recorded episodes in the live workbench. Resolve videos on demand.
async function loadReplays(record, version) {
  if (readOnly || record.record === 'off') return;
  const path = 'runs/' + encodeURIComponent(record.run_id) + '/episodes';
  const section = document.createElement('section');
  section.className = 'replays';
  let request = 0;
  async function page(offset) {
    const current = ++request;
    const data = await api(path + '?' + new URLSearchParams({recorded: '1', offset, limit: 10}));
    if (version !== tabRevision || current !== request || !data.episodes.length) return;
    const next = offset + data.episodes.length;
    section.innerHTML = `<h3>单回合回放</h3><div class="episode-list">${data.episodes.map((row, i) =>
      `<button data-index="${i}">${esc(row.model)} · ${esc(prettyMethod(row.method))} · ${esc(row.suite)}
        · 任务 ${esc(row.task_id)} · 回合 ${esc(row.episode_idx)} · ${row.status === 'success' ? '成功' : '失败'}</button>`).join('')}</div>
      <div class="actions">${offset ? '<button data-page="prev">上一页</button>' : ''}
      ${next < data.n ? '<button data-page="next">下一页</button>' : ''}</div>
      <div class="player" aria-live="polite"></div>`;
    if (!section.isConnected) bodyPanel.prepend(section);
    section.onclick = async event => {
      const button = event.target.closest('button');
      if (!button) return;
      const videos = section.querySelector('.player');
      try {
        if (button.dataset.page) return await page(button.dataset.page === 'next' ? next : Math.max(0, offset - 10));
        const row = data.episodes[button.dataset.index];
        const token = ++request;
        for (const b of section.querySelectorAll('[data-index]')) b.setAttribute('aria-pressed', b === button);
        videos.textContent = '正在读取回放…';
        const media = await episodeVideos(path, row);
        if (version !== tabRevision || token !== request) return;
        videos.innerHTML = media || empty('该回合未保留视频。');
      } catch (error) {
        videos.textContent = error.message;
      }
    };
  }
  try { await page(0); }
  catch (error) {
    if (version === tabRevision) bodyPanel.insertAdjacentHTML('beforeend', empty('回放加载失败。' + error.message));
  }
}


function platformOverview() {
  bodyPanel.innerHTML = facts({
    实验: run.run_id, 状态: phases[run.phase] || run.phase, 创建时间: run.created,
    模型: run.models.join(' · '), 方法: run.methods.map(m => prettyMethod(m)).join(' · '), 任务集合: run.suites.join(' · '),
    执行阶段: run.total ? `${run.completed} / ${run.total}` : '—', 评测回合: report?.n_episodes ?? run.n_episodes
  }) + (run.reasons || []).map(reason => `<p>${esc(reason)}</p>`).join('');
  if (!report) return;
  bodyPanel.innerHTML += '<h3>失败归因</h3>' + attribution(report.rescue_summary) + '<h3>分任务集合结果</h3>' +
    table(['模型', '方法', '集合', '成功 / 回合', '查询耗时 (ms)', '运行显存 (GiB)'], report.cells.map(c => [
      esc(c.model), esc(prettyMethod(c.method)), esc(c.suite), `${esc(c.n_success)} / ${esc(c.n_episodes)}`,
      num(c.query_ms), num(c.steady_nvml_gib, 2)
    ]));
}

function downloadRecipe(data) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2) + '\n'], {type: 'application/json'}));
  link.download = 'keep_bf16.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// Report charts use only matched layer measurements, never imputed cells or baselines.
function shortLayer(name) {
  return name.replace(/^(?:model\.)?language_model\.model\.layers\.(\d+)\.(?:self_attn|mlp)\./, 'L$1.')
    .replace(/^vision\.(\d+)\.attn\./, 'V$1.').replace(/_proj$/, '');
}

function clearReportPanel() {
  for (const host of bodyPanel.querySelectorAll('.diagnostic-chart')) {
    observer.unobserve(host);
    echarts.getInstanceByDom(host)?.dispose();
  }
  for (const video of bodyPanel.querySelectorAll('video')) video.pause();
  bodyPanel.replaceChildren();
}

function diagnosticPanel(title, caption, choices, render, extra = '') {
  const panel = document.createElement('section');
  panel.className = 'diagnostic';
  panel.innerHTML = `<div class="heading"><h3>${title}</h3>
    <select aria-label="${title}场景" ${choices.length === 1 ? 'disabled' : ''}>
      ${choices.map((c, i) => option(i, c.label)).join('')}</select></div>
    <p>${caption}</p>${extra}
    <div class="scroll" tabindex="0"><div class="diagnostic-chart" role="img" aria-label="${title}"></div></div>`;
  const rawDetails = bodyPanel.querySelector(':scope > details:last-child');
  bodyPanel.insertBefore(panel, rawDetails);
  const host = panel.querySelector('.diagnostic-chart');
  const select = panel.querySelector('select');
  const graph = echarts.init(host, null, {renderer: 'svg'});
  observer.observe(host);
  function draw() {
    const {height, width, option} = render(choices[select.value], panel);
    host.style.height = height + 'px';
    host.style.minWidth = width + 'px';
    graph.resize();
    graph.setOption({animation: false, textStyle: {fontFamily: 'system-ui, sans-serif', color: ink},
      ...option, tooltip: {renderMode: 'richText', confine: true, ...option.tooltip}}, true);
  }
  panel.onchange = draw;
  draw();
}

function interactionScenes(raw) {
  const scenes = [];
  for (const [label, scene] of Object.entries(raw?.diagnostics?.scenes || {})) {
    const matrix = scene.interactions;
    if (!matrix) continue;
    const names = raw.diagnostics.top_k || Object.keys(matrix);
    const cells = [];
    names.forEach((row, y) => names.forEach((col, x) => {
      const value = matrix[row]?.[col];
      if (Number.isFinite(value)) cells.push([x, y, value]);
    }));
    if (cells.some(([x, y]) => x !== y)) scenes.push({label: prettyScene(label), names, cells});
  }
  return scenes;
}

function showInteractions(raw) {
  const scenes = interactionScenes(raw);
  if (!scenes.length) return;
  diagnosticPanel('跨层二阶交互热力图',
    '正值（红）表示两层同时量化会放大误差，应优先拆开保护；负值（蓝）表示误差相互抵消，可一起量化。',
    scenes, ({names, cells}, panel) => {
      const exact = panel.querySelector('input').checked;
      // Symmetric colour domain keeps zero neutral even for all-negative measurements.
      const extent = Math.max(...cells.map(([, , value]) => Math.abs(value))) || 1;
      const labels = names.map(shortLayer);
      const categories = {type: 'category', data: labels, axisTick: {show: false}, axisLine: {show: false},
        axisLabel: {interval: 0, fontSize: 11, margin: 10, color: ink}};
      return {
        width: names.length * (exact ? 172 : 74) + 82, height: names.length * 43 + 48,
        option: {
          grid: {...grid, top: 8, right: 6, bottom: 4},
          xAxis: {...categories, position: 'top'}, yAxis: {...categories, inverse: true},
          visualMap: {show: false, min: -extent, max: extent, dimension: 2,
            inRange: {color: [blue, '#F8FAFC', coral]}},
          tooltip: {formatter: ({value: [x, y, value]}) => [names[y], names[x], '二阶交互  ' + value].join('\n')},
          series: [{
            type: 'heatmap', itemStyle: {borderColor: '#FFFFFF', borderWidth: 2, borderRadius: 4},
            data: cells.map(value => ({value, label: {color: Math.abs(value[2]) > extent * .63 ? '#FFFFFF' : ink}})),
            label: {show: true, fontSize: 11, formatter: ({value: [, , v]}) => exact ? String(v) : String(Number(v.toPrecision(4)))},
            emphasis: {itemStyle: {borderColor: graphite, borderWidth: 1}}
          }]
        }
      };
    }, '<div class="heat-tools"><span>抵消 <i></i> 放大</span><label><input type="checkbox">显示完整数值</label></div>');
}

function showDrift(raw) {
  if (!raw?.fp_drift) return;
  const comparisons = [];
  for (const [method, item] of Object.entries(raw.methods || {})) {
    for (const [scene, quantized] of Object.entries(item.drift || {})) {
      const fp = raw.fp_drift[scene] || raw.fp_drift[scene.replace(/^.+?_rollout_/, 'fp_rollout_')];
      if (!fp) continue;
      const rows = Object.entries(quantized)
        .map(([name, v]) => ({name, fp: fp[name]?.max_ratio, quant: v.max_ratio}))
        .filter(r => Number.isFinite(r.fp) && Number.isFinite(r.quant))
        .sort((a, b) => b.quant - a.quant).slice(0, 10);
      if (rows.length) comparisons.push({label: prettyMethod(method) + ' · ' + prettyScene(scene), rows});
    }
  }
  if (!comparisons.length) return;
  const legend = key(graphite, 'FP16 自然漂移') + key(blue, '量化后漂移');
  diagnosticPanel('闭环激活量程漂移对照图',
    '并列展示 FP16 自然 rollout 漂移与量化溢出倍数，避免把环境轨迹漂移误判为量化缺陷。',
    comparisons, ({rows}) => ({
      height: Math.max(190, rows.length * 34 + 62), width: 570,
      option: {
        grid: {...grid, top: 13, right: 150, bottom: 12},
        xAxis: {...axis, scale: true, boundaryGap: ['10%', '10%'],
          axisLabel: {...axis.axisLabel, formatter: '{value}×', hideOverlap: true}},
        yAxis: {...categoryAxis, data: rows.map(r => shortLayer(r.name))},
        tooltip: {renderMode: 'html', trigger: 'axis', axisPointer: {axis: 'y', type: 'shadow', shadowStyle: {color: '#EFF6FF'}},
          formatter: ([{dataIndex: i}]) => {
            const r = rows[i];
            return `${esc(r.name)}<br>FP16 自然漂移  ${r.fp}×<br>量化后漂移  ${r.quant}×`;
          }},
        series: ['fp', 'quant'].map((field, index) => ({
          type: 'scatter', name: index ? '量化后漂移' : 'FP16 自然漂移',
          emphasis: {disabled: true}, blur: {label: {opacity: 1}},
          data: rows.map((r, i) => [r[field], i]),
          symbolSize: index ? 8 : 12,
          itemStyle: {color: index ? blue : graphite, opacity: 1, borderWidth: 1, borderColor: '#FFFFFF'},
          label: {show: true, position: 'right', color: index ? blue : graphite, fontWeight: 550,
            formatter: p => num(p.value[0], 3) + '×'},
          labelLayout: {x: index ? '99%' : '87%', align: 'right', verticalAlign: 'middle'},
          markLine: index ? undefined : {
            silent: true, symbol: 'none', label: {show: false}, lineStyle: {type: 'solid', color: '#CBD5E1', width: 2},
            data: rows.map((r, i) => [{coord: [r.fp, i]}, {coord: [r.quant, i]}])
          }
        }))
      }
    }), `<div class="drift-key">${legend}</div>`);
}


function layerSelector() {
  const raw = report.attached_selector || report.raw;
  const source = report.report_id;
  const fineSet = new Set((raw.keep_fine || raw).keep_bf16 || []);
  const isoSet = new Set(raw.keep_isolated?.keep_bf16 || []);
  const density = raw.taylor_density || raw.taylor || {};
  const sceneObj = Object.values(raw.diagnostics?.scenes || {})[0] || {};
  const isoMap = sceneObj.isolated || {};
  const resMap = sceneObj.restore_gain || {};

  // Build isolated rank (#1..M) & full-quantized restore rank (#1..M) on bidirectional-verified shortlist
  const isoSorted = Object.keys(isoMap).sort((a, b) => (isoMap[b] / raw.params[b]) - (isoMap[a] / raw.params[a]));
  const resSorted = Object.keys(resMap).sort((a, b) => (resMap[b] / raw.params[b]) - (resMap[a] / raw.params[a]));
  const isoRank = new Map(isoSorted.map((n, i) => [n, i + 1]));
  const resRank = new Map(resSorted.map((n, i) => [n, i + 1]));

  // Interaction-aware unified priority order across ALL 100% candidate layers:
  // 1) interaction-selected keep_fine layers, 2) remaining verified positive-restore layers, 3) remaining layers by density
  const priorityScore = name => {
    const p = raw.params[name] || 1;
    if (fineSet.has(name)) return 1e9 + ((resMap[name] ?? density[name] ?? 0) / p);
    if (name in resMap) return 1e6 + (resMap[name] / p);
    return density[name] ?? 0;
  };
  const layers = Object.keys(raw.params).sort((a, b) => priorityScore(b) - priorityScore(a));
  const selected = new Set(fineSet);
  const total = raw.candidate_params ?? Object.values(raw.params).reduce((a, b) => a + b, 0);
  const baseBits = /8/.test(raw.format || '') ? 8 : 4;

  const droppedIso = [...isoSet].filter(n => !fineSet.has(n));
  const promotedFine = [...fineSet].filter(n => isoSet.size && !isoSet.has(n));
  const diffNotes = [];
  if (droppedIso.length) diffNotes.push(`<b>剔除假敏感层（${droppedIso.length} 层）：</b><code>${esc(droppedIso.map(shortLayer).join(', '))}</code> — 单层孤立测试看似误差大，但在全模型量化背景下被跨层误差抵消，省出高精度名额。`);
  if (promotedFine.length) diffNotes.push(`<b>提拔真瓶颈层（${promotedFine.length} 层）：</b><code>${esc(promotedFine.map(shortLayer).join(', '))}</code> — 单层孤立排名靠后，但多层同时量化时误差累积放大，必须保留 BF16。`);

  function diagnoseLayer(name, rankIdx) {
    const ir = isoRank.get(name), rr = resRank.get(name);
    if (droppedIso.includes(name)) {
      const shift = (ir && rr) ? `（孤立 #${ir} → 全量化 #${rr}）` : '';
      return badge('假敏感 · 跨层抵消', 'warn', '单层孤立误差虚高，全量化下与其他层误差抵消') + ` <small>${esc(shift)}</small>`;
    }
    if (promotedFine.includes(name)) {
      const shift = (ir && rr) ? `（孤立 #${ir} → 全量化 #${rr}）` : '';
      return badge('交互放大 · 优先保护', 'fail', '全量化背景下跨层误差叠加，恢复为 BF16 收益显著') + ` <small>${esc(shift)}</small>`;
    }
    if (fineSet.has(name)) return badge('核心高敏层 · 保留 BF16', 'pass', '单层与全量化验证均确认为关键高精度层');
    if (rr != null) return badge(`验证候选层 (#${rr})`, '', '进入双向重放短名单，预算充裕时可优先纳入');
    return rankIdx < layers.length * 0.4 ? '<small>中敏层（大预算时按序纳入）</small>' : '<small>低敏层（可安全压至低比特）</small>';
  }

  const defPct = Math.round((raw.budget || 0.05) * 1000) / 10;
  bodyPanel.innerHTML = `
    <div class="recipe-callout">
      <p><b>自动化选层原理（确定性前向计算，耗时 ${num(raw.selection_seconds, 1)} 秒扫描 ${layers.length} 个线性层）：</b> 先对全部候选层做一阶敏感度快筛，再在「其余层均已量化」的真实背景下逐层测量恢复为 BF16 的误差下降量与层间二阶交互，自动区分被跨层误差抵消的虚高层与误差叠加放大的瓶颈层。</p>
      ${diffNotes.map(line => `<p>${line}</p>`).join('')}
    </div>
    <div class="actions">
      <label class="slider">保留 BF16 参数预算（0%–100%，按目标设备显存自由调节）
        <input id="budget" type="range" min="0" max="100" step="0.5" value="${defPct}">
      </label>
      <output id="budget-value" for="budget"></output>
    </div>
    <div class="preset-bar">
      <small>快捷预算档位：</small>
      <button type="button" data-preset="0">0%（纯 ${baseBits}-bit）</button>
      <button type="button" data-preset="5">5%（默认）</button>
      <button type="button" data-preset="10">10%</button>
      <button type="button" data-preset="25">25%（约 ${num(baseBits + (16 - baseBits) * 0.25, 1)}-bit）</button>
      <button type="button" data-preset="50">50%（半数高精度）</button>
      <button type="button" id="restore">恢复报告交互选层配方</button>
    </div>
    <div class="recipe-metrics" id="layer-summary" role="status"></div>
    <div id="layers">${table(
      ['保留 BF16', '具体层位置（悬浮看完整路径）', '参数量', '单层孤立排名', '全量化恢复排名', '跨层交互诊断结论'],
      layers.map((name, i) => [
        `<input type="checkbox" value="${i}" aria-label="${esc(name)}">`,
        `<code title="${esc(name)}">${esc(shortLayer(name))}</code>`,
        `${num(raw.params[name] / 1e6, 2)}M`,
        isoRank.has(name) ? `#${isoRank.get(name)}` : '<small>未进前24</small>',
        resRank.has(name) ? `<b>#${resRank.get(name)}</b>` : `<small>综合 #${i + 1}</small>`,
        diagnoseLayer(name, i)
      ])
    )}</div>
    <div class="actions"><button id="download">下载 keep_bf16.json</button>
      <button class="primary" id="save-recipe">保存至工作台并用于新建评测</button></div>
    <p id="recipe-result" role="status">${readOnly ? '只读数据快照，可直接下载配方 JSON；本地启动 embodiq web 后可一键保存进新建评测。' : ''}</p>`;

  const budget = byId('budget'), boxes = all('#layers input'), save = byId('save-recipe'), result = byId('recipe-result');
  let kept = 0, saving = false;

  function applyBudget(pct) {
    budget.value = pct;
    let remaining = total * (Number(pct) / 100);
    selected.clear();
    for (const name of layers) {
      if (raw.params[name] <= remaining) {
        selected.add(name);
        remaining -= raw.params[name];
      }
    }
    update();
  }

  function update() {
    kept = 0;
    for (const name of selected) kept += raw.params[name];
    const ratio = total > 0 ? kept / total : 0;
    const effBits = baseBits + (16 - baseBits) * ratio;
    const bf16Mib = (total * 2) / (1024 * 1024);
    const estMib = (kept * 2 + (total - kept) * (baseBits / 8) * 1.06) / (1024 * 1024);
    const savedPct = bf16Mib > 0 ? (1 - estMib / bf16Mib) * 100 : 0;
    byId('budget-value').textContent = num(Number(budget.value), 1) + '%';
    byId('layer-summary').innerHTML = `
      <div><span>已选保留 BF16 层数</span><strong>${selected.size} / ${layers.length} 层</strong></div>
      <div><span>实际保留参数占比</span><strong>${num(ratio * 100, 2)}%（${num(kept / 1e6, 1)}M / ${num(total / 1e6, 1)}M）</strong></div>
      <div><span>候选层等效平均位宽</span><strong>${num(effBits, 2)} bit</strong></div>
      <div><span>候选线性层预计权重体积</span><strong>${num(estMib, 0)} MiB（省 ${num(savedPct, 1)}%）</strong></div>`;
    boxes.forEach((box, i) => { box.checked = selected.has(layers[i]); });
    byId('download').disabled = false;
    save.disabled = readOnly || saving;
    if (!readOnly) result.textContent = '';
  }

  budget.oninput = () => applyBudget(budget.value);
  for (const btn of all('[data-preset]')) btn.onclick = () => applyBudget(btn.dataset.preset);
  byId('layers').onchange = ({target}) => {
    const name = layers[target.value];
    if (target.checked) selected.add(name);
    else selected.delete(name);
    const actualPct = total > 0 ? Math.min(100, Math.round((([...selected].reduce((s, n) => s + raw.params[n], 0)) / total) * 200) / 2) : 0;
    budget.value = actualPct;
    update();
  };
  byId('restore').onclick = () => {
    budget.value = defPct;
    selected.clear();
    for (const name of fineSet) selected.add(name);
    update();
  };
  const payload = () => ({
    schema: 'embodiq/keep_bf16/1', keep_bf16: [...selected], budget: Number(budget.value) / 100,
    kept_params: kept, source, checkpoint: raw.checkpoint
  });
  byId('download').onclick = () => downloadRecipe(payload());
  save.onclick = async () => {
    if (readOnly || saving) return;
    saving = save.disabled = true;
    try {
      const saved = await api('recipes', {...payload(), name: `${source}_${Math.round(Number(budget.value))}pct_${Date.now()}.json`});
      savedRecipe = saved.path;
      result.innerHTML = `已保存配方 <code>${esc(saved.name)}</code>（保留 ${selected.size} 层） · <a href="#create">立即用此配方新建评测 →</a>`;
    } catch (error) {
      result.textContent = error.message;
    } finally {
      saving = false;
      save.disabled = false;
    }
  };
  update();
}

async function doctor(version) {
  const id = report?.report_id;
  const data = await api('doctor' + (id ? '?report=' + encodeURIComponent(id) : ''));
  if (version !== tabRevision) return;
  const scope = id && data.scope === id ? '当前报告的体检结果' : '工作台全部报告的体检结果';
  const states = {PASS: '通过', WARN: '需留意', FAIL: '未通过', SKIP: '未采集'};
  const purpose = data.summary || '在调参前自动排查“代码实现 bug”或“校准数据不足”引起的假性掉点，避免把工程问题误判为量化算法本身不行。';
  bodyPanel.innerHTML = `<p class="purpose">目的：${esc(purpose.replace(/^目的[：:]\s*/, ''))}</p>
    <p>${scope} · ${esc(states[data.overall] || data.overall)}</p>` +
    data.checks.map(c => `<section class="check">
      <h3>${badge(states[c.status] || c.status, c.status.toLowerCase(), c.status)} ${esc(c.title.replace(/^\d+\.\s*/, ''))}</h3>
      ${facts({证据: c.evidence, 'FP16 对照': c.fp16_ref, 建议: c.recommendation})}</section>`).join('');
}

function compareForm() {
  const entries = report?.entries || [];
  const baseline = entries.find(e => e.is_baseline);
  const variants = entries.filter(e => !e.is_baseline && e.paired);
  if (!baseline || !variants.length) {
    bodyPanel.innerHTML = empty('当前报告没有与 FP16 逐局配对的量化方法，无法比较。');
    return;
  }
  bodyPanel.innerHTML = `<p class="purpose">对比本报告中相同任务、相同初态下的 FP16 和量化结果，核对退化与新增成功的回合，以及单步耗时和显存。</p>
    <label class="compare-method">量化方法<select id="compare-method" name="variant_method">
      ${variants.map(e => option(e.method_id, methodLabel(e))).join('')}
    </select></label>
    <div id="comparison" aria-live="polite"></div>`;
  const select = byId('compare-method');
  function renderComparison() {
    const variant = variants[select.selectedIndex];
    const raw = report.raw.paired_comparisons?.[variant.method_id];
    const pair = variant.paired;
    const sides = [baseline, variant];
    const invalidPair = invalid(variant);
    const resource = r => r.kernel?.p95_ms != null ? '核 P95' : r.query_p50_ms != null ? '查询 P50' : '';
    byId('comparison').innerHTML = `<h3>原版 FP16（基准） vs 所选量化方案</h3>
      ${table(['本次实验', esc(methodLabel(baseline)), esc(methodLabel(variant))], [
        ['评测回合 n', ...sides.map(e => esc(e.n))],
        ['成功率', ...sides.map(success)],
        ['单步耗时 (ms)', ...sides.map(e => num(latency(e)) + ' ' + resource(e))],
        ['峰值显存 (MiB)', ...sides.map(e => num(memory(e)))],
        ['原任务退化率', ...sides.map(regression)]
      ])}
      ${invalidPair ? '<p class="warn pair-warning">配对校验未通过。下方仅列出报告原值，不能据此判断退化风险或显著性。</p>' : ''}
      ${table(pairHead, [pairCounts(pair)])}
      ${table(['成功率差 ΔSR（百分点 · 95% CI）', 'McNemar p-value'], [
        [delta(raw || pair), esc(raw?.p_value ?? pair.p_value)]
      ])}
      ${raw?.by_task?.length ? '<details><summary>分任务明细</summary>' + taskTable(raw.by_task) + '</details>' : ''}`;
  }
  select.onchange = renderComparison;
  renderComparison();
}


const tabButtons = all('#report-tabs button');
const unavailable = {
  layers: '当前模型暂未运行逐层扫描，请选择左侧标有“含选层”的实验',
  compare: '当前实验不包含可配对的回合，请选择有配对记录的实验',
  doctor: '当前报告不提供实现体检',
  overview: '当前报告不提供评测总览'
};

function configureTabs(meta) {
  const selector = report?.attached_selector || report?.raw;
  const tabs = meta?.available_tabs || ['overview', 'doctor', 'compare'];
  availableTabs = selector?.params ? unique([...tabs, 'layers']) : tabs.filter(tab => tab !== 'layers');
  for (const button of tabButtons) {
    const name = button.dataset.tab;
    button.disabled = !availableTabs.includes(name);
    button.title = button.disabled ? unavailable[name] : '';
    button.setAttribute('aria-disabled', String(button.disabled));
  }
}

async function showTab(name) {
  const version = ++tabRevision;
  clearReportPanel();
  const activeTab = availableTabs.includes(name) ? name : availableTabs[0];
  selectTab('report-tabs', tabButtons.find(b => b.dataset.tab === activeTab));
  const query = new URLSearchParams(location.hash.split('?')[1]);
  if (activeTab === availableTabs[0]) query.delete('tab');
  else query.set('tab', activeTab);
  history.replaceState(null, '', '#runs' + (query.size ? '?' + query : ''));
  bodyPanel.innerHTML = empty('正在读取…');
  try {
    if (activeTab === 'doctor') await doctor(version);
    else if (activeTab === 'compare') compareForm();
    else if (activeTab === 'layers') {
      const sel = report.attached_selector || report.raw;
      layerSelector();
      showInteractions(sel);
      showDrift(sel);
    } else if (run) {
      platformOverview();
      await loadReplays(run, version);
    } else if (report) {
      if (report.entries.length) closedLoop(report.entries, report.raw);
      else otherReport(report.raw);
      if (!availableTabs.includes('layers')) showDrift(report.raw);
    } else bodyPanel.innerHTML = empty('暂无报告。');
  } catch (error) {
    if (version === tabRevision) bodyPanel.innerHTML = empty(error.message);
  }
}
for (const button of tabButtons) button.onclick = () => showTab(button.dataset.tab);

function scopeText(raw, factors) {
  const names = {llm: 'LLM', vision_dino: '视觉', vision_siglip: '视觉', projector: '投影',
    action_head: '动作头', attention: '注意力层', Vision: '视觉', Expert: '专家模块'};
  const modules = factors.flatMap(f => f.scope || []);
  const fallback = Object.values(raw.methods || {})[0]?.factorial?.groups;
  const scope = modules.length ? modules : [raw.scope || fallback || []].flat();
  const labels = unique(scope.map(name => names[name] || name));
  const count = raw.candidate_layers ?? (raw.params && Object.keys(raw.params).length);
  const text = labels.length === 1 && labels[0] === 'LLM' ? '仅 LLM' : labels.join(' + ');
  return [text, count && count + ' 个候选线性层'].filter(Boolean).join(' · ') || '报告未注明';
}

function renderReportInfo(meta) {
  const raw = report?.raw || {};
  const selector = report?.attached_selector || (raw.params && raw);
  const kernel = report?.attached_kernel;
  const factors = Object.values(raw.paired_comparisons || {}).map(p => p.validation?.checks?.factors?.variant).filter(Boolean);
  const methods = run ? run.methods : factors.length ? factors.map(f => f.quantizer) : Object.keys(raw.methods || {});
  const names = unique(methods.filter(Boolean).map(method => prettyMethod(method))).join(' / ');
  const target = $('report-info');
  const model = meta?.group || meta?.model || '当前模型';
  let purpose = '查看评测进度、各任务集合的结果和录制的回合。';
  let budget = '';
  if (!run && !selector) {
    purpose = `${model} 暂未运行逐层扫描，当前仅展示闭环评测结果。可在总览中核对成功率与退化任务。`;
  } else if (selector) {
    const kept = (selector.keep_fine || selector).keep_bf16?.length;
    const percentKept = compactPercent(selector.budget);
    const driftLayers = Object.keys(Object.values(selector.fp_drift || {})[0] || {}).length;
    const checkpoint = selector.checkpoint?.split('/').pop();
    purpose = `在总览核对闭环成功率与失败回合，在「逐层敏感度与配方」查看交互、漂移并导出配方。`;
    const scan = [checkpoint, driftLayers && `FP16 漂移记录 ${driftLayers} 层`,
      selector.candidate_layers && `候选层 ${selector.candidate_layers} 个`].filter(Boolean).join(' · ');
    budget = `<p><b>选层扫描</b> ${esc(scan)}</p>
      <p><b>${percentKept} 高精度预算</b> 按候选参数量计算，最敏感的层保留 BF16，其余压至低比特。${kept ? '原配方保留 ' + kept + ' 层，' : ''}可在「逐层敏感度与配方」中按目标显存 0%–100% 自由调节并实时换算等效位宽与权重体积。</p>`;
  }
  target.innerHTML = `<div class="heading"><h3>本报告说明</h3>
    ${kernel ? badge('实测核 · batch=' + kernel.batch_size) : ''}</div>
    <p>${esc(purpose)}</p>
    <p><b>量化范围</b> ${esc(scopeText(raw, factors))}　<b>方法来源</b> ${run ? '本次评测选择' : 'EmbodiQ 标准量化器'}${names ? '（' + esc(names) + '）' : ''}${selector ? '及选层配方' : ''}</p>
    ${budget}`;
  target.hidden = false;
}

function recordLink(href, title, tags, date, current) {
  const label = esc(title).replace(/（[^）]+）$/, '<span class="config-count">$&</span>');
  return `<a class="record" href="${href}" ${current ? 'aria-current="true"' : ''}>
    <span>${label}</span><small>${tags.map(tag => badge(tag)).join('')}${esc(date || '')}</small></a>`;
}

function renderRecords(selected) {
  const groups = new Map();
  for (const r of reports) {
    const name = r.group || r.model;
    if (!groups.has(name)) groups.set(name, []);
    const tags = ['闭环'];
    if (r.has_selector) tags.push('含选层');
    groups.get(name).push(recordLink(reportLink(r.report_id), reportName(r), tags, r.date, r.report_id === selected));
  }
  if (runs.length) groups.set('平台运行记录', runs.map(r => recordLink('#runs?run=' + encodeURIComponent(r.run_id),
    runName(r), [phases[r.phase] || r.phase], r.date || r.created?.match(/^\d{4}-\d\d-\d\d/)?.[0], run === r)));
  $('records').innerHTML = [...groups].map(([name, links]) =>
    `<section><h2>${esc(name)}</h2>${links.join('')}</section>`).join('');
}


async function loadRecords(query, version) {
  $('report-info').hidden = true;
  for (const button of tabButtons) button.disabled = true;
  const [catalog, history] = await Promise.all([api('reports'), api('runs')]);
  if (version !== revision) return;
  reports = [...catalog.reports].sort((a, b) => Number(!!b.has_selector) - Number(!!a.has_selector));
  runs = history.runs;
  const id = query.get('report') || (!query.has('run') && reports.find(r => r.is_primary !== false && r.n_entries)?.report_id);
  run = id ? null : runs.find(r => r.run_id === query.get('run')) || runs[0];
  const selected = id || (!run && reports[0]?.report_id);
  renderRecords(selected);
  const meta = reports.find(r => r.report_id === selected);
  const title = run ? runName(run) : meta ? [meta.group || meta.model, reportName(meta)].join(' · ') : '实验报告';
  $('report-title').textContent = title;
  const delBtn = $('delete-record');
  const delId = run ? run.run_id : selected;
  delBtn.hidden = readOnly || !delId;
  delBtn.onclick = async () => {
    if (!confirm(`确定删除实验记录「${title}」吗？\n删除后文件将移入 .trash 目录，不会出现在列表中。`)) return;
    delBtn.disabled = true;
    try {
      const endpoint = run ? `runs/${encodeURIComponent(run.run_id)}/delete` : `reports/${encodeURIComponent(selected)}/delete`;
      await api(endpoint, {confirm: delId});
      location.hash = '#runs';
      route();
    } catch (err) {
      alert(err.message || '删除失败');
    } finally {
      delBtn.disabled = false;
    }
  };
  let data = null;
  if (selected) data = await api('reports/' + encodeURIComponent(selected));
  if (run?.phase === 'complete') {
    const path = 'runs/' + encodeURIComponent(run.run_id);
    data = await api(path + '/report');
    if (!readOnly && !data.rescue_summary) data.rescue_summary = await api(path + '/rescue-summary');
  }
  if (version !== revision) return;
  report = data;
  if (report || run) renderReportInfo(meta);
  configureTabs(meta || run);
  const current = $('records').querySelector('[aria-current]');
  if (current) current.scrollIntoView({block: 'nearest'});
  await showTab(query.get('tab'));
}
$('refresh').onclick = () => route();

const TEMPLATES = {
  quant: [
    'quant_plugin_template.py',
    `"""EmbodiQ 自定义量化算法插件模板（上传后自动注册进「新建评测 → 量化方法」）。"""
import torch
from torch import nn
from embodiq.quant.registry import register_method


class MyCustomQuantLinear(nn.Module):
    def __init__(self, weight_q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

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
    `"""EmbodiQ 自定义具身模型适配器模板（实现统一 Policy 闭环动作接口与量化根模块暴露）。"""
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
        """返回允许统一量化器遍历替换 nn.Linear 的根模块字典。"""
        return {"model": self.model}

    def load(self) -> None:
        # TODO: 加载你的模型权重到 cuda:0，并在存在 quant_apply 时应用统一量化
        # self.model = load_my_checkpoint(self.checkpoint).cuda().eval()
        if self.quant_apply is not None and self.model is not None:
            self.quant_report = self.quant_apply(self.quantization_roots(), "custom")

    def reset(self, *, task_id: int, episode_idx: int, task_description: str, seed: int) -> None:
        pass

    def act(self, obs) -> ActionChunk:
        # obs.raw 包含相机图像与关节状态，obs.task_description 为语言指令；返回 [chunk, 7] 动作
        actions = np.zeros((1, 7), dtype=np.float32)
        return ActionChunk(actions=actions, num_valid=1)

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
        my_custom_w4: {label: 'MyCustom (W4G128)', n: 100, success: 88, sr: 0.88, query_p50_ms: 78.5, peak_vram_mib: 4600.0}
      },
      paired_comparisons: {
        my_custom_w4: {n: 100, n11: 87, n10: 3, n01: 1, n00: 9, delta_sr: -0.02, p_value: 0.625,
          validation: {status: 'VALID'}}
      }
    }, null, 2) + '\n'
  ]
};

function downloadTextFile(filename, text) {
  const type = filename.endsWith('.json') ? 'application/json' : 'text/x-python';
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], {type}));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
$('tpl-quant').onclick = () => downloadTextFile(...TEMPLATES.quant);
$('tpl-model').onclick = () => downloadTextFile(...TEMPLATES.model);
$('tpl-report').onclick = () => downloadTextFile(...TEMPLATES.report);

async function scanLocalModels() {
  const host = $('scan-results');
  if (readOnly) {
    host.innerHTML = empty('只读数据快照无法访问服务器磁盘；在服务器运行 embodiq web 后可一键扫描目录。');
    return;
  }
  const path = $('scan-path').value.trim();
  host.innerHTML = empty('正在扫描目录并校验权重文件结构…');
  try {
    const {scanned_root, items} = await api('assets/scan', {path});
    if (!items.length) {
      host.innerHTML = empty(`在 ${scanned_root} 下未检测到模型权重子目录。`);
      return;
    }
    host.innerHTML = table(['权重目录名', '自动识别架构', '体积', '结构完整性校验', '操作'], items.map((it, idx) => [
      `<code>${esc(it.name)}</code>`,
      esc(it.family),
      `${num(it.size_gib, 2)} GiB`,
      `${badge(it.ready ? '校验通过' : '文件缺失', it.ready ? 'pass' : 'warn')} <small>${esc(it.detail)}</small>`,
      it.registered ? badge('已注册', 'pass') : it.ready
        ? `<button type="button" data-reg-idx="${idx}" class="primary">一键注册</button>`
        : '<small>补齐文件后可注册</small>'
    ]));
    for (const btn of host.querySelectorAll('[data-reg-idx]')) {
      btn.onclick = async () => {
        const it = items[Number(btn.dataset.regIdx)];
        btn.disabled = true;
        try {
          await api('assets/register-local', {path: it.path, name: it.name});
          await scanLocalModels();
          await refreshAssetsList();
        } catch (err) {
          alert(err.message || '注册失败');
          btn.disabled = false;
        }
      };
    }
  } catch (err) {
    host.innerHTML = empty(err.message);
  }
}
$('scan-btn').onclick = scanLocalModels;

const folderInput = $('folder-input'), folderBtn = $('folder-upload-btn'), folderStatus = $('folder-status');
folderInput.onchange = () => {
  const files = [...(folderInput.files || [])];
  folderBtn.disabled = readOnly || !files.length;
  folderStatus.textContent = files.length ? `已选文件夹共 ${files.length} 个文件` : '';
};
folderBtn.onclick = async () => {
  const files = [...(folderInput.files || [])];
  if (readOnly || !files.length) return;
  folderBtn.disabled = true;
  try {
    const stripRoot = p => p.includes('/') ? p.slice(p.indexOf('/') + 1) : p;
    const folderName = (files[0].webkitRelativePath || files[0].name).split('/')[0] || 'uploaded_checkpoint';
    const manifest = files.map(f => ({path: stripRoot(f.webkitRelativePath || f.name), size: f.size}));
    folderStatus.textContent = '正在创建分片上传任务…';
    const created = await api('assets', {
      name: folderName, kind: 'checkpoint', family: $('folder-family').value,
      suites: ['libero_10'], files: manifest
    });
    const chunkSize = 4 * 1024 * 1024;
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      for (let off = 0; off < f.size || (f.size === 0 && off === 0); off += chunkSize) {
        const slice = f.slice(off, off + chunkSize);
        const res = await fetch(`/api/assets/${created.id}/files/${i}?offset=${off}`, {
          method: 'PUT',
          headers: {'Content-Type': 'application/octet-stream', 'X-Embodiq-Token': caps.csrf_token},
          body: slice
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.error || `上传失败 (${res.status})`);
        }
        folderStatus.textContent = `正在上传 (${i + 1}/${files.length})：${f.name}…`;
        if (f.size === 0) break;
      }
    }
    const done = await api(`assets/${created.id}/complete`, {});
    folderStatus.textContent = done.status === 'ready'
      ? `文件夹「${folderName}」上传并通过完整性校验！`
      : `已上传，校验提示：${(done.messages || []).join('；')}`;
    folderInput.value = '';
    await refreshAssetsList();
  } catch (err) {
    folderStatus.textContent = err.message || '文件夹上传失败';
    folderBtn.disabled = false;
  }
};

async function refreshAssetsList() {
  const [{plugins: list}, assetRes] = await Promise.all([
    api('plugins'),
    readOnly ? Promise.resolve({assets: []}) : api('assets').catch(() => ({assets: []}))
  ]);
  const rows = [
    ...(assetRes.assets || []).map(a => [esc(a.name), `上传权重目录 (${esc(a.family)} · ${esc(a.status)})`, `assets/${esc(a.id.slice(0, 8))}`]),
    ...list.map(p => [esc(p.name || p.path.split('/').pop()), esc(p.kind || p.type || p.path.split('.').pop()), esc(p.path)])
  ];
  $('plugins').innerHTML = rows.length ? table(['名称', '类型与架构', '存储位置'], rows) :
    empty('暂无额外注册的模型目录或扩展插件。可点击上方「扫描目录并校验结构」一键注册服务器现有模型。');
}

async function plugins() {
  $('scan-btn').disabled = readOnly;
  $('scan-path').disabled = readOnly;
  folderInput.disabled = readOnly;
  await refreshAssetsList();
  if (!readOnly && !$('scan-results').innerHTML.trim()) await scanLocalModels();
}

const upload = $('upload'), fileInput = $('file'), uploadButton = upload.querySelector('button');
$('kind').onchange = () => {
  fileInput.accept = $('kind').value === 'report' ? '.json,.jsonl' : '.py';
  fileInput.value = '';
  uploadButton.disabled = true;
  $('upload-status').textContent = '';
};
fileInput.onchange = () => {
  const file = fileInput.files[0];
  const valid = file && fileInput.accept.split(',').some(ext => file.name.toLowerCase().endsWith(ext));
  $('upload-status').textContent = file && !valid ? '请选择 ' + fileInput.accept + ' 文件。' : '';
  uploadButton.disabled = readOnly || !valid;
};
upload.onsubmit = async event => {
  event.preventDefault();
  if (readOnly || uploadButton.disabled) return;
  uploadButton.disabled = true;
  const file = fileInput.files[0];
  const status = $('upload-status');
  try {
    const content = await file.text();
    if (!content.trim()) throw new Error('文件为空。');
    if (/\.json$/i.test(file.name)) JSON.parse(content);
    if (/\.jsonl$/i.test(file.name)) content.split(/\r?\n/).filter(s => s.trim()).forEach(line => JSON.parse(line));
    const saved = await api('plugins', {name: file.name, content});
    fileInput.value = '';
    status.textContent = '已注册 ' + (saved.path || file.name);
    caps = await api('capabilities');
    await refreshAssetsList();
  } catch (error) {
    status.textContent = error instanceof SyntaxError ? '文件格式错误，请检查 JSON 内容。' : error.message;
    uploadButton.disabled = !fileInput.files.length;
  }
};

const views = {leaderboard: loadBoard, create: loadCreate, runs: loadRecords, assets: plugins};
async function route() {
  const version = ++revision;
  ++tabRevision;
  if (!$('runs').hidden) clearReportPanel();
  clearTimeout(filterTimer);
  const [key, search] = location.hash.slice(1).split('?');
  const view = Object.hasOwn(views, key) ? key : 'leaderboard';
  if (view !== key) history.replaceState(null, '', '#leaderboard');
  if (byId(view).hidden) window.scrollTo(0, 0);
  for (const page of all('.view')) page.hidden = page.id !== view;
  for (const link of all('nav a')) {
    if (link.hash === '#' + view) {
      link.setAttribute('aria-current', 'page');
      document.title = 'EmbodiQ · ' + link.textContent.trim();
    } else link.removeAttribute('aria-current');
  }
  notice();
  if (view === 'runs') bodyPanel.innerHTML = empty('正在读取…');
  try {
    await views[view](new URLSearchParams(search), version);
  } catch (error) {
    if (version === revision) notice(error.message);
  }
}

async function start() {
  for (const note of all('.snapshot, .readonly')) note.hidden = !readOnly;
  fileInput.disabled = readOnly;
  $('kind').disabled = readOnly;
  caps = await api('capabilities');
  window.addEventListener('hashchange', route);
  await route();
}
start().catch(error => notice(error.message));
