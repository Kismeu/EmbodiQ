/* The standalone build loads this transport after the Python snapshot. */
(() => {
  'use strict';
  if (!location.hash) history.replaceState(null, '', '#leaderboard');
  const data = window.EMBODIQ_DEMO;
  if (!data?.read_only) return;

  // Match filter_leaderboard, including its fallbacks when no kernel was measured.
  function leaderboard(query) {
    const board = data.leaderboard;
    const includeOld = query.get('include_superseded') === '1';
    const matches = (key, value) => !query.get(key) || query.get(key) === value;
    const within = (key, value) => !query.get(key) || (value != null && value <= Number(query.get(key)));
    const entries = board.entries.filter(row =>
      (includeOld || row.is_primary !== false) &&
      matches('benchmark', row.benchmark) && matches('model', row.model) &&
      matches('hardware', row.hardware) && matches('method', row.method_id) &&
      matches('method_category', row.method_category) &&
      within('max_vram_mib', row.kernel?.peak_vram_mib ?? row.weights_mib) &&
      within('max_latency_ms', row.kernel?.p95_ms ?? row.query_p50_ms)
    );
    return {...board, entries};
  }

  // The shared app script provides the same pairing and gate calculations as the UI.
  function compare(rep, query) {
    const a = query.get('a')?.trim() || 'fp16';
    const b = query.get('b')?.trim() || rep.entries.find(e => !e.is_baseline)?.method_id || a;
    const limit = Number(query.get('risk_limit')?.trim() || .05);
    if (a === b) return {status:'INVALID', a, b, error:'请选择两个不同的方案进行逐局对照'};
    const c = compareMethodsLocal(rep, a, b);
    if (!c) return {status:'UNAVAILABLE', exact_episodes:false, a, b, error:'缺少可配对的逐局记录。'};
    const {n, n11, n10, n01, n00, aOk, bOk} = c;
    const manifest = c.exact ? rep.episodes_manifest : [];
    const ids = manifest.map(item => item.sample_id);
    const gate = c.ea.is_baseline && evaluateGate({paired:c}, limit);
    const rounded = v => v == null ? null : +v.toFixed(4);
    return {
      status: !c.exact ? 'SUMMARY_ONLY' : !n ? 'UNPAIRED' : n === ids.length ? 'VALID' : 'PARTIAL',
      exact_episodes:c.exact, a, b, a_label:c.ea.short_label, b_label:c.eb.short_label,
      expected_n:c.exact ? ids.length : n, n, n11, n10, n01, n00, a_ok:aOk, b_ok:bOk,
      loss_rate_vs_a:aOk ? rounded(n10/aOk) : null, delta_sr:rounded(c.deltaSr),
      delta_ci95:c.deltaCi95?.map(rounded) ?? null, p_value:c.pValue == null ? null : +c.pValue.toFixed(5),
      gate_vs_fp16:gate ? {status:gate.status, crr:gate.crr, ucb95:gate.ucb, n_fp_ok:gate.nFpOk, limit} : null,
      buckets:Object.fromEntries(Object.entries(c.buckets).map(([key,items]) => [key,items.map(item => item.sample_id)])),
      missing_a:ids.filter(id => !rep.method_outcomes[a][id]),
      missing_b:ids.filter(id => rep.method_outcomes[a][id] && !rep.method_outcomes[b][id])
    };
  }

  const json = (body, status = 200) => Response.json(body, {status});
  const missing = () => json({error: '快照中没有对应记录。'}, 404);
  const fetchFile = window.fetch.bind(window);
  // Basic static servers may ignore Range, leaving a fully buffered video unseekable.
  data.prepareVideo = async path => {
    if (location.protocol === 'file:') return;
    const sw = navigator.serviceWorker;
    if (!sw || sw.controller) return;
    const res = await fetchFile(path, {method:'HEAD'});
    if (res.headers.get('Accept-Ranges') === 'bytes') return;
    await sw.register('./video-ranges.js?v=50');
    await sw.ready;
    if (!sw.controller) await new Promise(resolve => sw.addEventListener('controllerchange', resolve, {once:true}));
  };
  window.fetch = async (input, options = {}) => {
    const {pathname, searchParams} = new URL(input.url ?? input, location.href);
    if (!pathname.startsWith('/api/')) return fetchFile(input, options);
    const method = options.method || input.method || 'GET';
    if (method !== 'GET') return json({error: '只读数据快照不支持修改。'}, 403);
    switch (pathname) {
      case '/api/capabilities': return json(data.capabilities);
      case '/api/leaderboard': return json(leaderboard(searchParams));
      case '/api/reports': return json({reports: data.leaderboard.reports});
      case '/api/doctor': return json(data.doctor_by_report?.[searchParams.get('report')] || data.doctor);
      case '/api/recipes': return json({recipes: data.recipes});
      case '/api/runs': return json({runs: data.runs, errors: []});
      case '/api/plugins': return json({plugins: data.plugins || []});
      case '/api/gpus': return json({gpus: [data.capabilities.default_gpu]});
      case '/api/gpu-memory': return json({status: 'demo', memory: null, message: '只读快照不读取实时显存'});
    }
    const report = pathname.match(/^\/api\/reports\/([^/]+)(\/compare)?$/);
    const run = pathname.match(/^\/api\/runs\/([^/]+)(\/report)?$/);
    if (report) {
      const id = decodeURIComponent(report[1]);
      if (Object.hasOwn(data.report_details, id)) {
        const rep = data.report_details[id];
        return json(report[2] ? compare(rep, searchParams) : rep);
      }
    }
    if (run) {
      const id = decodeURIComponent(run[1]);
      if (run[2] && Object.hasOwn(data.reports, id)) return json(data.reports[id]);
      const record = data.runs.find(item => item.run_id === id);
      if (record && !run[2]) return json(record);
    }
    return missing();
  };
})();
