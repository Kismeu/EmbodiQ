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
      within('max_vram_mib', row.kernel?.peak_vram_mib ?? row.weights_mib) &&
      within('max_latency_ms', row.kernel?.p95_ms ?? row.query_p50_ms)
    );
    return {...board, entries};
  }

  const json = (body, status = 200) => Response.json(body, {status});
  const missing = () => json({error: '快照中没有对应记录。'}, 404);
  const fetchFile = window.fetch.bind(window);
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
    const report = pathname.match(/^\/api\/reports\/([^/]+)$/);
    const run = pathname.match(/^\/api\/runs\/([^/]+)(\/report)?$/);
    if (report) {
      const id = decodeURIComponent(report[1]);
      if (Object.hasOwn(data.report_details, id)) return json(data.report_details[id]);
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
