/* Read-only local transport for the showcase. No model execution or network API. */
(() => {
  'use strict';
  if(!location.hash)location.replace('#leaderboard');
  const data=window.EMBODIQ_DEMO;
  const diagnostics=()=>({reports:data.diagnostics||[]});
  const compare=(body={})=>{
    const model=body.variant_model||body.baseline_model||'openvla';
    const method=body.variant_method||'awq';
    return data.comparisons?.[model+'|'+method]||data.comparisons?.['openvla|awq'];
  };
  const json=(value,status=200)=>Promise.resolve(new Response(JSON.stringify(value),{status,headers:{'Content-Type':'application/json'}}));
  window.fetch=async(input,options={})=>{
    const path=String(input).split('?')[0];
    if(path==='/api/capabilities')return json(data.capabilities);
    if(path==='/api/diagnostics')return json(diagnostics());
    if(path==='/api/plugins'&&!options.method)return json({plugins:[]});
    if(path==='/api/compare'&&options.method)return json(compare(JSON.parse(options.body||'{}')));
    if(path==='/api/gpus')return json({status:'demo',gpus:[0],message:'只读演示，显卡选项不代表本机设备。'});
    if(path==='/api/gpu-memory')return json({status:'demo',memory:null,sampled_at:null,message:'只读演示不读取实时显存，请在正式工作台查看。'});
    if(path==='/api/preview'){
      const request=JSON.parse(options.body||'{}');
      for(const [key,allowed] of [['models',data.capabilities.models],['methods',['fp16','rtn']],['suites',data.capabilities.suites]]){
        if(!Array.isArray(request[key])||!request[key].length||request[key].some(x=>!allowed.includes(x)))return json({error:'请选择支持的模型、方法和任务集合。'},400);
      }
      if(request.profile && request.profile!=='formal')return json({error:'仅支持正式评测。'},400);
      const combinations=request.models.length*request.methods.length,rollouts=combinations*request.suites.length;
      return json({total_stages:rollouts+combinations+1,episodes:rollouts*500,profile:'formal'});
    }
    if(path==='/api/runs'&&!options.method)return json({runs:data.runs,errors:[]});
    const match=path.match(/^\/api\/runs\/([^/]+)(?:\/(report|logs))?$/);
    if(match&&!options.method){
      if(match[2]==='report')return data.reports[match[1]]?json(data.reports[match[1]]):json({error:'演示中没有该报告。'},404);
      if(match[2]==='logs')return json({text:'只读演示不导出原始日志。真实运行中可在这里查看模型加载、评测阶段和错误信息。',truncated:false});
      return json(data.runs.find(run=>run.run_id===match[1])||{});
    }
    return json({error:'这是只读演示，不会启动或修改实验。请安装本地工作台后执行评测。'},403);
  };
  // Report export remains usable offline; no original local file paths included.
  document.addEventListener('click',event=>{
    const link=event.target.closest('a');const match=link?.getAttribute('href')?.match(/^\/api\/runs\/([^/]+)\/report\/(report\.md|cells\.csv|tradeoffs\.svg)$/);
    if(!match)return;event.preventDefault();const report=data.reports[match[1]];if(!report)return;
    const file=match[2];let text,mime;
    if(file==='tradeoffs.svg'){
      document.getElementById('notice').hidden=false;document.getElementById('notice').textContent='演示版提供报告与数据表下载。完整对比图请在本地评测工作台导出。';return;
    }
    if(file==='cells.csv'){
      const fields=Object.keys(report.cells[0]);const quote=x=>'"'+String(x??'').replaceAll('"','""')+'"';
      text='\uFEFF'+[fields,...report.cells.map(row=>fields.map(k=>row[k]))].map(row=>row.map(quote).join(',')).join('\n');mime='text/csv;charset=utf-8';
    }else{
      const models={openvla:'OpenVLA',vla_adapter:'VLA-Adapter',fastwam:'FastWAM'},methods={fp16:'原始精度',rtn:'RTN'},suites={libero_spatial:'空间关系',libero_object:'目标物体',libero_goal:'任务目标',libero_10:'长时程操作'};
      const format=(x,n=2)=>typeof x==='number'&&Number.isFinite(x)?x.toFixed(n):'—';
      const lines=['# EmbodiQ 评测结果','',`共 ${report.n_episodes.toLocaleString('en-US')} 回合；以下为已完成的评测结果。`,'',
        '## 汇总结果','', '| 模型 | 方法 | 所选集合平均成功率 | 查询耗时（毫秒） | 运行峰值显存（GiB） |','|---|---|---:|---:|---:|'];
      for(const r of report.aggregates)lines.push(`| ${models[r.model]} | ${methods[r.method]} | ${format(r.selected_suites_success_rate*100)}% | ${format(r.query_ms,1)} | ${format(r.steady_nvml_gib)} |`);
      lines.push('','## 分集合结果','','| 模型 | 方法 | 任务集合 | 成功率 | 回合数 |','|---|---|---|---:|---:|');
      for(const c of report.cells)lines.push(`| ${models[c.model]} | ${methods[c.method]} | ${suites[c.suite]} | ${format(c.success_rate*100)}% | ${c.n_episodes} |`);
      lines.push('','## 数据说明','',...report.caveats.map(x=>'- '+x));
      text=lines.join('\n')+'\n';mime='text/markdown;charset=utf-8';
    }
    const url=URL.createObjectURL(new Blob([text],{type:mime})),a=document.createElement('a');a.href=url;a.download=file;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
})();
