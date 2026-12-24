'use strict';
const $ = id => document.getElementById(id);
const modelNames = {openvla:'OpenVLA', vla_adapter:'VLA-Adapter', fastwam:'FastWAM'};
const methodNames = {fp16:'原始精度', rtn:'四位量化（RTN）', rtn_mixed:'四位量化＋敏感层（RTN）',awq:'四位量化（AWQ）',gptq:'四位量化（GPTQ）',smoothquant:'八位量化（SmoothQuant）',fp8:'FP8（E4M3）', hsa:'HSA · 待接入'};
const suiteNames = {libero_spatial:'空间关系', libero_object:'目标物体', libero_goal:'任务目标', libero_10:'长时程操作'};
const suiteDescriptions = {libero_spatial:'理解物体的位置关系',libero_object:'识别并操作指定物体',libero_goal:'根据指令完成目标',libero_10:'连续完成多步操作'};
const phases = {planned:'等待开始',starting:'正在启动',preflight:'检查模型与输入',waiting_for_gpu:'等待空闲显卡',running:'正在评测',complete:'已完成',blocked:'需要处理',failed:'运行失败',stopped:'已停止',interrupted:'运行中断',pending:'等待开始'};
const pageInfo = {leaderboard:['公开主榜单','低比特量化的能力保留与资源实测。'],assets:['资产与扩展','上传权重、量化插件、诊断报告和逐局记录。'],run:['评测运行','配置评测并监控实验进度。'],results:['结果与对比','查看逐局对比、成功率和资源结果。'],diagnostics:['深度诊断','核一致性、析因回放、激活漂移与失败归因。']};
const routeAliases = {create:'run',tasks:'run',episodes:'diagnostics'};
routeAliases.configure='run';
let token='', current='', state=null, allRuns=[], refreshing=false, previewRevision=0, reportRevision=0, submitting=false, reportData=null, reportSuite='all', reportMethod='rtn', readingReport=false,reportMode='performance',tradeoffMetric='steady_nvml_gib';
let lastPreview=null,gpuMemoryRequest=null,gpuMemoryRevision=0,gpuMemorySelection=null;
let gpuListLoading=false,gpuListSelection=null;
let uploadCaps=null,assetRows=[],assetFiles=[],assetBusy=false,assetPaused=false,assetRequest=null,assetsRefreshing=false;
function node(tag,text,cls){const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;}
function readableError(message){
  const text=String(message);
  if(/gpu_busy|GPU contention|GPU.*busy|gpu\d+\.lock/.test(text))return '所选显卡正在被其他任务使用。请等待空闲，或选择其他显卡后继续评测。';
  if(/code_changed/.test(text))return '上次运行后源码有改动。可以“使用新代码继续”：已完成的阶段保留，其余阶段用新代码从头重跑，报告会注明；也可以新建评测。';
  if(/inputs or environments changed|inputs, code or environments changed|input identity file changed/.test(text))return '模型、输入数据或运行环境已改变。请新建评测，以免混用不同条件下的结果。';
  if(/output changed|plan was edited|plan changed/.test(text))return '已保存的实验计划或结果发生变化，无法继续使用。请新建评测。';
  if(/missing|not found|No such file/.test(text))return '运行所需的文件或环境不完整，请展开运行日志查看缺失项。';
  if(/lock_busy/.test(text))return '该实验仍有进程在运行，请稍后刷新。';
  if(/Failed to fetch|NetworkError|fetch failed/.test(text))return '暂时无法连接评测服务，请检查服务是否运行后重试。';
  return text;
}
function notice(message='',kind='error'){
  $('notice').classList.toggle('info',!!message&&kind==='info');
  const friendly=readableError(message);$('notice').replaceChildren(document.createTextNode(friendly));$('notice').hidden=!message;
  if(friendly!==String(message)){const details=node('details');details.append(node('summary','查看原始信息'),node('p',String(message)));$('notice').append(details);}
}
async function api(path,body,signal){
  const opts=body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Embodiq-Token':token},body:JSON.stringify(body)};
  if(signal)opts.signal=signal;
  const res=await fetch('/api/'+path,opts);const data=await res.json();
  if(!res.ok)throw new Error(data.error||`请求失败（状态码 ${res.status}）`);return data;
}
function selectedGpu(){
  const input=$('gpu');
  return !input.disabled&&input.value!==''&&input.checkValidity()?Number(input.value):null;
}
// Extra GPUs beside the selected one: stages run in parallel, a rollout is split by task.
function selectedGpus(){
  const first=selectedGpu();if(first===null)return null;
  return [first,...[...$('extra-gpus').querySelectorAll('input:checked')].map(x=>Number(x.value)).filter(g=>g!==first)];
}
function renderExtraGpus(){
  const input=$('gpu'),first=selectedGpu(),kept=new Set([...$('extra-gpus').querySelectorAll('input:checked')].map(x=>x.value));
  const others=input.disabled?[]:[...input.options].map(o=>o.value).filter(v=>v!==''&&Number(v)!==first);
  $('extra-gpus').replaceChildren(...others.map(v=>{const label=node('label',undefined,'choice'),box=node('input');
    box.type='checkbox';box.value=v;box.name='extra-gpus';box.checked=kept.has(v);label.append(box,node('span',`显卡 ${v}`));return label;}));
  $('extra-gpus-field').hidden=!others.length;
}
function describeGpuList(){
  const input=$('gpu'),count=[...input.options].filter(option=>option.value!=='').length;
  $('gpu-list-status').textContent=input.dataset.demo==='true'?'只读演示，显卡选项不代表本机设备。':`检测到 ${count} 张显卡，选择后查看显存。`;
}
async function refreshGpuList(){
  if(gpuListLoading)return;
  gpuListLoading=true;const input=$('gpu');
  if(input.value!=='')gpuListSelection=input.value;
  input.disabled=true;$('refresh-gpus').disabled=true;
  $('gpu-list-status').textContent='正在读取显卡列表…';
  preview();refreshGpuMemory();
  const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),4500);
  try{
    const data=await api('gpus',undefined,controller.signal);
    if(!['ok','demo'].includes(data.status))throw new Error('unavailable');
    if(!Array.isArray(data.gpus)||data.gpus.some(gpu=>!Number.isInteger(gpu)||gpu<0||gpu>255))throw new Error('invalid devices');
    const indices=[...new Set(data.gpus)].sort((a,b)=>a-b),demo=data.status==='demo';
    input.dataset.demo=String(demo);
    input.replaceChildren(...indices.map(gpu=>new Option(`显卡 ${gpu}${demo?'（演示）':''}`,String(gpu))));
    if(!indices.length){
      input.add(new Option('未检测到显卡',''));
      $('gpu-list-status').textContent=data.message||'未检测到显卡，请检查服务器设备后刷新列表。';
    }else{
      input.disabled=false;
      const missing=gpuListSelection!==null&&!indices.includes(Number(gpuListSelection));
      if(missing){input.add(new Option('请重新选择显卡',''),0);input.value='';}
      else input.value=gpuListSelection??String(indices[0]);
      if(missing)$('gpu-list-status').textContent='之前选择的显卡已不在列表中，请重新选择。';else describeGpuList();
    }
    renderExtraGpus();
  }catch(e){
    input.replaceChildren(new Option('显卡列表暂不可用',''));input.disabled=true;
    $('gpu-list-status').textContent='暂无法读取显卡列表，请确认工作台服务已更新，或稍后刷新。';
  }finally{
    clearTimeout(timeout);gpuListLoading=false;$('refresh-gpus').disabled=false;
    await preview();refreshGpuMemory(true);
  }
}
function renderGpuMemory(data){
  const memory=data.memory,valid=data.status==='ok'&&memory&&['total_gib','used_gib','free_gib'].every(k=>Number.isFinite(memory[k]))&&memory.total_gib>0;
  $('gpu-memory-values').hidden=!valid;$('gpu-memory-meter').hidden=!valid;
  if(valid){
    for(const [id,key] of [['free','free_gib'],['used','used_gib'],['total','total_gib']])$('gpu-memory-'+id).replaceChildren(document.createTextNode(memory[key].toFixed(2)),node('small','GiB'));
    $('gpu-memory-meter').value=Math.max(0,Math.min(1,memory.used_gib/memory.total_gib));
    $('gpu-memory-meter').setAttribute('aria-valuetext',`已用 ${memory.used_gib.toFixed(2)} GiB，总计 ${memory.total_gib.toFixed(2)} GiB`);
    const date=new Date(data.sampled_at),time=Number.isNaN(date.getTime())?'':date.toLocaleTimeString('zh-CN',{hour12:false})+' 更新 · ';
    $('gpu-memory-status').textContent=time+'所选显卡 · 每 3 秒刷新';
  }else{
    for(const id of ['free','used','total'])$('gpu-memory-'+id).textContent='—';
    $('gpu-memory-meter').value=0;$('gpu-memory-meter').removeAttribute('aria-valuetext');
    $('gpu-memory-status').textContent=data.message||'暂无法读取显存，请稍后刷新。';
  }
}
async function refreshGpuMemory(force=false){
  if($('view-run').hidden||document.hidden)return;
  const input=$('gpu'),gpu=input.value;
  if(selectedGpu()===null){
    ++gpuMemoryRevision;gpuMemoryRequest?.abort();gpuMemoryRequest=null;gpuMemorySelection=null;
    renderGpuMemory({message:'选择显卡后，显示对应的显存信息。'});return;
  }
  const changed=gpuMemorySelection!==gpu;
  if(gpuMemoryRequest&&!changed&&!force)return;
  gpuMemoryRequest?.abort();const controller=new AbortController(),revision=++gpuMemoryRevision;gpuMemoryRequest=controller;gpuMemorySelection=gpu;
  if(changed)renderGpuMemory({message:'正在读取所选显卡的显存…'});
  const timeout=setTimeout(()=>controller.abort(),4500);
  try{
    const data=await api(`gpu-memory?gpu=${encodeURIComponent(String(Number(gpu)))}`,undefined,controller.signal);
    if(revision===gpuMemoryRevision&&input.value===gpu)renderGpuMemory(data);
  }catch(e){if(revision===gpuMemoryRevision)renderGpuMemory({message:'暂无法读取显存，请确认工作台服务已更新，或稍后刷新。'});}
  finally{clearTimeout(timeout);if(revision===gpuMemoryRevision)gpuMemoryRequest=null;}
}
function choices(id,values,names,enabled=()=>true,selected=()=>true){
  $(id).replaceChildren(...values.map(value=>{const label=node('label',undefined,'choice'),input=node('input'),text=node('span',names[value]||value);
    input.type='checkbox';input.value=value;input.name=id;input.disabled=!enabled(value);input.checked=enabled(value)&&selected(value);
    if(id==='suites')text.append(node('small',suiteDescriptions[value]||''));label.append(input,text);return label;}));
}
function syncCapabilities(caps){
  diagnosticsState.caps=caps;
  $('capability-models').textContent=(caps.models||[]).length;
  $('capability-methods').textContent=(caps.quant_methods||[]).map(x=>methodNames[x]||x).join(' · ')||'—';
  $('capability-benchmarks').textContent=(caps.benchmarks||[]).join(' · ')||'—';
  const methods=[...new Set([...(Object.keys(caps.methods||{})),...(caps.quant_methods||[])])];
  choices('methods',methods,methodNames,x=>(caps.methods||{})[x]==='ready');
  setDiagnosticOptions('diag-model',caps.models||[]);
  setDiagnosticOptions('diag-method',(caps.quant_methods||[]).filter(x=>x!=='fp16'));
}
function selection(){
  const gpus=selectedGpus();
  const body={profile:'formal',gpu:selectedGpu(),wait_seconds:Number($('wait').value),record:$('record').value};
  if(gpus&&gpus.length>1)body.gpus=gpus;
  if($('run-name').value.trim())body.name=$('run-name').value.trim();
  for(const name of ['models','methods','suites'])body[name]=[...$(name).querySelectorAll('input:checked')].map(x=>x.value);
  const weights={};
  for(const select of $('weight-sources').querySelectorAll('select'))if(select.value)(weights[select.dataset.model]??={})[select.dataset.suite]=select.value;
  if(Object.keys(weights).length)body.weights=weights;
  return body;
}

function fileSize(bytes){return bytes>=2**30?`${(bytes/2**30).toFixed(2)} GiB`:bytes>=2**20?`${(bytes/2**20).toFixed(1)} MiB`:bytes>=1024?`${(bytes/1024).toFixed(1)} KiB`:`${bytes} 字节`;}
function assetStep(stage){
  const ids=['asset-step-select','asset-step-upload','asset-step-use'];
  ids.forEach((id,index)=>{const el=$(id);el.classList.toggle('done',index<stage);if(index===stage)el.setAttribute('aria-current','step');else el.removeAttribute('aria-current');});
}
function useAsset(row){
  if(assetBusy||row.status!=='ready'||row.kind!=='checkpoint')return;
  const model=[...$('models').querySelectorAll('input')].find(input=>input.value===row.family&&!input.disabled);
  const suites=[...$('suites').querySelectorAll('input')].filter(input=>row.suites.includes(input.value)&&!input.disabled);
  if(!model||!suites.length){notice('当前评测配置未启用这套权重对应的模型或任务集合，请联系管理员检查配置。');return;}
  for(const input of $('models').querySelectorAll('input'))input.checked=input===model;
  for(const input of $('suites').querySelectorAll('input'))input.checked=suites.includes(input);
  renderWeightSources();
  for(const select of $('weight-sources').querySelectorAll('select'))select.value=row.id;
  $('weight-details').open=true;location.hash='run';showView();preview();
  notice('已选用“'+row.name+'”。请确认量化方法、任务集合与显卡，再点击“开始评测”；当前尚未启动任务。','info');
  window.scrollTo(0,0);
}
function assetUseButton(row){const button=node('button','用于评测');button.type='button';button.disabled=assetBusy;button.onclick=()=>useAsset(row);return button;}
function showAssetOutcome(row){
  $('asset-outcome').hidden=false;
  $('asset-outcome-title').textContent=row.status==='ready'?'权重已保存，可进入评测配置':row.status==='pending'?'文件已保存，等待接口适配':'文件已保存，需要补齐内容';
  $('asset-outcome-message').textContent=row.status==='ready'?'“'+row.name+'”已通过文件结构检查。点击下方按钮即可带入配置；模型加载与任务运行仍需验证。':(row.messages||[]).join('；')||'请查看文件库中的检查结果。';
  $('asset-outcome-actions').replaceChildren(...(row.status==='ready'?[assetUseButton(row)]:[]));
  assetStep(row.status==='ready'?2:1);
}
function renderAssetQuota(data){
  const used=Number.isFinite(data.reserved_bytes)?data.reserved_bytes:null;
  $('asset-storage-limit').textContent=(used===null?`上传额度 ${fileSize(data.limit_bytes)}`:`可用额度 ${fileSize(data.available_bytes)} / ${fileSize(data.limit_bytes)}，已保存及预留 ${fileSize(used)}。`)+` 每批最多 ${data.max_files} 个文件。未完成上传也预留额度；取消后释放。这是上传额度，不是服务器剩余磁盘。`;
}
function renderWeightSources(){
  const previous={};for(const el of $('weight-sources').querySelectorAll('select'))previous[el.dataset.model+'.'+el.dataset.suite]=el.value;
  const {models,suites}=selection(),rows=[];
  for(const model of models)for(const suite of suites){
    const wrap=node('div',undefined,'weight-row'),id=`weight-${model}-${suite}`,label=node('label',`${modelNames[model]} · ${suiteNames[suite]}`),select=node('select');
    label.htmlFor=id;select.id=id;select.dataset.model=model;select.dataset.suite=suite;
    select.add(new Option('服务器默认权重',''));
    for(const asset of assetRows.filter(a=>a.status==='ready'&&a.kind==='checkpoint'&&a.family===model&&a.suites.includes(suite)))select.add(new Option(asset.name,asset.id));
    const old=previous[model+'.'+suite];if([...select.options].some(o=>o.value===old))select.value=old;
    wrap.append(label,select);rows.push(wrap);
  }
  $('weight-sources').replaceChildren(...rows);
}
function renderAssetLibrary(){
  const list=$('asset-library-list');list.replaceChildren();
  $('asset-total').textContent=assetRows.length;
  if(!assetRows.length){list.append(node('p',uploadCaps?.enabled?'尚未上传文件。':'演示版不接收文件；请在真实工作台上传。','empty'));return;}
  const statuses={uploading:'尚未完成',ready:'可选用',pending:'待适配',incomplete:'待补齐'};
  const kinds={checkpoint:'模型权重',model_code:'模型代码',quant_code:'量化代码'};
  const search=$('asset-search').value.trim().toLowerCase(),filter=$('asset-filter').value;
  const rows=assetRows.filter(row=>{
    const matches=filter==='all'||filter==='ready'&&row.status==='ready'||filter==='attention'&&row.status!=='ready'||filter===row.kind;
    return matches&&[row.name,row.family,modelNames[row.family]||'自定义模型',...(row.suites||[]).map(s=>suiteNames[s]||s)].join(' ').toLowerCase().includes(search);
  });
  if(!rows.length){list.append(node('p','没有符合筛选条件的文件。','empty'));return;}
  for(const row of rows){
    const article=node('article',undefined,'asset-record'),head=node('div',undefined,'section-head'),title=node('div');
    article.dataset.assetId=row.id;
    title.append(node('h3',row.name),node('p',`${kinds[row.kind]} · ${modelNames[row.family]||'自定义模型'} · ${row.file_count} 个文件 · ${fileSize(row.total_bytes)}`,'hint'));
    head.append(title,node('span',statuses[row.status]||row.status,`badge ${row.status==='ready'?'complete':row.status==='uploading'?'planned':row.status==='pending'?'pending':'blocked'}`));article.append(head);
    for(const message of row.messages||[])article.append(node('p',message,'hint'));
    if(row.kind==='checkpoint'&&row.suites.length)article.append(node('p','适用集合：'+row.suites.map(s=>suiteNames[s]).join('、'),'hint'));
    if(row.status==='ready'){
      article.append(node('p','文件检查通过，尚不代表模型已通过运行验证。','hint'));
      article.append(assetUseButton(row));
    }
    if(['uploading','pending','incomplete'].includes(row.status)){
      if(row.status==='uploading')article.append(node('p','重新选择相同文件并点击上传，可在本浏览器继续。取消可释放预留空间。','hint'));
      const cancel=node('button',row.status==='uploading'?'取消这次上传':'删除未接入文件','text-button');cancel.type='button';cancel.disabled=assetBusy;
      cancel.onclick=async()=>{cancel.disabled=true;try{await api(`assets/${row.id}/cancel`,{});await refreshAssets();}catch(e){notice(e.message);cancel.disabled=false;}};article.append(cancel);
    }
    if(row.sha256){const detail=node('details',undefined,'technical');detail.append(node('summary','完整性校验'),node('code',row.sha256));article.append(detail);}
    const files=node('details',undefined,'technical');files.append(node('summary','查看文件清单'));
    const content=node('div');files.append(content);
    files.ontoggle=async()=>{
      if(!files.open||files.dataset.loaded)return;files.dataset.loaded='loading';content.replaceChildren(node('p','正在读取…','hint'));
      try{
        const detail=await api('assets/'+row.id),ul=node('ul',undefined,'asset-file-list');
        for(const file of detail.files)ul.append(node('li',file.path+' · '+(row.status==='uploading'?fileSize(file.uploaded)+' / ':'')+fileSize(file.size)));
        content.replaceChildren(ul);files.dataset.loaded='yes';
      }catch(e){content.replaceChildren(node('p',readableError(e.message),'error'));delete files.dataset.loaded;}
    };article.append(files);
    list.append(article);
  }
}
async function refreshAssets(){
  if(!uploadCaps?.enabled){renderAssetLibrary();return;}
  if(assetsRefreshing)return;assetsRefreshing=true;$('asset-refresh').disabled=true;
  try{const data=await api('assets');assetRows=data.assets;renderAssetQuota(data);renderAssetLibrary();renderWeightSources();$('weight-source-status').textContent='只列出与模型和任务集合匹配的完整权重。';await preview();}
  catch(e){$('weight-source-status').textContent='暂时无法读取已上传文件，请在“模型与文件”刷新。';notice(e.message);}
  finally{assetsRefreshing=false;$('asset-refresh').disabled=false;}
}
function assetGuidance(){
  const kind=$('asset-kind').value,family=$('asset-family').value;
  $('asset-suite-field').hidden=kind!=='checkpoint';
  $('asset-guidance').textContent=kind!=='checkpoint'?'可上传代码目录、脚本或压缩包。仅保存，不自动安装依赖、解压或执行；完成适配后才能运行。':family==='custom'?'可以保存新架构的权重，但需先接入模型接口，上传后不会直接加入可运行模型。':family==='fastwam'?'选择一个 .pt/.pth/.ckpt 权重，并同时选择对应的 dataset_stats.json 归一化文件。':'请选择完整权重目录，包含 safetensors 主权重、配置、分词器和归一化文件；VLA-Adapter 还需动作头和状态投影权重。';
}
function restoreUploadForm(){
  try{
    const saved=JSON.parse(localStorage.getItem('embodiq-upload')||'null');if(!saved)return;
    const metadata=JSON.parse(saved.fingerprint)[0];
    $('asset-name').value=metadata.name;
    if([...$('asset-kind').options].some(o=>o.value===metadata.kind))$('asset-kind').value=metadata.kind;
    if([...$('asset-family').options].some(o=>o.value===metadata.family))$('asset-family').value=metadata.family;
    for(const input of $('asset-suites').querySelectorAll('input'))input.checked=metadata.suites.includes(input.value);
    $('asset-progress-text').textContent='有一批文件尚未确认完成。重新选择未修改的同一批文件，可继续上传或确认检查结果。';
  }catch(e){}
}
function chooseAssetFiles(input){
  $('asset-outcome').hidden=true;assetStep(0);
  const picked=[...input.files],directory=input.id==='asset-folder';
  assetFiles=picked.map(file=>({file,path:directory?file.webkitRelativePath.split('/').slice(1).join('/'):file.name})).sort((a,b)=>a.path.localeCompare(b.path));
  $(directory?'asset-files':'asset-folder').value='';
  $('asset-file-summary').textContent=assetFiles.length?`${assetFiles.length} 个文件 · ${fileSize(assetFiles.reduce((s,r)=>s+r.file.size,0))}`:'尚未选择文件。';
  $('asset-file-list').replaceChildren(...assetFiles.slice(0,100).map(r=>node('li',`${r.path} · ${fileSize(r.file.size)}`)));
  if(assetFiles.length>100)$('asset-file-list').append(node('li',`另有 ${assetFiles.length-100} 个文件。`));
  $('asset-upload').disabled=!assetFiles.length||!uploadCaps?.enabled;
  if(!$('asset-name').value&&picked.length)$('asset-name').value=directory?picked[0].webkitRelativePath.split('/')[0]:picked[0].name;
}
function uploadState(busy){
  assetBusy=busy;for(const el of $('asset-form').querySelectorAll('input,select'))el.disabled=busy;
  $('asset-upload').disabled=busy||!assetFiles.length||!uploadCaps?.enabled;$('asset-stop').hidden=!busy;
  for(const el of $('asset-library-list').querySelectorAll('button'))el.disabled=busy;
}
async function uploadChunk(id,index,offset,blob){
  const controller=new AbortController();assetRequest=controller;
  const timeout=setTimeout(()=>controller.abort(),120000);
  try{
    const res=await fetch(`/api/assets/${id}/files/${index}?offset=${offset}`,{method:'POST',headers:{'Content-Type':'application/octet-stream','X-Embodiq-Token':token},body:blob,signal:controller.signal});
    const data=await res.json();if(!res.ok)throw new Error(data.error||'上传失败');return data.uploaded;
  }finally{clearTimeout(timeout);if(assetRequest===controller)assetRequest=null;}
}
async function uploadAsset(event){
  event.preventDefault();if(assetBusy||!assetFiles.length||!uploadCaps?.enabled||!$('asset-form').reportValidity())return;
  const metadata={name:$('asset-name').value,kind:$('asset-kind').value,family:$('asset-family').value,suites:[...$('asset-suites').querySelectorAll('input:checked')].map(el=>el.value),files:assetFiles.map(r=>({path:r.path,size:r.file.size}))};
  if(metadata.kind==='checkpoint'&&!metadata.suites.length){notice('请至少选择一个权重适用的任务集合。');return;}
  const fingerprint=JSON.stringify([metadata,assetFiles.map(r=>r.file.lastModified)]);
  let saved;try{saved=JSON.parse(localStorage.getItem('embodiq-upload')||'null');}catch(e){}
  uploadState(true);assetStep(1);$('asset-outcome').hidden=true;assetPaused=false;notice();$('asset-progress').hidden=false;$('asset-progress').value=0;$('asset-progress-text').textContent='正在准备上传…';
  try{
    let record;
    if(saved?.fingerprint===fingerprint){try{const previous=await api(`assets/${saved.id}`);if(['uploading','ready','pending','incomplete'].includes(previous.status))record=previous;}catch(e){}}
    if(!record){record=await api('assets',metadata);try{localStorage.setItem('embodiq-upload',JSON.stringify({id:record.id,fingerprint}));}catch(e){}}
    let uploaded=record.files.reduce((s,r)=>s+r.uploaded,0),total=metadata.files.reduce((s,r)=>s+r.size,0);
    const update=(text)=>{$('asset-progress').value=total?uploaded/total:0;$('asset-progress-text').textContent=text||`${(total?uploaded/total*100:0).toFixed(1)}% · ${fileSize(uploaded)} / ${fileSize(total)}`;};update();
    for(let index=0;index<assetFiles.length;index++){
      const file=assetFiles[index].file;let offset=record.files[index].uploaded,retries=0;
      const fileLabel=`文件 ${index+1} / ${assetFiles.length} · ${assetFiles[index].path}`;
      while(offset<file.size){
        if(assetPaused)throw new Error('上传已暂停。保持文件不变，再次点击上传即可继续。');
        const previous=offset;
        try{offset=await uploadChunk(record.id,index,offset,file.slice(offset,offset+uploadCaps.chunk_bytes));retries=0;}
        catch(e){
          if(assetPaused)throw new Error('上传已暂停。保持文件不变，再次点击上传即可继续。');
          if(++retries>3)throw e;
          update('连接中断，正在读取已保存的进度…');
          await new Promise(resolve=>setTimeout(resolve,800*retries));
          offset=(await api(`assets/${record.id}`)).files[index].uploaded;
        }
        uploaded+=offset-previous;update(`${(total?uploaded/total*100:0).toFixed(1)}% · ${fileSize(uploaded)} / ${fileSize(total)} · ${fileLabel}`);
      }
    }
    if(assetPaused)throw new Error('上传已暂停，可再次点击继续。');
    $('asset-stop').hidden=true;update('上传完成，正在检查文件并计算完整性校验值…');
    const result=await api(`assets/${record.id}/complete`,{});
    try{localStorage.removeItem('embodiq-upload');}catch(e){}
    $('asset-progress').value=1;$('asset-progress-text').textContent=result.status==='ready'?'文件检查通过。可在“新建评测 → 权重来源”选择。':result.status==='pending'?'文件已保存，待完成模型或量化接口适配。':'文件已保存，但内容不完整，请查看下方缺失项后重新上传完整目录。';
    assetRows=[result,...assetRows.filter(row=>row.id!==result.id)];showAssetOutcome(result);
  }catch(e){$('asset-progress-text').textContent=assetPaused?'上传已暂停，重新点击上传可继续。':'上传未完成：'+readableError(e.message);}
  finally{uploadState(false);for(const button of $('asset-outcome-actions').querySelectorAll('button'))button.disabled=false;await refreshAssets();}
}
async function preview(){
  const revision=++previewRevision;const body=selection();$('submit').disabled=true;
  const summary=$('selection-summary');summary.replaceChildren();
  for(const [label,value] of [['模型',body.models.map(x=>modelNames[x]).join('、')],['量化方法',body.methods.map(x=>methodNames[x]).join('、')],['任务集合',body.suites.map(x=>suiteNames[x]).join('、')],['运行设备',body.gpu===null?'尚未选择':`显卡 ${(body.gpus||[body.gpu]).join('、')}`]])summary.append(node('dt',label),node('dd',value||'尚未选择'));
  const sources=Object.entries(body.weights||{}).flatMap(([model,suites])=>Object.entries(suites).map(([suite,id])=>`${modelNames[model]} · ${suiteNames[suite]}：${assetRows.find(row=>row.id===id)?.name||'已上传权重'}`));
  summary.append(node('dt','权重来源'),node('dd',sources.length?sources.join('；'):'服务器默认权重'));
  if(sources.length<body.models.length*body.suites.length&&sources.length)summary.lastChild.append(node('small','其他组合使用服务器默认权重。'));
  $('profile-note').textContent='每个集合包含 10 项任务，每项重复 50 回合。';
  const missing=[['models','模型'],['methods','量化方法'],['suites','任务集合']].find(([key])=>!body[key].length);
  if(missing){$('estimate').textContent=`请至少选择一个${missing[1]}。`;return;}
  if(body.gpu===null){$('estimate').textContent='请先从列表选择显卡。';return;}
  if(!$('wait').checkValidity()){$('estimate').textContent='请填写有效的等待秒数。';return;}
  try{const data=await api('preview',body);if(revision!==previewRevision)return;
    lastPreview=data;
    $('estimate').replaceChildren(node('span',`共 ${data.episodes.toLocaleString('en-US')} 回合，${data.total_stages} 个执行阶段`),
      node('small',`粗略预计 ${duration(data.estimated_seconds)}（按以往每回合耗时估算，实际取决于显卡与负载）`,'block'));
    if(data.select_stages)$('estimate').append(node('small',`含 ${data.select_stages} 个敏感层选择阶段，VLA-Adapter 每个约 35 分钟，FastWAM 更久；相同权重与数据此前算过时直接复用。`,'block'));
    if(data.quantize_stages)$('estimate').append(node('small',`含 ${data.quantize_stages} 个 AWQ 量化参数生成阶段，每个约 15 分钟；相同权重与校准数据此前生成过时直接复用。`,'block'));
    if(data.large)$('estimate').append(node('small','规模较大，提交前会再次确认。','block warn-text'));
    $('submit').disabled=submitting;
  }catch(e){if(revision===previewRevision)$('estimate').textContent=readableError(e.message);}
}
function stageName(job){
  const [kind,model,method,suite]=job.job_id.split('.');
  if(kind==='report')return {title:'生成评测报告',context:'汇总成功率、响应时间和显存'};
  return {title:kind==='rollout'?'机器人任务评测':kind==='resource'?'速度与显存测量':kind==='quantize'?'生成 AWQ 量化参数':kind==='select'?'选择保留原精度的敏感层':'执行阶段',context:[modelNames[model]||model,methodNames[method]||method,suiteNames[suite]].filter(Boolean).join(' · ')};
}
function stageLabel(job){const name=stageName(job);return `${name.title} · ${name.context}`;}
function dateLabel(run){
  const match=run.run_id.match(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
  return match?`${match[2]}-${match[3]} ${match[4]}:${match[5]}:${match[6]}`:(run.created||'时间未记录');
}
function runLabel(run){return run.name?`${run.name} · ${dateLabel(run)} · ${run.run_id.slice(-4)}`:`${dateLabel(run)} · ${run.models.map(x=>modelNames[x]||x).join(' / ')} · ${run.source==='archive'?'已完成评测':'正式评测'} · ${run.run_id.slice(-4)}`;}
function setOptions(id,options,value){
  const signature=JSON.stringify(options);if($(id).dataset.options!==signature){$(id).replaceChildren(...options.map(([text,v])=>new Option(text,v)));$(id).dataset.options=signature;}$(id).value=value;
}
function clearReport(){reportMode='performance';++reportRevision;reportData=null;reportSuite='all';reportMethod='rtn';$('report').replaceChildren(node('p','选择已完成的实验，点击“读取结果”查看。','empty'));}
function selectRun(id){
  if(id!==current){current=id;clearReport();$('log-stage').value='';if($('recording-details').open)recordingUsage();}
  const run=allRuns.find(x=>x.run_id===id);if(run)renderStatus(run);renderRunList();
  if($('log-details').open)logs().catch(e=>notice(e.message));
}
const gb=bytes=>(bytes/2**30).toFixed(1);
function duration(seconds){if(!finite(seconds))return '';const s=Math.max(0,Math.round(seconds)),h=Math.floor(s/3600),m=Math.floor(s%3600/60);
  if(h>=48)return `约 ${(s/86400).toFixed(1)} 天`;
  return h?`${h} 小时 ${m} 分`:m?`${m} 分 ${s%60} 秒`:`${s} 秒`;}
function stageProgressText(job){
  const p=job.progress;if(!p)return '';
  const spent=p.elapsed_s!=null?`已用 ${duration(p.elapsed_s)}`:'';
  if(job.job_id.startsWith('select.')){
    if(p.state==='reused')return '相同权重与数据的选层结果此前已算出，直接复用';
    if(p.state==='selecting')return `逐组评估量化敏感度：${p.done} / ${p.total} 组${spent?` · ${spent}`:''}`;
    return `正在加载模型（${spent||'刚开始'}）`;
  }
  if(job.job_id.startsWith('quantize.')){
    if(p.state==='reused')return '内容相同的量化参数此前已生成，直接复用';
    if(p.state==='calibrating')return `采集校准激活：${p.done} / ${p.total} 帧${spent?` · ${spent}`:''}`;
    if(p.state==='searching')return `逐组搜索缩放：${p.done} / ${p.total} 组${spent?` · ${spent}`:''}`;
    return `正在加载模型（${spent||'刚开始'}）`;
  }
  if(p.state==='loading')return `正在加载模型与仿真环境（${spent||'刚开始'}）`;
  if(p.episodes_total)return `回合 ${p.episodes_done.toLocaleString('en-US')} / ${p.episodes_total.toLocaleString('en-US')}${p.tasks_started?` · 第 ${p.tasks_started} / ${p.tasks_total} 项任务`:''}${spent?` · ${spent}`:''}`;
  return spent?`运行中 · ${spent}`:'运行中';
}
function renderStatus(data){
  state=data;$('runs').value=current;$('report-run').value=current;
  $('phase').textContent=data.stop_requested&&data.active?'正在停止':phases[data.phase]||'状态待确认';
  $('run-meta').textContent=`${data.source==='archive'?'已完成评测':'正式评测'} · ${data.methods.map(x=>methodNames[x]||x).join('、')} · ${data.suites.map(x=>suiteNames[x]||x).join('、')}${data.gpus?.length?' · 显卡 '+data.gpus.join('、'):data.gpu!==undefined&&data.gpu!==null?' · 显卡 '+data.gpu:''}`;
  $('run-id').textContent=data.run_id;$('count').textContent=data.source==='archive'?`共 ${data.n_episodes.toLocaleString('en-US')} 回合`:`已完成 ${data.completed} / ${data.total} 阶段`;
  if(data.source!=='archive')$('run-meta').textContent+=' · 权重：'+(data.weight_sources?.length?data.weight_sources.map(row=>`${modelNames[row.model]||row.model} / ${suiteNames[row.suite]||row.suite}：${row.name}`).join('；'):'服务器默认权重');
  $('progress').hidden=data.source==='archive';
  const running=data.jobs.find(j=>j.status==='running'&&j.progress),live=$('live-progress');
  if(data.phase==='preflight'&&data.preflight){
    const f=data.preflight;$('progress').max=f.total_bytes||1;$('progress').value=f.done_bytes;
    live.textContent=`正在校验模型与输入：${gb(f.done_bytes)} / ${gb(f.total_bytes)} GB · 第 ${f.files_done} / ${f.files_total} 个文件${f.cached_bytes?`（其中 ${gb(f.cached_bytes)} GB 与上次相同，无需重算）`:''}。首次校验大模型权重可能需要几分钟，之后会快很多。`;
  }else{
    const fraction=running?.progress?.episodes_total?running.progress.episodes_done/running.progress.episodes_total:0;
    $('progress').max=(data.total||1)*100;$('progress').value=Math.round((data.completed+fraction)*100);
    live.textContent=running?`当前：${stageLabel(running)} · ${stageProgressText(running)}`:'';
  }
  live.hidden=!live.textContent;
  $('cancel').disabled=!data.active||data.stop_requested;$('rename-run').disabled=false;$('delete-run').disabled=data.active;$('resume').disabled=data.active||data.phase==='complete';
  $('resume-new-code').hidden=data.active||!data.reasons.some(r=>/code_changed/.test(r));$('load-report').disabled=data.phase!=='complete'||data.active||readingReport;
  $('reasons').textContent=data.reasons.map(readableError).join('\n')||(data.phase==='interrupted'?'执行进程已退出。点击“继续评测”后，将检查已完成结果并恢复运行。':'');
  const signature=JSON.stringify(data.jobs);
  if($('stages').dataset.jobs!==signature){
    $('stages').dataset.jobs=signature;
    $('stages').replaceChildren(...data.jobs.map(job=>{const li=node('li'),name=stageName(job),left=node('div'),right=node('div',undefined,'stage-right');
      left.append(node('span',name.title,'stage-heading'),node('span',name.context,'stage-context'));
      right.append(node('span',job.attempts?`已执行 ${job.attempts} 次`:'尚未执行','stage-attempt'),node('span',phases[job.status]||'已中断',`badge ${job.status}`));
      if(job.progress)left.append(node('span',stageProgressText(job),'stage-progress'));
      if(job.error)left.append(node('span',readableError(job.error),'error'));li.append(left,right);return li;}));
  }
  const selected=$('log-stage').value;
  setOptions('log-stage',[['整体运行日志',''],...data.jobs.map(job=>[stageLabel(job),job.job_id])],data.jobs.some(j=>j.job_id===selected)?selected:'');
}
function renderRunList(){
  const search=$('run-search').value.trim().toLowerCase(),filter=$('run-filter').value;
  const runs=allRuns.filter(run=>{
    const text=[run.run_id,run.name||'',runLabel(run),...run.methods.map(x=>methodNames[x]||x),...run.suites.map(x=>suiteNames[x]||x)].join(' ').toLowerCase();
    const matches=filter==='all'||filter==='active'&&run.active||filter==='complete'&&run.phase==='complete'&&!run.active||filter==='attention'&&!run.active&&['blocked','failed','stopped','interrupted'].includes(run.phase);
    return matches&&text.includes(search);
  });
  $('run-total').textContent=allRuns.length;$('run-empty').hidden=!!runs.length;$('run-empty').textContent=allRuns.length?'没有符合筛选条件的实验。':'还没有评测记录。点击“新建评测”开始。';
  const signature=JSON.stringify([runs,current]);if($('run-rows').dataset.rows===signature)return;$('run-rows').dataset.rows=signature;
  $('run-rows').replaceChildren(...runs.map(run=>{const tr=node('tr',undefined,run.run_id===current?'selected':undefined);
    const title=node('td',run.name||run.models.map(x=>modelNames[x]||x).join(' / '));title.append(node('small',`${run.name?run.models.map(x=>modelNames[x]||x).join(' / ')+' · ':''}${dateLabel(run)} · ${run.source==='archive'?'已完成评测':'正式评测'} · ${run.run_id.slice(-4)}`));
    const status=node('td');status.append(node('span',run.stop_requested&&run.active?'正在停止':phases[run.phase]||'状态待确认',`badge ${run.phase}`));
    const action=node('td'),button=node('button','查看详情','text-button');button.type='button';button.onclick=()=>{selectRun(run.run_id);$('monitor-title').scrollIntoView({block:'start'});};action.append(button);
    if(run.phase==='complete'||run.source==='archive'){const result=node('button','查看结果对比','text-button');result.type='button';result.onclick=()=>{location.hash='results';};action.append(result);}
    tr.append(title,node('td',run.methods.map(x=>methodNames[x]||x).join('、')),node('td',run.suites.map(x=>suiteNames[x]||x).join('、')),status,node('td',run.source==='archive'?`${run.n_episodes.toLocaleString('en-US')} 回合`:`${run.completed} / ${run.total} 阶段`),action);return tr;}));
}
async function logs(){
  if(!current||!$('log-details').open)return;const id=current,stage=$('log-stage').value;
  const data=await api(`runs/${encodeURIComponent(id)}/logs${stage?'?stage='+encodeURIComponent(stage):''}`);
  if(id===current&&stage===$('log-stage').value)$('logs').textContent=(data.truncated?'[日志较长，以下为最近的输出]\n':'')+(data.text||'暂无日志。');
}
async function refresh(){
  if(refreshing)return;refreshing=true;
  try{const data=await api('runs');allRuns=data.runs.filter(run=>run.profile==='formal');$('connection').textContent=window.EMBODIQ_DEMO?'离线演示 · 只读':'已连接 · 每 3 秒更新';$('connection').className='online';
    if(!allRuns.some(run=>run.run_id===current)){current=allRuns[0]?.run_id||'';clearReport();}
    const options=allRuns.length?allRuns.map(run=>[runLabel(run),run.run_id]):[['暂无实验','']];
    setOptions('runs',options,current);setOptions('report-run',options,current);setEpisodeRuns(options);
    renderRunList();renderSummaryRuns();if(current){renderStatus(allRuns.find(run=>run.run_id===current));await logs();}
    if(data.errors.length)notice(`${data.errors.length} 条实验记录无法读取，请检查运行目录。`);
  }catch(e){$('connection').textContent='连接中断';$('connection').className='offline';notice(e.message);}finally{refreshing=false;}
}

const diagnosticsState={reports:[],caps:null,defaultCompared:false,tab:'layers',factorialMethod:''};
function setDiagnosticOptions(id,values,labels=values){
  $(id).replaceChildren(...values.map((value,i)=>new Option(labels[i]||value,value)));
}
function fmtPct(value,digits=3){return (Number(value||0)*100).toFixed(digits)+'%';}
function fmtSignedPct(value){const n=Number(value||0)*100;return (n>=0?'+':'')+n.toFixed(2)+'%';}
function diagnosticCaption(text){return node('p',text,'diagnostic-caption');}
async function runDiagnosticCompare(){
  const body={baseline:$('diag-baseline').value,variant:$('diag-variant').value,baseline_model:$('diag-model').value,variant_model:$('diag-model').value,baseline_method:'fp16',variant_method:$('diag-method').value};
  $('diag-compare').disabled=true;$('diag-compare-status').textContent='正在比较…';
  try{renderCompareResult(await api('compare',body));$('diag-compare-status').textContent='已完成';}
  catch(e){$('diag-compare-status').textContent='';notice(e.message);}
  finally{$('diag-compare').disabled=false;}
}
function shortLayer(name){return String(name||'').replace(/^model\./,'').replace(/^language_model\.model\.layers\./,'llm.L').replace(/^vision_backbone\.fused_featurizer\.blocks\./,'siglip.B').replace(/^vision_backbone\.featurizer\.blocks\./,'dino.B').replace(/^action_head\.model\.mlp_resnet_blocks\./,'act.B');}
function chartPanel(title,height=300,host){
  const section=node('section',undefined,'diagnostic-chart');
  if(title)section.append(node('h3',title));
  const el=node('div',undefined,'echarts-canvas');el.style.height=height+'px';section.append(el);
  if(host)$(host).append(section);
  const chart=echarts.init(el,null,{renderer:'svg'});
  const fit=()=>{if(el.clientWidth>0)chart.resize();};
  if(typeof ResizeObserver!=='undefined')new ResizeObserver(fit).observe(el);
  requestAnimationFrame(fit);
  window.addEventListener('resize',fit,{passive:true});
  return [section,chart];
}
function renderCompareResult(result){
  const wrap=$('diag-compare-result'),n=Number(result.n)||1,validation=result.validation||{status:'unknown',warnings:[]};
  const badge=node('span',validation.status,'badge '+(validation.status==='VALID'?'complete':'failed'));
  const detail=node('small',(validation.errors||[]).concat(validation.warnings||[]).join(' · ')||'校验通过，无附加说明');
  const vbox=node('div',undefined,'validator-status');vbox.append(badge,detail);
  const cards=[['平均成功率变化 (ΔSR)',fmtSignedPct(result.delta_sr),'McNemar p = '+Number(result.p_value).toPrecision(4)],['原本成功 → 量化失败 (n10)',String(result.n10),'占总局数 '+fmtPct(result.n10/n,2)],['原本失败 → 量化成功 (n01)',String(result.n01),'总行为翻转率 '+fmtPct((result.n10+result.n01)/n,2)],['单任务最差退化 (max n10)',fmtPct(result.max_n10_rate,2),'放行门禁 '+result.gate]];
  const kpis=node('div',undefined,'compare-kpis');cards.forEach(([a,b,c],i)=>{const x=node('article',undefined,'compare-kpi '+(i===1?'bad-kpi':i===2?'good-kpi':''));x.append(node('strong',b),node('span',a),node('small',c));kpis.append(x);});
  const [bar,chart]=chartPanel('',135);chart.setOption({tooltip:{trigger:'item',formatter:p=>p.seriesName+'<br>'+p.value+' 局（'+(p.value/n*100).toFixed(2)+'%）'},grid:{left:8,right:8,top:12,bottom:20},xAxis:{type:'value',max:n,show:false},yAxis:{type:'category',data:['逐局结果'],show:false},series:['n11','n10','n01','n00'].map((k,i)=>({name:['稳住 n11','退化 n10','反转 n01','同败 n00'][i],type:'bar',stack:'all',barWidth:42,data:[result[k]||0],itemStyle:{color:['#127a3e','#c0362f','#2a78d6','#8d929b'][i]}}))});
  const table=document.createElement('table');table.className='diagnostic-table compare-tasks';table.innerHTML='<thead><tr><th>套件</th><th>任务</th><th>n</th><th>n10</th><th>n10 率</th><th>ΔSR</th></tr></thead>';const body=document.createElement('tbody');(result.by_task||[]).slice().sort((a,b)=>b.n10_rate-a.n10_rate).slice(0,5).forEach(r=>{const tr=document.createElement('tr');[r.suite,r.task_id,r.n,r.n10,fmtPct(r.n10_rate,2),fmtSignedPct(r.delta_sr)].forEach(x=>tr.append(node('td',x)));body.append(tr);});table.append(body);
  wrap.replaceChildren(vbox,kpis,bar,table,diagnosticCaption('配对结果按同一套件、任务和回合对齐。ΔSR 是整体成功率变化，n10 与 n01 展示方向相反的逐局翻转，因此平均 ΔSR 不能单独揭示局部退化和任务集中风险。'));
}
function renderScatter(points){
  const [panel,chart]=chartPanel('精度–延迟二维散点图',330),data=points.map(p=>({name:p.name,value:[p.x,p.y],compression:p.compression}));
  chart.setOption({tooltip:{formatter:p=>{const d=p.data;return d.name+'<br>P50 '+d.value[0].toFixed(3)+' ms<br>相对 L2 '+d.value[1].toFixed(3)+'%<br>压缩比 '+d.compression.toFixed(2)+'×';}},grid:{left:62,right:30,top:24,bottom:52},xAxis:{name:'实测 P50 延迟（ms）',nameLocation:'middle',nameGap:32,type:'value'},yAxis:{name:'相对 L2 误差（%）',nameLocation:'middle',nameGap:42,type:'value'},series:[{type:'scatter',symbolSize:12,data,itemStyle:{color:'#2a78d6'},markLine:{silent:true,data:[{xAxis:points.find(p=>p.name==='FP16')?.x,label:{formatter:'FP16 参考'}}],lineStyle:{type:'dashed',color:'#8d929b'}}}]});return panel;
}
function renderGroupedErrorBars(rows){
  const [panel,chart]=chartPanel('Fake vs Real 核相对误差',Math.max(240,rows.length*56));chart.setOption({tooltip:{trigger:'axis',valueFormatter:v=>(v*100).toFixed(3)+'%'},legend:{data:['Fake','Real']},grid:{left:90,right:24,top:38,bottom:24},xAxis:{type:'value',axisLabel:{formatter:v=>(v*100).toFixed(2)+'%'}},yAxis:{type:'category',data:rows.map(x=>x.name)},series:[{name:'Fake',type:'bar',data:rows.map(x=>x.fake),itemStyle:{color:'#8a5a00'}},{name:'Real',type:'bar',data:rows.map(x=>x.real),itemStyle:{color:'#2a78d6'}}]});return panel;
}
function moduleFactorialPane(method,row,names){
  const f=row.factorial||{},pane=node('section',undefined,'diagnostic-pane-tab');pane.id='diag-factorial-pane';const pills=node('div',undefined,'method-pills');names.forEach(name=>{const b=node('button',name,'pill '+(name===method?'active':''));b.type='button';b.onclick=()=>{diagnosticsState.factorialMethod=name;const r=diagnosticsState.reports.find(x=>x.path===$('diag-report').value)?.report;if(r)renderDiagnosticReport(r);};pills.append(b);});pane.append(pills);
  const main=Object.entries(f.main_effects||{}),inter=Object.entries(f.interactions||{}),[mp,mc]=chartPanel('模块主效应',Math.max(220,main.length*36)),[ip,ic]=chartPanel('二阶交互项',Math.max(220,inter.length*36));mc.setOption({tooltip:{trigger:'axis'},grid:{left:120,right:25,top:18,bottom:25},xAxis:{type:'value'},yAxis:{type:'category',data:main.map(x=>x[0])},series:[{type:'bar',data:main.map(x=>x[1]),itemStyle:{color:'#2a78d6'}}]});ic.setOption({tooltip:{trigger:'axis'},grid:{left:120,right:25,top:18,bottom:25},xAxis:{type:'value'},yAxis:{type:'category',data:inter.map(x=>x[0])},series:[{type:'bar',data:inter.map(x=>({value:x[1],itemStyle:{color:x[1]<0?'#247a4b':'#c0362f'}}))}]});pane.append(mp,ip);if((f.non_monotonic||[]).length)pane.append(node('p','非单调组合：'+f.non_monotonic.join('、'),'diagnostic-warn'));const details=document.createElement('details');details.className='diagnostic-details';details.innerHTML='<summary>展开全部 2^k 组合原始 MAE</summary>';const table=document.createElement('table');table.className='diagnostic-table';table.innerHTML='<thead><tr><th>组合</th><th>MAE</th></tr></thead>';const body=document.createElement('tbody');Object.entries(f.errors||{}).forEach(([k,v])=>{const tr=document.createElement('tr');tr.append(node('td',k),node('td',Number(v).toFixed(8)));body.append(tr);});table.append(body);details.append(table);pane.append(details,diagnosticCaption('主效应是单独量化一个模块组带来的平均 MAE 增量。二阶交互 I_AB = e11 − e10 − e01 + e00，用于观察两个模块串联后的误差放大或抵消。'));return pane;
}
function selectorData(report){
  const d=report.layer_selector||report.selector||report;
  const source=d.params||report.params;
  if(!source)return null;
  const diag=d.diagnostics||report.diagnostics||{};
  const scenes=Object.values(diag.scenes||{});
  const restore={};
  for(const name of Object.keys(source)){
    const vals=scenes.map(x=>Number(x.restore_gain?.[name]||0));
    restore[name]=vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:0;
  }
  const taylor=d.taylor||report.taylor||{};
  const density=d.taylor_density||report.taylor_density||Object.fromEntries(Object.keys(source).map(name=>[name,Number(taylor[name]||0)/Number(source[name]||1)]));
  const rawKeep=d.keep_bf16||report.keep_bf16||report.keep_fine?.keep_bf16||[];
  const keep=rawKeep.map(x=>source[x]!=null?x:(source['model.'+x]!=null?'model.'+x:x));
  return {params:source,restore,density,keep,report:report.schema||'diagnostic'};
}
function budgetLayerPane(report){
  const d=selectorData(report);if(!d)return null;
  const pane=node('section',undefined,'layer-budget-pane'),title=node('h3','交互式选层与预算调试');
  const controls=node('div',undefined,'layer-budget-controls');
  const budget=node('label','保留预算 ','layer-budget-field'),range=document.createElement('input');
  range.type='range';range.min=1;range.max=15;range.step=.5;range.value=5;
  const budgetValue=node('strong','5%');budget.append(range,budgetValue);
  const strategy=node('label','选层策略 ','layer-budget-field'),select=document.createElement('select');
  [['restore','按恢复收益'],['density','按单位参数密度'],['manual','手动勾选']].forEach(([value,label])=>select.append(new Option(label,value)));
  strategy.append(select);controls.append(budget,strategy);
  const summary=node('p',undefined,'layer-budget-summary'),list=node('div',undefined,'layer-budget-list');
  const all=Object.keys(d.params),total=all.reduce((n,x)=>n+Number(d.params[x]||0),0);
  let selected=[];
  const valueOf=(name,kind)=>kind==='density'?Number(d.density[name]||0):Number(d.restore[name]||0);
  function choose(kind,budget){
    if(kind==='manual')return selected;
    const ordered=all.slice().sort((a,b)=>valueOf(b,kind)-valueOf(a,kind));
    let used=0,out=[];for(const name of ordered){const n=Number(d.params[name]||0);if(used+n<=total*budget){out.push(name);used+=n;}}
    return out;
  }
  function render(){
    const kind=select.value, ratio=Number(range.value)/100;
    if(kind!=='manual')selected=choose(kind,ratio);
    const ranked=all.slice().sort((a,b)=>(selected.includes(b)-selected.includes(a))||(valueOf(b,kind==='manual'?'restore':kind)-valueOf(a,kind==='manual'?'restore':kind))).slice(0,40);
    list.replaceChildren(...ranked.map(name=>{const label=node('label',undefined,'layer-budget-row'),box=document.createElement('input');box.type='checkbox';box.checked=selected.includes(name);box.onchange=()=>{if(box.checked){if(!selected.includes(name))selected.push(name);}else{selected=selected.filter(x=>x!==name);}select.value='manual';render();};box.dataset.layer=name;label.append(box,node('span',name),node('small',Number(d.params[name]).toLocaleString('en-US')+' 参数'));return label;}));
    const kept=selected.reduce((n,x)=>n+Number(d.params[x]||0),0),pct=total?kept/total*100:0,bytes=(total-kept)*.53125+kept*2,compression=total*2/bytes;
    budgetValue.textContent=range.value+'%';summary.textContent='已选 '+selected.length+' 层 · '+kept.toLocaleString('en-US')+' 参数（'+pct.toFixed(2)+'%）· 估算 W4+FP16 混合压缩比 '+compression.toFixed(2)+'×';
  }
  function exportKeep(){
    const payload={schema:'embodiq/keep_bf16/1',keep_bf16:selected,budget_ratio:Number(range.value)/100,kept_params:selected.reduce((n,x)=>n+Number(d.params[x]||0),0),source_report:d.report,selection:select.value};
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)+'\n'],{type:'application/json'}));a.download='keep_bf16.json';a.click();URL.revokeObjectURL(a.href);
  }
  range.oninput=render;select.onchange=render;
  const exportButton=node('button','导出 keep_bf16.json','primary');exportButton.type='button';exportButton.onclick=exportKeep;
  pane.append(title,controls,summary,list,exportButton,diagnosticCaption('保留层以 FP16 执行，其余候选层使用 W4。自动策略按预算约束选择，手动策略用于检查具体层对参数占比和混合压缩的影响。'));
  selected=d.keep.slice();render();return pane;
}
function fineFactorialPane(report){
  const d=report.diagnostics||{},scene=Object.values(d.scenes||{})[0]||{},pane=node('section',undefined,'diagnostic-pane-tab');pane.id='diag-factorial-pane';const runs=report.results||{},labels={uniform:'Uniform W4',isolated:'Isolated single-layer',coarse:'Coarse module',fine:'Fine + interaction'},names=Object.keys(runs);
  const budget=budgetLayerPane(report);if(budget)pane.append(budget);
  if(names.length){const [pp,pc]=chartPanel('留出任务动作误差',300);pc.setOption({tooltip:{trigger:'axis'},legend:{data:['MAE','相对 L2']},grid:{left:150,right:24,top:35,bottom:25},xAxis:{type:'value'},yAxis:{type:'category',data:names.map(x=>labels[x]||x)},series:[{name:'MAE',type:'bar',data:names.map(x=>runs[x].metrics.pooled.mae),itemStyle:{color:'#2a78d6'}},{name:'相对 L2',type:'bar',data:names.map(x=>runs[x].metrics.pooled.rel_l2),itemStyle:{color:'#8a5a00'}}]});pane.append(pp);}
  const top=Object.entries(d.ranks||{}),[sp,sc]=chartPanel('Top 层双向敏感度',Math.max(300,top.length*32));sc.setOption({tooltip:{trigger:'axis'},legend:{data:['孤立误差','恢复收益']},grid:{left:16,right:25,top:35,bottom:25,containLabel:true},xAxis:{type:'value'},yAxis:{type:'category',data:top.map(x=>shortLayer(x[0]))},series:[{name:'孤立误差',type:'bar',data:top.map(([p])=>({value:scene.isolated?.[p]||0,itemStyle:{color:(d.ranks[p]?.conflict||0)>8?'#c0362f':'#d98b83'}}))},{name:'恢复收益',type:'bar',data:top.map(([p])=>({value:scene.restore_gain?.[p]||0,itemStyle:{color:(d.ranks[p]?.conflict||0)>8?'#2a78d6':'#76a7dc'}}))}]});
  const top8=d.top_k||[],[hp,hc]=chartPanel('Top-8 跨层交互热力图',430),matrix=scene.interactions||{};hc.setOption({tooltip:{formatter:p=>top8[p.value[1]]+' × '+top8[p.value[0]]+'<br>I = '+Number(p.value[2]).toFixed(7)},grid:{left:16,right:20,top:20,bottom:56,containLabel:true},xAxis:{type:'category',data:top8.map(shortLayer),axisLabel:{rotate:35,interval:0}},yAxis:{type:'category',data:top8.map(shortLayer)},visualMap:(()=>{const vals=top8.flatMap(a=>top8.map(b=>Number(matrix[a]?.[b]||0))),span=Math.max(1e-6,...vals.map(Math.abs));return {min:-span,max:span,calculable:true,orient:'horizontal',left:'center',bottom:5,inRange:{color:['#2a78d6','#f7f7f7','#c0362f']}}})(),series:[{type:'heatmap',data:top8.flatMap((a,i)=>top8.map((b,j)=>[j,i,Number(matrix[a]?.[b]||0)]))}]});pane.append(sp,hp,diagnosticCaption('主效应与恢复收益分别观察单层局部误差和全量化背景下的恢复价值。热力图使用 Iij = eij − ei − ej + e0，蓝色表示误差抵消，红色表示误差放大。'));return pane;
}
function closedLoopComparePane(report){
  const groups=report.groups||{},names=Object.keys(groups),title=(report.benchmark==='liberoplus'?'扰动闭环对比':'闭环多方法对比')+'（'+names.length+' 组 · 成功率与平均步数）';
  const [panel,chart]=chartPanel(title,350);
  chart.setOption({tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},legend:{data:['成功率','平均环境步数']},grid:{left:60,right:60,top:40,bottom:20,containLabel:true},xAxis:{type:'category',data:names.map(k=>groups[k].label||k),axisLabel:{rotate:names.length>5?20:0,interval:0}},yAxis:[{type:'value',name:'成功率',min:0,max:1,axisLabel:{formatter:v=>(v*100).toFixed(0)+'%'}},{type:'value',name:'平均步数',min:0}],series:[{name:'成功率',type:'bar',yAxisIndex:0,data:names.map(k=>groups[k].sr??0),itemStyle:{color:'#2a78d6'}},{name:'平均环境步数',type:'bar',yAxisIndex:1,data:names.map(k=>groups[k].mean_env_steps??0),itemStyle:{color:'#8a5a00'}}]});
  const table=document.createElement('table');table.className='diagnostic-table';table.innerHTML='<thead><tr><th>配置</th><th>成功率</th><th>ΔSR</th><th>n10 / n01</th><th>p-value</th><th>权重显存 (MiB)</th><th>Query P50 (ms)</th><th>Validator / Gate</th></tr></thead>';
  const body=document.createElement('tbody');
  names.forEach(k=>{const g=groups[k],c=report.paired_comparisons?.[k],v=c?.validation?.status||'BASE',gate=c?.gate||'BASE',tr=document.createElement('tr');[g.label||k,fmtPct(g.sr,1)+' ('+g.success+'/'+g.n+')',c?((c.delta_sr>=0?'+':'')+(c.delta_sr*100).toFixed(2)+' pp'):'—',c?(c.n10+' / '+c.n01):'—',c?.p_value!=null?Number(c.p_value).toPrecision(3):'—',g.weights_mib!=null?Number(g.weights_mib).toFixed(1):'—',g.query_p50_ms!=null?Number(g.query_p50_ms).toFixed(1):'—',v+' / '+gate].forEach(x=>tr.append(node('td',x)));body.append(tr);});
  table.append(body);panel.append(table,diagnosticCaption('所有配置在同一 checkpoint、相同随机种子与相同初始状态上逐局配对评测；n10 表示 FP 成功但量化失败的退化局数，n01 表示反向翻转局数；p-value 为 McNemar 精确双侧检验。'));
  const firstCat=groups[names[0]]?.by_category;
  if(firstCat){const cats=Object.keys(firstCat).sort(),palette=['#1f3a5f','#2a78d6','#1c8b6f','#7a94c9','#8a5a00','#c0362f','#6b5b95'];
    const [cp,cc]=chartPanel('按扰动类别拆解成功率',340);
    cc.setOption({tooltip:{trigger:'axis',axisPointer:{type:'shadow'},valueFormatter:v=>(v*100).toFixed(1)+'%'},legend:{type:'scroll',top:0},grid:{left:55,right:20,top:46,bottom:56},xAxis:{type:'category',data:cats,axisLabel:{rotate:18,interval:0}},yAxis:{type:'value',min:0,max:1,axisLabel:{formatter:v=>(v*100).toFixed(0)+'%'}},series:names.map((k,i)=>({name:groups[k].label||k,type:'bar',data:cats.map(cat=>groups[k].by_category?.[cat]?.sr??0),itemStyle:{color:palette[i%palette.length]}}))});
    panel.append(cp,diagnosticCaption('按 LIBERO-Plus 扰动类型逐项比较各量化配置相对 FP16 的退化集中区域。'));
  }
  return panel;
}
function kernelBenchPane(report){
  const rows=report.results||{},names=Object.keys(rows).filter(k=>!rows[k].error);
  const [panel,chart]=chartPanel('真实内核延迟与显存对比（batch=1 · '+(report.device||'GPU')+'）',330);
  chart.setOption({tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},legend:{data:['P50 延迟 (ms)','权重+Buffer (MiB)','峰值显存 (MiB)']},grid:{left:65,right:65,top:42,bottom:55},xAxis:{type:'category',data:names},yAxis:[{type:'value',name:'ms'},{type:'value',name:'MiB'}],series:[{name:'P50 延迟 (ms)',type:'bar',yAxisIndex:0,data:names.map(k=>rows[k].p50_ms),itemStyle:{color:'#c0362f'}},{name:'权重+Buffer (MiB)',type:'bar',yAxisIndex:1,data:names.map(k=>rows[k].weights_mib),itemStyle:{color:'#2a78d6'}},{name:'峰值显存 (MiB)',type:'bar',yAxisIndex:1,data:names.map(k=>rows[k].peak_alloc_mib),itemStyle:{color:'#8a5a00'}}]});
  const baseP=rows.fp16?.p50_ms,baseM=rows.fp16?.weights_mib,table=document.createElement('table');
  table.className='diagnostic-table';table.innerHTML='<thead><tr><th>内核 / 方法</th><th>P50 (ms)</th><th>P95 (ms)</th><th>相对 FP16 加速</th><th>权重+Buffer (MiB)</th><th>压缩比</th><th>峰值显存 (MiB)</th></tr></thead>';
  const body=document.createElement('tbody');
  names.forEach(k=>{const r=rows[k],tr=document.createElement('tr');[k,r.p50_ms.toFixed(2),r.p95_ms.toFixed(2),baseP?(baseP/r.p50_ms).toFixed(2)+'×':'—',r.weights_mib.toFixed(1),baseM?(baseM/r.weights_mib).toFixed(2)+'×':'—',r.peak_alloc_mib.toFixed(1)].forEach(v=>tr.append(node('td',v)));body.append(tr);});
  table.append(body);panel.append(table,diagnosticCaption('实测单帧 batch=1 端到端动作查询耗时与显存占用，直观展示理论压缩比与真实硬件加速比之间的差距（Fake-to-Real）。'));
  return panel;
}
function driftPane(report,methods){
  const pane=node('section',undefined,'diagnostic-pane-tab');pane.id='diag-drift-pane';const rows=Object.entries(report.fp_drift||{}).flatMap(([label,layers])=>Object.entries(layers).map(([path,d])=>['FP16',label,path,d]));Object.entries(methods).forEach(([name,row])=>Object.entries(row.drift||{}).forEach(([label,layers])=>Object.entries(layers).forEach(([path,d])=>rows.push([name,label,path,d]))));rows.sort((a,b)=>b[3].max_ratio-a[3].max_ratio);const top=rows.slice(0,12);if(!top.length){pane.append(node('p','该报告没有可渲染的逐层激活漂移记录。','empty'));return pane;}const [panel,chart]=chartPanel('校准量程溢出检测',Math.max(280,top.length*34));chart.setOption({tooltip:{trigger:'axis',formatter:p=>{const v=p[0].value;return p[0].name+'<br>max_ratio '+(v*100).toFixed(1)+'% ('+(v>1?'+':'')+((v-1)*100).toFixed(1)+'%)';}},grid:{left:16,right:40,top:18,bottom:28,containLabel:true},xAxis:{type:'value',max:Math.max(1.05,...top.map(x=>x[3].max_ratio)),axisLabel:{formatter:v=>(v*100).toFixed(0)+'%'}},yAxis:{type:'category',data:top.map(x=>x[0]+' · '+shortLayer(x[2]))},series:[{type:'bar',data:top.map(x=>x[3].max_ratio),itemStyle:{color:'#2a78d6'},markLine:{silent:true,data:[{xAxis:1}],lineStyle:{color:'#c0362f',type:'dashed'}}}]});pane.append(panel);const details=document.createElement('details');details.className='diagnostic-details';details.innerHTML='<summary>展开全部逐层漂移明细</summary>';const table=document.createElement('table');table.className='diagnostic-table';table.innerHTML='<thead><tr><th>方法</th><th>输入</th><th>层</th><th>max_ratio</th><th>clip_rate</th><th>p99_ratio</th></tr></thead>';const body=document.createElement('tbody');rows.forEach(([n,l,p,d])=>{const tr=document.createElement('tr');[n,l,p,Number(d.max_ratio).toFixed(4),fmtPct(d.clip_rate,4),Number(d.p99_ratio||0).toFixed(4)].forEach(v=>tr.append(node('td',v)));body.append(tr);});table.append(body);details.append(table);pane.append(details,diagnosticCaption('离线校准设定每层量化上限，推理时峰值突破 100% 红色虚线即发生截断失真。max_ratio 是观测峰值相对校准上限的倍数，clip_rate 是超出范围的元素比例。'));return pane;
}

function closedLoopPane(report){
  const cells=report.cells||{},matrix=report.latency_matrix||{},names=['fp_fp','q_fp','fp_q','q_q'],labels={fp_fp:'FP 数值 × FP 时延',q_fp:'量化数值 × FP 时延',fp_q:'FP 数值 × 量化时延',q_q:'量化数值 × 量化时延'};
  const [panel,chart]=chartPanel('闭环 2×2 成功率与平均步数',340);
  chart.setOption({tooltip:{trigger:'axis',axisPointer:{type:'shadow'},valueFormatter:v=>typeof v==='number'?v.toFixed(3):v},legend:{data:['成功率','平均环境步数']},grid:{left:70,right:70,top:40,bottom:65},xAxis:{type:'category',data:names.map(x=>labels[x])},yAxis:[{type:'value',name:'成功率',min:0,max:1,axisLabel:{formatter:v=>(v*100).toFixed(0)+'%'}},{type:'value',name:'平均步数',min:0}],series:[{name:'成功率',type:'bar',yAxisIndex:0,data:names.map(x=>cells[x]?.sr??(cells[x]?.n?cells[x].success/cells[x].n:0)),itemStyle:{color:'#2a78d6'}},{name:'平均环境步数',type:'bar',yAxisIndex:1,data:names.map(x=>cells[x]?.mean_env_steps??0),itemStyle:{color:'#8a5a00'}}]});
  const pair=Object.values(report.paired_comparisons||{}).find(x=>x.validation),validation=pair?.validation||{status:'unknown',warnings:[]};
  const badge=node('span',validation.status,'badge '+(validation.status==='VALID'?'complete':validation.status==='INVALID'?'failed':'running'));
  const detail=node('small',(validation.errors||[]).concat(validation.warnings||[]).join(' · ')||'闭环报告未附带额外校验说明');
  const status=node('div',undefined,'validator-status');status.append(badge,detail);
  const effect=node('div',undefined,'closed-loop-effects');
  for(const [key,label] of [['numeric_effect','numeric_effect'],['timing_effect','timing_effect'],['interaction','interaction']])effect.append(node('span',label+' = '+Number(matrix[key]||0).toFixed(4)));
  panel.append(status,effect);
  return panel;
}

const REPORT_LABELS={
  'closed_loop_vla_adapter_liberoplus_v1.json':'VLA-Adapter · LIBERO-Plus 六类扰动闭环（72 任务主对比 + 校准消融）',
  'closed_loop_vla_adapter_long_v1.json':'VLA-Adapter · LIBERO-Long 多方法闭环总榜（11 组 · 440 回合）',
  'vla_adapter_long_selector_v1.json':'VLA-Adapter · LIBERO-Long 345 层选层与 Rollout 量程溢出',
  'kernel_bench_vla_adapter_v1.json':'VLA-Adapter · 真实硬件内核延迟与显存基准（A800 batch=1）',
  'closed_loop_vla_adapter_spatial_v1.json':'VLA-Adapter · LIBERO-Spatial 2×2 数值×时延解耦（80 回合）',
  'closed_loop_openvla7b_long_v1.json':'OpenVLA-7B · LIBERO-Long 跨架构闭环对照（30 回合）',
  'pi05_fine_grained_selector_v1.json':'π0.5 · 216 层细粒度选层与留出泛化验证',
  'pi05_cross_module_v1.json':'π0.5 · 跨模块量化与 2^k 交互诊断（bread_global）',
  'pi05_eggplant_cross_module_v1.json':'π0.5 · 跨模块量化与 2^k 交互诊断（eggplant_in_bowl）',
  'pi05_vision_block0_v1.json':'π0.5 · Vision Block0 量化与漂移诊断',
};
const REPORT_ORDER=Object.keys(REPORT_LABELS);
function reportTitle(item){return REPORT_LABELS[item.name]||item.name.replace(/\.json$/,'');}
function renderDiagnosticReport(report){
  const wrap=$('diag-report-view'),methods=Object.entries(report.methods||{}).filter(([,r])=>r&&r.conformance),timing=report.timing||{};methods.sort((a,b)=>(a[1].conformance?.real?.rel_l2||0)-(b[1].conformance?.real?.rel_l2||0));
  const precision=node('section',undefined,'diagnostic-pane-tab');precision.id='diag-precision-pane';
  if(report.cells&&report.latency_matrix)precision.append(closedLoopPane(report));
  if(report.schema==='closed_loop_mixed_compare_v1'&&report.groups)precision.append(closedLoopComparePane(report));
  if(report.schema==='kernel_bench_v1'&&report.results)precision.append(kernelBenchPane(report));
  if(methods.length){const table=document.createElement('table');table.className='diagnostic-table';table.innerHTML='<thead><tr><th>方法</th><th>MAE</th><th>相对 L2</th><th>余弦</th><th>压缩比</th><th>P50 延迟（ms）</th></tr></thead>';const body=document.createElement('tbody');methods.forEach(([name,row])=>{const real=row.conformance?.real||{},tr=document.createElement('tr');[name,Number(real.mae||0).toFixed(6),fmtPct(real.rel_l2,3),Number(real.cos_sim||0).toFixed(6),row.bytes&&report.fp_bytes?(report.fp_bytes/row.bytes).toFixed(2)+'×':'—',timing[name]?.p50==null?'—':Number(timing[name].p50).toFixed(3)].forEach(v=>tr.append(node('td',v)));body.append(tr);});table.append(body);precision.append(table);}
  const points=[];if(timing.fp16)points.push({name:'FP16',x:timing.fp16.p50,y:0,compression:1});methods.forEach(([name,row])=>{if(timing[name]?.p50!=null)points.push({name,x:timing[name].p50,y:(row.conformance?.real?.rel_l2||0)*100,compression:row.bytes&&report.fp_bytes?report.fp_bytes/row.bytes:1});});if(points.length>1)precision.append(renderScatter(points),diagnosticCaption('横轴为 batch=1 实测 P50 延迟，纵轴为相对 L2 误差百分比，标注压缩比。左下角代表更低误差与更低延迟。'));
  const bars=methods.map(([name,row])=>({name,fake:row.conformance?.fake?.rel_l2||0,real:row.conformance?.real?.rel_l2||0}));if(bars.length)precision.append(renderGroupedErrorBars(bars),diagnosticCaption('Fake 与 Real 均相对 FP 输出计算相对 L2 误差，单位为百分比。'));
  const hasPrecision=precision.childElementCount>0;
  if(!hasPrecision)precision.append(node('p','当前实验为逐层选层 / 漂移专项诊断，请查看已点亮的子页标签。','empty'));
  let factor;
  if(report.diagnostics?.ranks){factor=fineFactorialPane(report);}
  else if(methods.length&&methods.some(([,r])=>r.factorial)){factor=moduleFactorialPane(methods[0][0],methods[0][1],methods.map(x=>x[0]));}
  else{factor=node('section',undefined,'diagnostic-pane-tab');factor.id='diag-factorial-pane';factor.append(node('p','当前闭环对比实验不包含逐层交互矩阵，请切换至“345 层选层”或“π0.5 选层”实验查看。','empty'));}
  const hasFactorial=Boolean(report.diagnostics?.ranks||(methods.length&&methods.some(([,r])=>r.factorial)));
  const drift=driftPane(report,report.methods||{});
  const hasDrift=!drift.querySelector('.empty');
  wrap.replaceChildren(precision,factor,drift);
  const avail={layers:hasPrecision,factorial:hasFactorial,drift:hasDrift};
  const names={layers:'精度与延迟对比',factorial:'模块敏感度与交互',drift:'校准量程溢出检测'};
  for(const [k,id] of [['layers','diag-tab-layers'],['factorial','diag-tab-factorial'],['drift','diag-tab-drift']]){
    const btn=$(id);btn.disabled=!avail[k];btn.title=avail[k]?'':'当前实验不包含该项诊断';
  }
  const meta=$('diag-report-meta');
  if(meta){const included=Object.keys(avail).filter(k=>avail[k]).map(k=>names[k]).join(' · ');meta.textContent='当前实验可用视图：'+(included||'无');}
  let target=diagnosticsState.tab||'layers';
  if(target!=='episodes'&&!avail[target])target=Object.keys(avail).find(k=>avail[k])||'layers';
  showDiagnosticTab(target);
}
async function loadDiagnostics(){
  const data=await api('diagnostics');
  diagnosticsState.reports=(data.reports||[]).slice().sort((a,b)=>{const ia=REPORT_ORDER.indexOf(a.name),ib=REPORT_ORDER.indexOf(b.name);return (ia<0?999:ia)-(ib<0?999:ib);});
  showLeaderboard();
  setDiagnosticOptions('diag-report',diagnosticsState.reports.map(x=>x.path),diagnosticsState.reports.map(reportTitle));
  const preferred=diagnosticsState.reports.find(x=>x.name==='closed_loop_vla_adapter_liberoplus_v1.json')||diagnosticsState.reports[0];
  if(preferred){$('diag-report').value=preferred.path;renderDiagnosticReport(preferred.report);}
  const plugins=await api('plugins'),sources=(diagnosticsState.caps?.baseline_available?['baselines/libero_quant_v1/baseline.json']:[])
    .concat((plugins.plugins||[]).filter(x=>x.path.endsWith('.jsonl')).map(x=>x.path));
  setDiagnosticOptions('diag-baseline',sources);setDiagnosticOptions('diag-variant',sources);
  syncBaselineMethods();
  if(!diagnosticsState.defaultCompared&&diagnosticsState.caps?.baseline_available&&sources.length){
    $('diag-model').value=(diagnosticsState.caps.models||[]).includes('openvla')?'openvla':$('diag-model').value;
    $('diag-method').value=(diagnosticsState.caps.quant_methods||[]).includes('awq')?'awq':$('diag-method').value;
    diagnosticsState.defaultCompared=true;runDiagnosticCompare();
  }
}
function showDiagnosticTab(tab){
  diagnosticsState.tab=tab;
  const episode=tab==='episodes';$('diagnostic-layers').hidden=episode;$('view-episodes').hidden=!episode;
  for(const [name,id] of [['layers','diag-precision-pane'],['factorial','diag-factorial-pane'],['drift','diag-drift-pane']]){const el=$(id);if(el)el.hidden=name!==tab;}
  for(const [name,id] of [['layers','diag-tab-layers'],['factorial','diag-tab-factorial'],['drift','diag-tab-drift'],['episodes','diag-tab-episodes']]){const el=$(id);el.classList.toggle('active',name===tab);el.setAttribute('aria-selected',String(name===tab));}
}
function syncBaselineMethods(){
  const values=$('diag-baseline').value==='baselines/libero_quant_v1/baseline.json'?(diagnosticsState.caps?.baseline_methods||[]).filter(x=>x!=='fp16'):(diagnosticsState.caps?.quant_methods||[]).filter(x=>x!=='fp16');
  setDiagnosticOptions('diag-method',values);
}
function initDiagnostics(caps){
  syncCapabilities(caps);
  $('diag-report').onchange=()=>{const row=diagnosticsState.reports.find(x=>x.path===$('diag-report').value);if(row)renderDiagnosticReport(row.report);};
  $('diag-baseline').onchange=syncBaselineMethods;
  $('diag-compare').onclick=runDiagnosticCompare;
  $('diag-tab-layers').onclick=()=>showDiagnosticTab('layers');
  $('diag-tab-factorial').onclick=()=>showDiagnosticTab('factorial');
  $('diag-tab-drift').onclick=()=>showDiagnosticTab('drift');
  $('diag-tab-episodes').onclick=()=>showDiagnosticTab('episodes');
  $('diag-upload').onchange=()=>{$('diag-upload-button').disabled=!$('diag-upload').files.length;};
  $('diag-upload-button').onclick=async()=>{const file=$('diag-upload').files[0];if(!file)return;$('diag-upload-button').disabled=true;$('diag-upload-status').textContent='正在上传…';
    try{const content=await file.text(),data=await api('plugins',{name:file.name,content});$('diag-upload-status').textContent='已保存 '+data.path;syncCapabilities(await api('capabilities'));await loadDiagnostics();}
    catch(e){$('diag-upload-status').textContent='';notice(e.message);}finally{$('diag-upload-button').disabled=false;}};
  showDiagnosticTab(location.hash==='#episodes'?'episodes':'layers');
  loadDiagnostics().catch(e=>notice(e.message));
}

// Each Plus task ID identifies one rollout in these two panels.
const lbMethods = {
  smoothquant_guarded_512:['SmoothQuant','SmoothQuant Guarded'],
  rtn_fine_5pct:['RTN + Fine','RTN + Fine+Interaction','blue'],
  fp8:['FP8','FP8 E4M3FN','amber'],
  rtn_uniform:['RTN','Uniform RTN W4'],
  rtn_isolated_5pct:['Isolated','RTN + Isolated'],
  gptq:['GPTQ-64','GPTQ-64','orange'],
  gptq_512:['GPTQ-512','GPTQ-512','violet'],
  awq_512:['AWQ','AWQ W4']
};
const lbPct = x => fmtPct(x,2);
const lbPP = x => (x > 0 ? '+' : '') + (x*100).toFixed(2);
const lbShift = r => r.cleanRank===r.rank ? '持平' : (r.cleanRank>r.rank?'↑':'↓') + Math.abs(r.cleanRank-r.rank);

// One-sided 95% Clopper–Pearson upper limit: P(X <= k | p = upper) = 0.05.
function lbUpper(k,n){
  if(k===n)return 1;
  if(!k)return 1-Math.pow(.05,1/n);
  // Sum down from k so that the first term does not underflow near p = 1.
  let logChoose=0,lo=k/n,hi=1;
  for(let j=1;j<=k;j++)logChoose+=Math.log((n-j+1)/j);
  for(let step=0;step<44;step++){
    const p=(lo+hi)/2;
    let term=Math.exp(logChoose+k*Math.log(p)+(n-k)*Math.log1p(-p)),cdf=term;
    for(let j=k;j>0;j--){
      term*=j*(1-p)/((n-j+1)*p);
      cdf+=term;
    }
    if(cdf>.05)lo=p;else hi=p;
  }
  return hi;
}
function lbGate(lost,n,valid=true){
  if(!valid||!n)return ['无效','配对不一致或缺少基线成功样本'];
  const upper=lbUpper(lost,n),keptUpper=lbUpper(n-lost,n);
  return [upper<=.05?'通过':keptUpper<.95?'超限':'证据不足',
    `丢失 ${lost}/${n} · 单侧 95% 下界 ${lbPct(1-keptUpper)} · 上界 ${lbPct(upper)}`];
}

function lbCohort(long,plus,n){
  const ids=n===36?Object.keys(lbMethods):['rtn_fine_5pct','rtn_isolated_5pct','rtn_uniform'];
  const pairs=plus.paired_comparisons;
  const keyed=id=>new Map(pairs[id].by_task.map(t=>[t.suite+'/'+t.task_id,t]));
  // Use a fixed panel, never choose a different intersection per method.
  const keys=[...keyed(n===36?'gptq':'rtn_uniform').keys()], baseline=keyed('rtn_uniform');
  const fp=keys.map(k=>{const t=baseline.get(k);return t.n11+t.n10;});
  const successes=fp.reduce((a,b)=>a+b,0);
  const ref={id:'fp16',name:'FP16 基线',clean:long.fp16.sr,sr:successes/n,p50:long.fp16.query_p50_ms};
  const rows=ids.map(id=>{
    const [short,name,color='slate']=lbMethods[id],data=keyed(id);
    const trials=keys.map(k=>data.get(k));
    const valid=keys.length===n&&trials.every((t,i)=>t?.n===1&&t.n11+t.n10===fp[i]);
    const count=field=>valid?trials.reduce((sum,t)=>sum+t[field],0):NaN;
    const n11=count('n11'),n10=count('n10'),n01=count('n01');
    const clean=long[id].sr,sr=(n11+n01)/n;
    return {id,short,name,color,n11,n10,n01,clean,sr,crr:n10/successes,
      erl:(ref.sr-sr)-(ref.clean-clean),p50:long[id].query_p50_ms,gate:lbGate(n10,successes,valid)};
  });
  const rank=(row,key)=>1+rows.filter(other=>other[key]>row[key]).length;
  rows.forEach(row=>{row.cleanRank=rank(row,'clean');row.rank=rank(row,'sr');});
  return {n,successes,ref,rows:rows.sort((a,b)=>a.rank-b.rank)};
}

function lbSummary(rows,kernels){
  const pairs=rows.flatMap((a,i)=>rows.slice(i+1).map(b=>[a,b]));
  const strict=pairs.filter(([a,b])=>a.clean!==b.clean&&a.sr!==b.sr);
  const flips=strict.filter(([a,b])=>(a.clean-b.clean)*(a.sr-b.sr)<0).length;
  const regret=Math.max(...pairs.filter(([a,b])=>a.clean===b.clean).map(([a,b])=>Math.abs(a.sr-b.sr)));
  const {rtn_uniform:rtn,rtn_isolated_5pct:iso,gptq,gptq_512:g512}=Object.fromEntries(rows.map(r=>[r.id,r]));
  $('lb-reversal').textContent=lbPct(flips/strict.length);
  $('lb-pairs').textContent=`${flips}/${strict.length} 严格可比对 · 排除 ${pairs.length-strict.length} 对并列`;
  $('lb-regret').textContent=(100*regret).toFixed(2)+' pp';
  $('lb-risk-ratio').textContent=(iso.crr/rtn.crr).toFixed(2)+'×';
  $('lb-risk-note').textContent=`同为 ${lbPct(rtn.sr)} · Isolated ${lbPct(iso.crr)} vs RTN ${lbPct(rtn.crr)}`;
  $('lb-faster').textContent=`${kernels.filter(k=>k.p50_ms<kernels[0].p50_ms).length} / ${kernels.length-1}`;
  $('lb-speed-note').textContent=`A800 · batch=1 · P50 基线 ${kernels[0].p50_ms.toFixed(2)} ms`;
  $('lb-swing').textContent=`领先 ${((gptq.clean-g512.clean)*100).toFixed(2)} pp → 落后 ${((g512.sr-gptq.sr)*100).toFixed(2)} pp`;
}

function lbSlope(chart,rows,c){
  // Ranks stay tied. Distinct label lanes keep all eight methods readable.
  const clean=[...rows].sort((a,b)=>b.clean-a.clean);
  const tips=r=>`<b>${r.name}</b><br>干净 SR　${lbPct(r.clean)}　#${r.cleanRank}<br>扰动 SR　${lbPct(r.sr)}　#${r.rank}<br>ERL　${lbPP(r.erl)} pp　·　${lbShift(r)}`;
  function layout(compact){
    const gutter=compact?101:168;
    return {grid:{left:gutter,right:gutter,top:15,bottom:15},series:rows.map((r,i)=>{
      const left=clean.indexOf(r),highlight=r.color!=='slate',color=c[r.color];
      function end(x,y,rank,sr){
        const name=`{name|${r.short}}`,place=`{rank|#${rank}}`,score=`{score|${lbPct(sr)}}`;
        return {value:[x,y],symbolSize:highlight?9:7,label:{show:true,position:x?'right':'left',distance:7,
          formatter:compact?(x?place+name:name+place)+'\n'+score:(x?place+name+score:score+name+place),
          rich:{
            name:{color:highlight?color:c.text,width:compact?69:82,fontWeight:highlight?650:500,fontSize:compact?10:12,align:x?'left':'right'},
            rank:{color:highlight?color:c.text,width:compact?18:23,fontSize:compact?10:12,fontWeight:700,align:x?'left':'right'},
            score:{color:c.muted,width:compact?87:48,fontSize:compact?10:11,lineHeight:12,align:x?'right':'left'}
          }}};
      }
      return {name:r.name,type:'line',smooth:.36,smoothMonotone:'x',triggerLineEvent:true,
        symbol:'circle',symbolSize:0,z:highlight?4:2,lineStyle:{color,width:highlight?3:1.7,opacity:highlight?1:.72},
        itemStyle:{color,borderColor:c.paper,borderWidth:1},emphasis:{focus:'series',lineStyle:{width:4}},
        data:[end(0,left,r.cleanRank,r.clean),[.13,left],[.87,i],end(1,i,r.rank,r.sr)]};
    })};
  }
  chart.setOption({baseOption:{animation:false,xAxis:{type:'value',show:false,min:0,max:1},
    yAxis:{type:'value',show:false,min:0,max:rows.length-1,inverse:true},
    tooltip:{confine:true,formatter:p=>tips(rows[p.seriesIndex])},...layout(false)},
    media:[{query:{maxWidth:475},option:layout(true)},{option:layout(false)}]});
}

function lbScatter(chart,kernels,c){
  const memory=$('lb-memory'),latency=$('lb-latency');
  const axis={type:'value',axisLine:{show:false},axisTick:{show:false},axisLabel:{color:c.muted,fontSize:11},
    splitLine:{lineStyle:{color:c.grid,type:'dashed'}}};
  chart.setOption({animation:false,grid:{top:12,left:48,right:20,bottom:48},
    xAxis:{...axis,min:50,max:250,interval:50,name:'P95 延迟 (ms)',nameLocation:'middle',nameGap:29,nameTextStyle:{color:c.text}},
    yAxis:{...axis,min:2000,max:4000,interval:500},
    tooltip:{confine:true,formatter:({data:k})=>`<b>${k.name}</b> · ${k.fit?'预算内':'超出预算'}<br>P95　${k.value[0].toFixed(2)} ms<br>峰值分配　${k.value[1].toFixed(2)} MiB`},
    series:[{type:'scatter',z:3,symbol:'circle',label:{show:true,formatter:'{b}',fontSize:11,fontWeight:600,textBorderColor:c.paper,textBorderWidth:2},
      markArea:{silent:true,itemStyle:{color:'rgba(16,180,129,.13)'},data:[]},
      markLine:{z:1,silent:true,symbol:'none',label:{show:false},lineStyle:{type:'dashed',color:c.teal,width:1.2},data:[]}}]});
  function update(){
    const m=memory.valueAsNumber,t=latency.valueAsNumber;
    for(const input of [memory,latency])input.style.setProperty('--fill',100*(input.value-input.min)/(input.max-input.min)+'%');
    $('lb-memory-value').textContent=m.toLocaleString('en-US');
    $('lb-latency-value').textContent=t;
    const data=kernels.map(({name,position,p95_ms:x,peak_alloc_mib:y})=>{
      const fit=x<=t&&y<=m;
      return {name,value:[x,y],fit,symbolSize:fit?15:11,
        itemStyle:{color:fit?c.teal:c.slate,borderColor:c.paper,borderWidth:2,opacity:1},
        label:{position,color:fit?c.teal:c.muted}};
    });
    chart.setOption({series:[{data,markArea:{data:[[{coord:[50,2000]},{coord:[t,m]}]]},
      markLine:{data:[{xAxis:t},{yAxis:m}]}}]});
    const ok=data.filter(k=>k.fit).sort((a,b)=>a.value[0]-b.value[0]);
    const result=$('lb-recommendation');
    result.classList.toggle('lb-empty',!ok.length);
    result.replaceChildren(node('b',`${ok.length} / ${data.length} 可行`),node('span',
      ok.length?`推荐 ${ok[0].name} · ${ok[0].value[0].toFixed(2)} ms`:'无可行配置，请放宽预算'));
    result.title=ok.map(v=>v.name).join('、');
  }
  memory.oninput=latency.oninput=update;
  $('lb-reset').onclick=()=>{memory.value=memory.defaultValue;latency.value=latency.defaultValue;update();};
  update();
}

function lbRetention(chart,{n,rows,successes},c){
  $('lb-retain-note').textContent=`Plus-${n} · FP16 成功 ${successes} 局。${n===36?'RTN 和 Isolated 均为 61.11%，分别丢失 1 局和 3 局。':'Fine 比 FP16 多成功 1 局，丢失 4 局，新增 5 局。'}`;
  const data=[...rows].sort((a,b)=>a.crr-b.crr);
  const segments=[['n11','保留',c.blue],['n10','丢失',c.orange],['n01','新增',c.teal]];
  chart.getDom().style.height=(rows.length*33+12)+'px';
  chart.resize();
  chart.setOption({animation:false,grid:{left:91,right:62,top:4,bottom:4},
    tooltip:{trigger:'axis',confine:true,axisPointer:{type:'shadow'},formatter:params=>{
      const r=data[params[0].dataIndex];
      return `<b>${r.name}</b> · CRR ${lbPct(r.crr)}<br>保留 ${r.n11}　丢失 ${r.n10}　新增 ${r.n01}`;
    }},
    xAxis:{type:'value',show:false,max:successes+Math.max(...data.map(r=>r.n01))},
    yAxis:[data.map(r=>r.short),data.map(r=>lbPct(r.crr))].map((labels,i)=>({
      type:'category',inverse:true,data:labels,position:i?'right':'left',axisTick:{show:false},axisLine:{show:false},
      axisLabel:{color:c.text,fontSize:11,fontWeight:i?650:500,margin:10,lineHeight:13,
        formatter:(name,j)=>i||chart.getWidth()>=500?name:name+'\n'+[data[j].n11,data[j].n10,data[j].n01].join(' / ')}
    })),
    series:segments.map(([field,name,color])=>({type:'bar',name,stack:'changes',barWidth:18,
      itemStyle:{color},data:data.map(r=>r[field]),label:{show:true,position:'inside',fontSize:11,
        color:c.paper,fontWeight:600,formatter:p=>p.value&&(field==='n11'||chart.getWidth()>=500)?p.value:''}}))
  },true);
}

function lbTable({n,rows,ref,successes}){
  $('lb-cohort').textContent=`VLA-Adapter · Long-40 → Plus-${n} · FP16 成功 ${successes}/${n} · ${rows.length} 个量化配置，按扰动 SR 排序`;
  const headings=[...$('lb-table').tHead.rows[0].cells].map(th=>th.dataset.short||th.firstChild.textContent);
  $('lb-rows').replaceChildren(...[ref,...rows].map(r=>{
    const base=r===ref,tr=node('tr',undefined,base?'lb-reference':'');
    const cell=(value,cls)=>{const td=node('td',value,cls);td.dataset.label=headings[tr.cells.length];tr.append(td);return td;};
    cell(base?'—':'#'+r.rank);
    cell(r.name,'lb-name lb-'+(r.color||'slate'));
    cell(lbPct(r.clean)).title=Math.round(r.clean*40)+'/40';
    cell(lbPct(r.sr),'lb-sr').title=Math.round(r.sr*n)+'/'+n;
    cell(base?'—':lbShift(r),r.cleanRank>r.rank?'lb-better':r.cleanRank<r.rank?'lb-worse':'');
    cell(base?'—':`${r.n10} / ${r.n01}`);
    cell(base?'—':lbPct(r.crr));
    cell(base?'—':lbPP(r.erl));
    cell(r.p50.toFixed(2));
    if(base)cell('—');
    else{
      const badge=node('span',r.gate[0],'lb-gate');
      badge.dataset.gate=r.gate[0];badge.title=r.gate[1];cell().append(badge);
    }
    return tr;
  }));
}

function showLeaderboard(){
  if($('view-leaderboard').hidden||$('lb-slope').childElementCount||!diagnosticsState.reports.length)return;
  const report=file=>diagnosticsState.reports.find(r=>r.name===file+'.json').report;
  const long=report('closed_loop_vla_adapter_long_v1').groups,plus=report('closed_loop_vla_adapter_liberoplus_v1');
  const results=report('kernel_bench_vla_adapter_v1').results;
  const kernels=[['fp16','16-bit 基线','top'],['rtn_tinygemm','tinygemm W4','bottom'],
    ['rtn_triton','Triton W4','right'],['fp8_e4m3fn','FP8','left'],['smoothquant_int8','SmoothQuant INT8','left']]
    .map(([id,name,position])=>({name,position,...results[id]}));
  const css=getComputedStyle($('view-leaderboard'));
  const c=Object.fromEntries(['blue','amber','orange','violet','teal','slate','paper','text','muted','grid']
    .map(k=>[k,css.getPropertyValue('--lb-'+k).trim()]));
  const panels={36:lbCohort(long,plus,36),72:lbCohort(long,plus,72)};
  lbSummary(panels[36].rows,kernels);
  lbSlope(chartPanel('',262,'lb-slope')[1],panels[36].rows,c);
  lbScatter(chartPanel('',210,'lb-scatter')[1],kernels,c);
  const retention=chartPanel('',276,'lb-retention')[1];
  const switches=document.querySelectorAll('[data-lb-n]');
  function select(n){
    switches.forEach(btn=>btn.setAttribute('aria-pressed',String(+btn.dataset.lbN===n)));
    lbTable(panels[n]);lbRetention(retention,panels[n],c);
  }
  switches.forEach(btn=>btn.onclick=()=>select(+btn.dataset.lbN));
  select(36);
}

function showView(){
  const requested=location.hash.slice(1),view=routeAliases[requested]|| (pageInfo[requested]?requested:'leaderboard');
  if(view!=='run'&&$('notice').classList.contains('info'))notice();
  for(const name of Object.keys(pageInfo))$('view-'+name).hidden=name!==view;
  for(const link of document.querySelectorAll('nav a')){if(link.hash==='#'+view)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');}
  $('page-name').textContent=pageInfo[view][0];$('page-title').textContent=pageInfo[view][0];$('page-description').textContent=pageInfo[view][1];$('new-link').hidden=view==='run';
  document.title=pageInfo[view][0]+' · EmbodiQ';
  if(view==='leaderboard')showLeaderboard();
  if(view==='run')refreshGpuMemory();
  if(view==='assets'&&uploadCaps)refreshAssets();
  if(view==='results'&&diagnosticsState.caps)loadDiagnostics();
  if(view==='diagnostics'&&diagnosticsState.caps){loadDiagnostics();showDiagnosticTab(requested==='episodes'?'episodes':'layers');}
}

if(!location.hash)history.replaceState(null,'','#leaderboard');
window.addEventListener('hashchange',showView);showView();
$('create-form').addEventListener('input',event=>{if(event.target.name==='models'||event.target.name==='suites')renderWeightSources();preview();});
$('asset-kind').onchange=assetGuidance;$('asset-family').onchange=assetGuidance;
$('asset-folder').onchange=()=>chooseAssetFiles($('asset-folder'));
$('asset-files').onchange=()=>chooseAssetFiles($('asset-files'));
$('asset-form').addEventListener('submit',uploadAsset);
$('asset-stop').onclick=()=>{assetPaused=true;assetRequest?.abort();};
$('asset-refresh').onclick=refreshAssets;
$('asset-search').oninput=renderAssetLibrary;$('asset-filter').onchange=renderAssetLibrary;
$('gpu').addEventListener('change',()=>{gpuListSelection=$('gpu').value||gpuListSelection;if(selectedGpu()!==null)describeGpuList();renderExtraGpus();refreshGpuMemory();});
$('refresh-gpus').onclick=refreshGpuList;
$('refresh-gpu-memory').onclick=()=>refreshGpuMemory(true);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refreshGpuMemory();});
$('create-form').addEventListener('submit',async event=>{
  event.preventDefault();if(submitting)return;
  if(selectedGpu()===null||!$('create-form').reportValidity()){await preview();return;}
  if(lastPreview?.large&&!(await confirmLargeRun(lastPreview)))return;
  submitting=true;$('submit').disabled=true;notice();
  try{const data=await api('runs',selection());current=data.run_id;clearReport();location.hash='run';await refresh();}
  catch(e){notice(e.message);}finally{submitting=false;await preview();}
});
function confirmLargeRun(data){
  const dialog=$('confirm-run'),body=$('confirm-run-body'),sel=selection();
  body.replaceChildren(node('p',`将运行 ${data.episodes.toLocaleString('en-US')} 回合、${data.total_stages} 个执行阶段，粗略预计 ${duration(data.estimated_seconds)}，期间独占显卡 ${data.gpu}。`),
    node('p',`模型：${sel.models.map(x=>modelNames[x]||x).join('、')}；方法：${sel.methods.map(x=>methodNames[x]||x).join('、')}；任务集合：${sel.suites.map(x=>suiteNames[x]||x).join('、')}。`));
  return new Promise(resolve=>{
    const done=ok=>{dialog.close();resolve(ok);};
    $('confirm-run-ok').onclick=()=>done(true);$('confirm-run-cancel').onclick=()=>done(false);
    dialog.oncancel=e=>{e.preventDefault();done(false);};
    dialog.showModal();$('confirm-run-cancel').focus();
  });
}
function runDialog({title,text,label,value='',ok,check,danger=false}){
  const dialog=$('run-dialog'),input=$('run-dialog-input');
  $('run-dialog-title').textContent=title;$('run-dialog-text').textContent=text;$('run-dialog-label').textContent=label;
  $('run-dialog-ok').textContent=ok;$('run-dialog-ok').className=danger?'danger-solid':'primary';$('run-dialog-error').textContent='';input.value=value;
  return new Promise(resolve=>{
    const done=v=>{dialog.close();resolve(v);};
    $('run-dialog-ok').onclick=()=>{const error=check?check(input.value):'';if(error){$('run-dialog-error').textContent=error;return;}done(input.value);};
    $('run-dialog-cancel').onclick=()=>done(null);dialog.oncancel=e=>{e.preventDefault();done(null);};
    input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();$('run-dialog-ok').click();}};
    dialog.showModal();input.focus();input.select();
  });
}
$('rename-run').onclick=async()=>{
  const run=allRuns.find(r=>r.run_id===current);if(!run)return;
  const name=await runDialog({title:'重命名评测',text:`评测编号 ${run.run_id}`,label:'新名称（最多 60 字，留空则恢复自动命名）',value:run.name||'',ok:'保存',
    check:v=>v.trim().length>60?'名称最多 60 个字':''});
  if(name===null)return;
  try{await api(`runs/${run.run_id}/rename`,{name:name.trim()});await refresh();}catch(e){notice(e.message);}
};
// Recordings are diagnostic: results and attributions stay when they are cleaned up.
const pruneScopes=[['success','清理成功回合的录制','成功回合的视频与轨迹'],['keep_attributed','只保留已归因失败回合','除已做失败归因的失败回合（及其接管、参照录制）外的全部录制'],['all','清理全部录制','该评测的全部视频与轨迹，含失败归因的接管与参照录制']];
async function recordingUsage(){
  const wrap=$('recording-usage'),run=allRuns.find(r=>r.run_id===current);if(!run)return;
  wrap.replaceChildren(node('p','正在读取…','hint'));
  try{const data=await api(`runs/${run.run_id}/recordings`),u=data.usage;
    if(run.record==='off'&&!data.total_bytes){wrap.replaceChildren(node('p','该评测未开启诊断录制。','hint'));return;}
    wrap.replaceChildren(table(['回合','有录制的回合','占用'],[['成功回合',u.success],['已做失败归因的失败回合',u.failed_attributed],['其他失败回合',u.failed_other]].map(([l,x])=>[l,x.episodes.toLocaleString('en-US'),fileSize(x.bytes)]),1),
      node('p',`共 ${fileSize(data.total_bytes)}。清理只删除视频与轨迹文件；成功率、指标与失败归因结论不受影响，清理后的回合不能再回看或做失败归因。`,'hint'));
    for(const c of data.cleanups)wrap.append(node('p',`${c.at.slice(0,16).replace('T',' ')} 已清理 ${c.episodes} 个回合的录制（${pruneScopes.find(s=>s[0]===c.scope)?.[1]||c.scope}），释放 ${fileSize(c.bytes)}。`,'hint'));
    const actions=node('div',undefined,'actions');
    for(const [scope,label,what] of pruneScopes){const b=node('button',label);b.type='button';b.disabled=run.active||!data.total_bytes;if(scope==='all')b.className='danger';
      b.onclick=async()=>{const tail=run.run_id.slice(-4);
        const answer=await runDialog({title:label,text:`将删除“${runLabel(run)}”中${what}。不可恢复；结果与失败归因结论保留。`,label:`请输入评测编号末 4 位“${tail}”以确认`,ok:'清理',danger:true,check:v=>v.trim()===tail?'':'输入不一致'});
        if(answer===null)return;
        try{const r=await api(`runs/${run.run_id}/prune-recordings`,{scope,confirm:run.run_id});notice(r.removed_episodes?`已清理 ${r.removed_episodes} 个回合的录制，释放 ${fileSize(r.freed_bytes)}。`:'所选范围内没有可清理的录制。','info');}
        catch(e){notice(e.message);}
        await recordingUsage();};actions.append(b);}
    wrap.append(actions);
  }catch(e){wrap.replaceChildren(node('p',e.message,'hint'));}
}
$('recording-details').ontoggle=()=>{if($('recording-details').open)recordingUsage();};
$('delete-run').onclick=async()=>{
  const run=allRuns.find(r=>r.run_id===current);if(!run)return;
  const tail=run.run_id.slice(-4);
  const answer=await runDialog({title:'删除评测',text:`将删除“${runLabel(run)}”的全部结果、日志与录制。删除后不再显示；文件会移到服务器上评测目录下的 .trash 文件夹，可由管理员恢复或清理。`,
    label:`请输入评测编号末 4 位“${tail}”以确认`,ok:'删除',danger:true,check:v=>v.trim()===tail?'':'输入不一致'});
  if(answer===null)return;
  try{await api(`runs/${run.run_id}/delete`,{confirm:run.run_id});current='';clearReport();notice('评测已删除（已移到 .trash）。','info');await refresh();}
  catch(e){notice(e.message);}
};
$('refresh').onclick=refresh;
$('runs').onchange=()=>selectRun($('runs').value);$('report-run').onchange=()=>selectRun($('report-run').value);
$('run-search').oninput=renderRunList;$('run-filter').onchange=renderRunList;
$('log-stage').onchange=()=>logs().catch(e=>notice(e.message));$('log-details').ontoggle=()=>logs().catch(e=>notice(e.message));
for(const [id,action,extra] of [['cancel','cancel'],['resume','resume',{}],['resume-new-code','resume',{accept_code_change:true}]])$(id).onclick=async()=>{
  if(action==='resume'&&(selectedGpu()===null||!$('wait').checkValidity())){notice('请在“新建评测”中选择显卡并填写有效的等待秒数，再继续评测。');return;}
  if(extra?.accept_code_change&&!confirm('使用新代码继续：已完成的阶段保留旧代码的结果，未完成的阶段移到 superseded/ 后用新代码从头重跑。报告会注明代码在评测中更新过。继续吗？'))return;
  if(!current)return;$(id).disabled=true;notice();
  try{await api(`runs/${current}/${action}`,action==='resume'?{gpu:selectedGpu(),...((selectedGpus()||[]).length>1?{gpus:selectedGpus()}:{}),wait_seconds:Number($('wait').value),...extra}:{});clearReport();await refresh();}
  catch(e){notice(e.message);await refresh();}
};
const finite=value=>typeof value==='number'&&Number.isFinite(value);
function metric(value,digits=2){return finite(value)?value.toFixed(digits):'—';}
function percent(value,digits=2){return finite(value)?metric(value*100,digits)+'%':'—';}
const methodShort={fp16:'原始精度',rtn:'RTN',rtn_mixed:'RTN+敏感层',awq:'AWQ',hsa:'HSA'};
// The quantized method the charts compare with original precision (switch on the results page).
const QUANT_ORDER=['rtn','rtn_mixed','awq','hsa'];
const qShort=()=>methodShort[reportMethod]||reportMethod;
// Signed change with an arrow; colour follows whether the direction is an improvement.
function deltaNode(value,unit,higherIsBetter,digits=1){
  if(!finite(value))return node('span','—','delta flat');
  const flat=Math.abs(value)<0.5*10**-digits,good=flat?null:(value>0)===higherIsBetter;
  const text=flat?`±0${unit}`:`${value>0?'▲ +':'▼ −'}${Math.abs(value).toFixed(digits)}${unit}`;
  const el=node('span',text,`delta ${flat?'flat':good?'good':'bad'}`);
  el.title=flat?'与原始精度持平':good?'优于原始精度':'劣于原始精度';return el;
}
function relative(quant,base){return finite(quant)&&finite(base)&&base!==0?100*(quant-base)/base:null;}
const metricHelp={'单次推理耗时':'模型从收到一帧观测（图像、指令、机械臂状态）到输出一组动作所用的时间，不含仿真环境的时间。不同模型一次输出的动作数不同（OpenVLA 1 步、VLA-Adapter 8 步、FastWAM 10 步），跨模型比较请看“每动作推理耗时”。','每动作推理耗时':'单次推理耗时除以这次推理实际执行的动作数，可跨模型比较；它不是机器人完成整个任务的时间。','P95 单次推理耗时':'95% 的推理不超过这个时间，反映偶发的慢推理（控制卡顿）。','每动作能耗':'固定输入测试中整张显卡的耗电量除以输出的动作数，同时受功率和速度影响；量化后更快不一定更省电。只在独占显卡时有效。','平均功耗':'固定输入测试期间整张显卡的平均功率（瓦）。','量化范围比特/参数':'被量化的那部分权重平均每个参数占多少比特，含缩放系数等额外开销；原始 BF16 为 16。','量化范围压缩倍数':'被量化的那部分权重的存储比原来缩小了多少倍。','动作平均绝对误差':'在同一组固定输入上，量化模型输出的动作与原始精度相差多少（7 个动作维度的平均）。越小越接近原始模型。','夹爪一致率':'量化模型与原始精度给出相同夹爪开合指令的比例。夹爪开合是离散动作，一次翻转就可能导致抓取失败。','保真度结论':'按动作误差、夹爪一致率等判断量化是否明显改变了动作：近似无损 / 有损 / 不足以判断。“有损”只说明动作有差别，是否影响任务还要看成功率。','运行峰值显存':'推理期间进程占用的显存峰值，由显卡监测读取。','加载峰值显存':'模型加载期间推理框架分配显存的峰值，与运行峰值统计口径不同，不能相加。','成功率差值':'量化方法成功率减去原始精度成功率；负数表示量化后成功率下降。'};
// A header whose name (without its unit) has an explanation gets an ⓘ with the text on hover and focus.
function helpIcon(text){const key=text.replace(/（[^）]*）$/,'').replace(/^(平均|所选集合平均)/,''),help=metricHelp[text.replace(/（[^）]*）$/,'')]||metricHelp[key];
  if(!help)return null;const i=node('span','ⓘ','help-icon');i.tabIndex=0;i.setAttribute('role','img');i.setAttribute('aria-label',help);i.dataset.tip=help;return i;}
// Several completed runs side by side (server: Workbench.summary).
let summaryData=null;
function renderSummaryRuns(){
  const wrap=$('summary-runs'),kept=new Set([...wrap.querySelectorAll('input:checked')].map(x=>x.value)),first=!wrap.dataset.ready;
  const done=allRuns.filter(r=>r.phase==='complete'&&r.source!=='archive');
  wrap.replaceChildren(...done.map(r=>{const label=node('label',undefined,'choice'),box=node('input');box.type='checkbox';box.value=r.run_id;
    box.checked=first||kept.has(r.run_id);box.onchange=()=>{$('load-summary').disabled=!wrap.querySelector('input:checked');};
    const text=node('span',runLabel(r));text.append(node('small',`${r.methods.map(m=>methodNames[m]||m).join('、')} · ${r.suites.map(s=>suiteNames[s]||s).join('、')}`));
    label.append(box,text);return label;}));
  if(!done.length)wrap.append(node('p','还没有已完成的评测。','hint'));
  wrap.dataset.ready='1';$('load-summary').disabled=!wrap.querySelector('input:checked');
}
function summaryLabel(r){
  const parts=(r.variant||'').split('/').filter(Boolean).map(v=>v==='triton'?'Triton 内核':Number.isFinite(+v)?`保留 ${(+v*100).toFixed(0)}%`:v);
  return `${modelNames[r.model]||r.model} · ${methodNames[r.method]||r.method}${parts.length?`（${parts.join('，')}）`:''}`;}
function pText(p){return !finite(p)?'':p<0.001?'p<0.001':`p=${p<0.01?p.toFixed(3):p.toFixed(2)}`;}
function renderSummary(data){
  summaryData=data;const out=$('summary');out.replaceChildren();
  const suites=suiteOrder.filter(s=>data.rows.some(r=>r.suites[s]));
  if(!data.rows.length){out.append(node('p','所选实验没有可用的结果。','empty'));}
  else{
    const rows=data.rows.map(r=>{
      const cells=suites.map(s=>{const c=r.suites[s];if(!c)return '—';const box=node('span',undefined,'summary-cell');
        box.append(node('b',percent(c.success_rate,1)));
        if(finite(c.delta_pts)){const sig=finite(c.p_value)&&c.p_value<0.05,flat=Math.abs(c.delta_pts)<.05;
          box.append(node('small',`${flat?'±0.0':c.delta_pts>0?'+'+c.delta_pts.toFixed(1):'−'+Math.abs(c.delta_pts).toFixed(1)} · ${pText(c.p_value)}`,flat||!sig?'muted':c.delta_pts>0?'good':'bad'));}
        box.title=`${c.n_success}/${c.n_episodes} 回合 · 来自实验 ${c.run_id}${finite(c.paired_n)?` · 与原始精度配对 ${c.paired_n} 回合`:''}`;return box;});
      const mean=finite(r.four_suite_mean)?node('span',undefined,'summary-cell'):'—';
      if(finite(r.four_suite_mean)){mean.append(node('b',percent(r.four_suite_mean,1)));if(finite(r.four_suite_delta_pts))mean.append(node('small',`${r.four_suite_delta_pts>=0?'+':'−'}${Math.abs(r.four_suite_delta_pts).toFixed(1)}`,'muted'));}
      return [summaryLabel(r),...cells,mean];});
    out.append(table(['模型 · 方法',...suites.map(s=>suiteNames[s]||s),'四集合平均'],rows,1));
    out.append(node('p','每格上行为成功率；下行为相对同一模型原始精度的差值（百分点）与 McNemar 检验的 p 值，绿色/红色表示 p<0.05 的提升/下降。“四集合平均”只在四个集合都有结果时给出。将鼠标移到格子上可看到回合数与来源实验。','hint'));
    const csv=node('button','导出 CSV');csv.type='button';csv.onclick=()=>exportSummary(suites);out.append(csv);
  }
  if(data.conflicts.length)out.append(node('p',`有 ${data.conflicts.length} 个格子在多个所选实验中重复，已采用列表中靠前的实验：${data.conflicts.slice(0,3).map(c=>`${summaryLabel(c)} · ${suiteNames[c.suite]||c.suite}`).join('；')}${data.conflicts.length>3?' 等':''}。`,'hint warn-text'));
  for(const s of data.skipped)out.append(node('p',`未纳入 ${s.run_id}：${s.reason}`,'hint warn-text'));
}
function exportSummary(suites){
  const head=['model','method','variant',...suites.flatMap(s=>[`${s}_success_rate`,`${s}_n`,`${s}_delta_pts_vs_fp16`,`${s}_p_value`,`${s}_run_id`]),'four_suite_mean'];
  const lines=[head.join(',')];
  for(const r of summaryData.rows)lines.push([r.model,r.method,r.variant,...suites.flatMap(s=>{const c=r.suites[s]||{};return [c.success_rate??'',c.n_episodes??'',c.delta_pts??'',c.p_value??'',c.run_id??''];}),r.four_suite_mean??''].join(','));
  const url=URL.createObjectURL(new Blob(['﻿'+lines.join('\n')],{type:'text/csv'}));const a=node('a');a.href=url;a.download='embodiq_summary.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('load-summary').onclick=async()=>{
  const ids=[...$('summary-runs').querySelectorAll('input:checked')].map(x=>x.value);if(!ids.length)return;
  $('load-summary').disabled=true;$('summary').replaceChildren(node('p','正在汇总…','hint'));
  try{renderSummary(await api(`summary?runs=${ids.join(',')}`));}catch(e){$('summary').replaceChildren(node('p',readableError(e.message),'hint warn-text'));}
  finally{$('load-summary').disabled=false;}
};
function table(headers,rows,numericFrom=headers.length){
  const wrap=node('div',undefined,'table-wrap'),el=node('table'),head=node('thead'),heading=node('tr'),body=node('tbody');
  headers.forEach((text,i)=>{const th=node('th',text,i>=numericFrom?'num':undefined),h=helpIcon(text);if(h)th.append(h);heading.append(th);});head.append(heading);
  for(const cells of rows){const tr=node('tr');cells.forEach((value,i)=>{const td=node('td',undefined,i>=numericFrom?'num':undefined);td.append(value instanceof Node?value:String(value));tr.append(td);});body.append(tr);}
  el.append(head,body);wrap.append(el);return wrap;
}
const suiteOrder=['libero_spatial','libero_object','libero_goal','libero_10'];
function svgNode(tag,attributes={},text){
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [key,value] of Object.entries(attributes))el.setAttribute(key,String(value));
  if(text!==undefined)el.textContent=text;return el;
}
// One floating tooltip for every chart mark carrying data-tip (pointer and keyboard).
const tip=node('div',undefined,'viz-tip');tip.hidden=true;tip.setAttribute('role','tooltip');document.body.append(tip);
function showTip(target,x,y){tip.textContent=target.dataset.tip;tip.hidden=false;const w=tip.offsetWidth,h=tip.offsetHeight;
  tip.style.left=Math.min(innerWidth-w-8,Math.max(8,x+14))+'px';tip.style.top=(y-h-12<8?y+18:y-h-12)+'px';}
document.addEventListener('pointermove',e=>{const t=e.target.closest?.('[data-tip]');if(t)showTip(t,e.clientX,e.clientY);else tip.hidden=true;});
document.addEventListener('focusin',e=>{const t=e.target.closest?.('[data-tip]');if(!t){tip.hidden=true;return;}const r=t.getBoundingClientRect();showTip(t,r.left+r.width/2,r.top);});
document.addEventListener('focusout',()=>{tip.hidden=true;});
function successDomain(cells){
  const values=cells.map(c=>c.success_rate).filter(finite);
  return [Math.max(0,Math.floor((Math.min(...values,1)*100-2)/10)*10),100];
}
// Dumbbell: hollow gray = original precision, filled blue = the compared quantized method; the connector is the change.
function successChart(title,subtitle,rows,domain,width=520){
  const section=node('section',undefined,'trend-card'),heading=node('h3',title);heading.append(node('small',subtitle));section.append(heading);
  const left=86,right=84,top=26,rowH=42,height=top+rows.length*rowH+6,[lo,hi]=domain;
  const x=v=>left+(Math.max(lo,Math.min(hi,v*100))-lo)/(hi-lo)*(width-left-right);
  const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'group','aria-label':`${title} 成功率：原始精度与 ${qShort()} 对比`,class:'trend-svg'});
  const step=[10,20,30,50].find(t=>(width-left-right)*t/(hi-lo)>=44)||50;
  for(let t=lo;t<=hi;t+=step){const px=left+(t-lo)/(hi-lo)*(width-left-right);
    svg.append(svgNode('line',{x1:px,y1:top-6,x2:px,y2:height-4,class:t===lo?'viz-axis':'viz-grid'}),svgNode('text',{x:px,y:12,'text-anchor':'middle',class:'viz-tick'},`${t}%`));}
  rows.forEach((row,i)=>{
    const cy=top+i*rowH+rowH/2,g=svgNode('g',{class:'viz-row'}),base=row.base?.success_rate,quant=row.quant?.success_rate;
    const delta=finite(base)&&finite(quant)?(quant-base)*100:null;
    const lines=[`${title} · ${row.label}`];
    if(row.base)lines.push(`原始精度  ${percent(base,1)}（${row.base.n_success??'?'}/${row.base.n_episodes} 回合）`);
    if(row.quant)lines.push(`${qShort()}  ${percent(quant,1)}（${row.quant.n_success??'?'}/${row.quant.n_episodes} 回合）`);
    if(finite(delta))lines.push(`成功率差值  ${delta>=0?'+':'−'}${Math.abs(delta).toFixed(2)}%（${qShort()} − 原始精度）`);
    const hit=svgNode('rect',{x:0,y:cy-rowH/2+2,width,height:rowH-4,rx:6,class:'viz-hit',tabindex:0,role:'img','aria-label':lines.join('；')});hit.dataset.tip=lines.join('\n');
    g.append(hit,svgNode('text',{x:4,y:cy+4.5,class:'viz-row-label'},row.label));
    if(finite(base)&&finite(quant))g.append(svgNode('line',{x1:x(base),y1:cy,x2:x(quant),y2:cy,class:'viz-link'}));
    if(finite(base))g.append(svgNode('circle',{cx:x(base),cy,r:5,class:'viz-base'}));
    if(finite(quant))g.append(svgNode('circle',{cx:x(quant),cy,r:6,class:'viz-quant'}));
    const shown=finite(quant)?quant:base;
    if(finite(shown))g.append(svgNode('text',{x:width-4,y:finite(delta)?cy-2:cy+4.5,'text-anchor':'end',class:'viz-value'},percent(shown,1)));
    if(finite(delta)){const flat=Math.abs(delta)<.05;
      g.append(svgNode('text',{x:width-4,y:cy+13,'text-anchor':'end',class:flat?'viz-flat':delta>0?'viz-good':'viz-bad'},flat?'±0.0%':`${delta>0?'▲ +':'▼ −'}${Math.abs(delta).toFixed(1)}%`));}
    for(const el of g.querySelectorAll(':not(.viz-hit)'))el.setAttribute('pointer-events','none');
    svg.append(g);
  });
  section.append(svg);return section;
}
// Draw at the card's real pixel width so labels keep their font size at every viewport.
function chartWidth(){return Math.max(300,Math.min(1100,($('report').clientWidth||560)-34));}
function successCharts(cells,suite,width=chartWidth()){
  const wrap=node('div',undefined,'trend-grid'),domain=successDomain(cells);
  const find=(model,method,s)=>cells.find(c=>c.model===model&&c.method===method&&c.suite===s);
  if(suite==='all'){
    for(const model of Object.keys(modelNames)){
      const suites=suiteOrder.filter(s=>cells.some(c=>c.model===model&&c.suite===s));if(!suites.length)continue;
      wrap.append(successChart(modelNames[model],`${suites.length} 个任务集合`,suites.map(s=>({label:suiteNames[s]||s,base:find(model,'fp16',s),quant:find(model,reportMethod,s)})),domain,width));
    }
  }else{
    const models=Object.keys(modelNames).filter(m=>cells.some(c=>c.model===m));
    wrap.append(successChart(suiteNames[suite]||suite,suiteDescriptions[suite]||'',models.map(m=>({label:modelNames[m],base:find(m,'fp16',suite),quant:find(m,reportMethod,suite)})),domain,width));
  }
  return wrap;
}
// Headline tiles: per model, what the compared method costs or saves relative to original precision.
function modelTiles(rows,successKey){
  const wrap=node('div',undefined,'result-overview');
  for(const model of Object.keys(modelNames)){
    const base=rows.find(r=>r.model===model&&r.method==='fp16'),quant=rows.find(r=>r.model===model&&r.method===reportMethod);if(!base&&!quant)continue;
    const main=quant||base,tile=node('section',undefined,'model-tile'),title=node('h3',modelNames[model]||model);
    title.append(node('small',quant&&base?`${qShort()} 相对原始精度`:methodShort[main.method]));tile.append(title);
    const metrics=node('div',undefined,'tile-metrics');
    for(const [label,key,fmt,unit,higher,kind] of [['成功率',successKey,v=>metric(v*100,2),'%',true,'difference'],['峰值显存','steady_nvml_gib',v=>metric(v,1),'GiB',false,'relative'],['单次推理耗时','query_ms',v=>metric(v,0),'ms',false,'relative']]){
      const cell=node('div'),value=node('strong',fmt(main[key]));if(finite(main[key]))value.append(node('small',unit));cell.append(node('span',label),value);
      if(quant&&base){cell.append(kind==='difference'?deltaNode(finite(quant[key])&&finite(base[key])?(quant[key]-base[key])*100:null,'%',true,2):deltaNode(relative(quant[key],base[key]),'%',higher,0));
        cell.append(node('em',`原始 ${fmt(base[key])}${finite(base[key])?' '+unit:''}`));}
      metrics.append(cell);
    }
    tile.append(metrics);wrap.append(tile);
  }
  return wrap;
}
// Paired bars from a zero baseline; one scale per chart so models remain comparable.
function pairedBars(title,description,rows,key,format,unit){
  const section=node('section',undefined,'chart');section.append(node('h3',title),node('p',description,'hint'));
  const max=Math.max(...rows.map(r=>r[key]).filter(finite),1e-9);
  for(const model of Object.keys(modelNames)){
    const pair=['fp16',reportMethod].map(m=>rows.find(r=>r.model===model&&r.method===m));if(!pair.some(Boolean))continue;
    const group=node('div',undefined,'bar-group'),head=node('div',undefined,'bar-group-head');head.append(node('span',modelNames[model]||model));
    if(pair[0]&&pair[1])head.append(deltaNode(relative(pair[1][key],pair[0][key]),'%',false,0));group.append(head);
    pair.forEach((row,i)=>{if(!row)return;const value=row[key],line=node('div',undefined,'bar-line'),track=node('div',undefined,'bar-track'),bar=node('i',undefined,`bar ${i?'quant':'base'}`);
      bar.style.width=finite(value)?`calc(${(value/max*100).toFixed(2)}% - ${(value/max*72).toFixed(1)}px)`:'0';
      track.append(bar,node('b',finite(value)?`${format(value)} ${unit}`:'—'));line.append(node('span',methodShort[row.method]||row.method),track);
      line.tabIndex=0;line.dataset.tip=`${modelNames[model]} · ${methodShort[row.method]}\n${title}  ${finite(value)?format(value)+' '+unit:'无数据'}`;group.append(line);});
    section.append(group);
  }
  return section;
}
const tradeoffMetrics={steady_nvml_gib:{label:'峰值显存',axis:'运行峰值显存（GiB）',unit:'GiB',digits:2,file:'memory'},query_ms:{label:'单次推理耗时',axis:'平均单次推理耗时（ms）',unit:'ms',digits:1,file:'latency'},energy_per_action_mj:{label:'每动作能耗',axis:'每动作能耗（mJ）',unit:'mJ',digits:0,file:'energy'}};
const tradeoffNotes={query_ms:'单次推理耗时用于同一模型量化前后比较；不同模型一次输出的动作数量不同，不能据此直接判断控制速度。',energy_per_action_mj:'每动作能耗为固定输入资源测试中的整卡功耗积分，仅在独占显卡时有效；它同时反映功耗与耗时，量化后更快不一定更省电。'};
const changeNote='成功率变化为两次成功率的直接差值：如 90% → 87%，显示 −3%；显存与耗时变化为相对原始精度的变化比例。';
function resourceChange(label,quant,base){
  const delta=relative(quant,base);if(!finite(delta))return null;
  if(Math.abs(delta)<1e-8)return `${label}不变`;
  const amount=Math.abs(delta)<.05?'小于 0.1%':`约 ${Math.abs(delta).toFixed(1)}%`;
  return `${label}${delta>0?'增加':'减少'}${amount}`;
}
function comparisonConclusions(rows,successKey){
  const section=node('section',undefined,'comparison-conclusions');section.setAttribute('aria-label','本次对比结论');
  section.append(node('h3','本次对比结论'),node('p','相对原始精度，按当前所选任务集合计算。','hint'));
  const list=node('ul');
  for(const model of Object.keys(modelNames)){
    const base=rows.find(r=>r.model===model&&r.method==='fp16'),quant=rows.find(r=>r.model===model&&r.method===reportMethod);if(!base&&!quant)continue;
    const item=node('li'),parts=[];item.append(node('strong',modelNames[model]));
    if(!base||!quant)parts.push(`当前仅有${base?'原始精度':qShort()}结果，缺少配对结果，暂不能计算变化`);
    else{
      if(finite(base[successKey])&&finite(quant[successKey])){
        const delta=100*(quant[successKey]-base[successKey]);
        parts.push(Math.abs(delta)<1e-8?`成功率均为 ${percent(base[successKey])}`:
          `成功率从 ${percent(base[successKey])} ${delta>0?'升至':'降至'} ${percent(quant[successKey])}（${Math.abs(delta)<.005?'差值小于 0.01%':`${delta>0?'+':'−'}${Math.abs(delta).toFixed(2)}%`}）`);
      }
      for(const [key,label] of [['steady_nvml_gib','峰值显存'],['query_ms','单次推理耗时'],['energy_per_action_mj','每动作能耗']]){
        const text=resourceChange(label,quant[key],base[key]);if(text)parts.push(text);
      }
      if(!parts.length)parts.push('可对比的指标不足');
    }
    item.append(node('span',parts.join('，')+'。'));list.append(item);
  }
  section.append(list);return section;
}
function tradeoffFigure(rows,successKey,key,width=chartWidth()){
  const info=tradeoffMetrics[key],section=node('section',undefined,'tradeoff-card');
  section.append(node('h3',`成功率与${info.label}`));
  section.append(node('p',`左上方表示成功率更高、资源占用更低；箭头由原始精度指向 ${qShort()}。`,'hint'));
  const valid=rows.filter(r=>finite(r[key])&&r[key]>=0&&finite(r[successKey])&&r[successKey]>=0&&r[successKey]<=1);
  if(!valid.length){section.append(node('p','当前选择没有同时包含成功率与资源指标的结果。','empty'));return section;}
  const height=380,left=50,right=28,top=64,bottom=60,plotWidth=width-left-right,plotHeight=height-top-bottom;
  const maximum=Math.max(...valid.map(r=>r[key]),1e-6),target=maximum*1.12/4,magnitude=10**Math.floor(Math.log10(target));
  const tickStep=([1,2,2.5,5,10].find(v=>v*magnitude>=target)||10)*magnitude,xMax=Math.ceil(maximum*1.08/tickStep)*tickStep;
  const x=value=>left+value/xMax*plotWidth,y=value=>top+(1-value)*plotHeight;
  const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'group','aria-label':`成功率与${info.label}权衡图；横轴从零开始，纵轴为 0 至 100%`,class:'tradeoff-svg'});
  const markerId=`tradeoff-arrow-${key}`,defs=svgNode('defs'),marker=svgNode('marker',{id:markerId,viewBox:'0 0 8 8',refX:7,refY:4,markerWidth:7,markerHeight:7,orient:'auto',markerUnits:'userSpaceOnUse'});
  marker.append(svgNode('path',{d:'M1 1 L7 4 L1 7',class:'tradeoff-arrowhead'}));defs.append(marker);svg.append(defs);
  svg.append(svgNode('text',{x:left,y:18,class:'viz-row-label'},'任务成功率（%）'));
  for(const value of [0,.25,.5,.75,1])svg.append(svgNode('line',{x1:left,x2:width-right,y1:y(value),y2:y(value),class:value===0?'viz-axis':'viz-grid'}),svgNode('text',{x:left-10,y:y(value)+4,'text-anchor':'end',class:'viz-tick'},`${value*100}%`));
  for(let i=0;i<=Math.round(xMax/tickStep);i++){
    const value=i*tickStep,px=x(value),label=Number(value.toPrecision(3)).toLocaleString('en-US',{maximumSignificantDigits:3});
    svg.append(svgNode('line',{x1:px,x2:px,y1:top,y2:height-bottom,class:i===0?'viz-axis':'viz-grid'}),svgNode('text',{x:px,y:height-bottom+22,'text-anchor':'middle',class:'viz-tick'},label));
  }
  svg.append(svgNode('text',{x:left+plotWidth/2,y:height-9,'text-anchor':'middle',class:'viz-row-label'},info.axis));
  const occupied=[];
  for(const model of Object.keys(modelNames)){
    const pair=['fp16',reportMethod].map(method=>valid.find(r=>r.model===model&&r.method===method)),[base,quant]=pair;
    if(!base&&!quant)continue;
    if(base&&quant){
      const dx=x(quant[key])-x(base[key]),dy=y(quant[successKey])-y(base[successKey]),length=Math.hypot(dx,dy);
      if(length>22)svg.append(svgNode('line',{x1:x(base[key])+dx/length*8,y1:y(base[successKey])+dy/length*8,x2:x(quant[key])-dx/length*10,y2:y(quant[successKey])-dy/length*10,class:'tradeoff-arrow','marker-end':`url(#${markerId})`,'data-model':model}));
    }
    for(const row of pair.filter(Boolean)){
      const px=x(row[key]),py=y(row[successKey]),label=`${modelNames[model]} · ${methodShort[row.method]}\n成功率 ${percent(row[successKey])}\n${info.label} ${metric(row[key],info.digits)} ${info.unit}`;
      const group=svgNode('g',{class:'tradeoff-point',tabindex:0,role:'img','aria-label':label.replaceAll('\n','；'),'data-tip':label,'data-model':model,'data-method':row.method,'data-resource':row[key],'data-success':row[successKey]});
      group.append(svgNode('circle',{cx:px,cy:py,r:14,class:'tradeoff-hit'}),svgNode('circle',{cx:px,cy:py,r:row.method==='fp16'?7:5,class:row.method==='fp16'?'viz-base':'viz-quant'}));svg.append(group);
    }
    const points=pair.filter(Boolean),cx=points.reduce((sum,r)=>sum+x(r[key]),0)/points.length,cy=Math.min(...points.map(r=>y(r[successKey])));
    const labelWidth=modelNames[model].length*7+10,lx=Math.max(left,Math.min(width-right-labelWidth,cx-labelWidth/2));
    let ly=cy-16;
    while(occupied.some(b=>lx<b.x+b.width&&lx+labelWidth>b.x&&Math.abs(ly-b.y)<18))ly+=20;
    occupied.push({x:lx,y:ly,width:labelWidth});svg.append(svgNode('text',{x:lx,y:ly,class:'tradeoff-model'},modelNames[model]));
  }
  section.append(svg);
  if(valid.length<rows.length)section.append(node('p','缺少成功率或资源指标的结果未绘入图中。','hint'));
  return section;
}
function tradeoffPanel(rows,successKey){
  const section=node('section',undefined,'tradeoff-panel'),controls=node('div',undefined,'tradeoff-controls'),buttons=node('div',undefined,'chart-mode');buttons.setAttribute('aria-label','权衡图横轴');
  controls.append(node('span','资源指标','muted'));
  for(const [key,info] of Object.entries(tradeoffMetrics)){
    const button=node('button',info.label);button.type='button';button.setAttribute('aria-pressed',String(tradeoffMetric===key));button.onclick=()=>{tradeoffMetric=key;renderReport();$('report').querySelector('.tradeoff-controls button[aria-pressed="true"]')?.focus();};buttons.append(button);
  }
  controls.append(buttons);section.append(controls,tradeoffFigure(rows,successKey,tradeoffMetric));
  if(tradeoffNotes[tradeoffMetric])section.append(node('p',tradeoffNotes[tradeoffMetric],'hint'));
  const download=node('button','下载当前权衡图（SVG）','text-button');download.type='button';download.disabled=!section.querySelector('svg');download.onclick=()=>downloadTradeoffChart(rows,successKey);section.append(download);
  return section;
}
function legend(rows){
  const el=node('div',undefined,'chart-legend');
  for(const [method,cls,label] of [['fp16','base','原始精度（BF16）'],[reportMethod,'quant',methodNames[reportMethod]||reportMethod]])if(rows.some(r=>r.method===method)){const item=node('span');item.append(node('i',undefined,`key ${cls}`),document.createTextNode(label));el.append(item);}
  return el;
}
// Standalone SVG export: inline the light-theme tokens so the file renders anywhere.
const exportStyle='.viz-grid{stroke:#eceef1}.viz-axis{stroke:#c9cdd4}.viz-tick{fill:#6b7280;font-size:11px}.viz-row-label{fill:#454b56;font-size:13px}.viz-value{fill:#14171c;font-size:13px;font-weight:600}.viz-link{stroke:#d3d7de;stroke-width:2;stroke-linecap:round}.viz-base{fill:#fff;stroke:#8d929b;stroke-width:2}.viz-quant{fill:#2a78d6;stroke:#fff;stroke-width:2}.viz-good{fill:#127a3e;font-size:11px;font-weight:600}.viz-bad{fill:#c0362f;font-size:11px;font-weight:600}.viz-flat{fill:#6b7280;font-size:11px;font-weight:600}.viz-hit{fill:none}text{font-family:system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}';
function downloadSuccessChart(cells,suite){
  const cards=[...successCharts(cells,suite,560).children],width=600;let y=96;
  const doc=svgNode('svg',{xmlns:'http://www.w3.org/2000/svg',width});doc.append(svgNode('style',{},exportStyle),svgNode('rect',{width:'100%',height:'100%',fill:'#fff'}));
  doc.append(svgNode('text',{x:32,y:40,fill:'#14171c','font-size':20,'font-weight':600},`EmbodiQ · 任务成功率：原始精度 vs ${qShort()}`));
  doc.append(svgNode('circle',{cx:38,cy:66,r:5,class:'viz-base'}),svgNode('text',{x:50,y:70,class:'viz-tick'},'原始精度（BF16）'),svgNode('circle',{cx:170,cy:66,r:6,class:'viz-quant'}),svgNode('text',{x:182,y:70,class:'viz-tick'},`${methodNames[reportMethod]||reportMethod} · 右侧为 ${qShort()} 成功率及变化`));
  for(const card of cards){
    const svg=card.querySelector('svg'),[, , w,h]=svg.getAttribute('viewBox').split(' ').map(Number);
    doc.append(svgNode('text',{x:32,y:y+18,fill:'#14171c','font-size':15,'font-weight':600},card.querySelector('h3').firstChild.textContent));
    svg.setAttribute('x',32);svg.setAttribute('y',y+28);svg.setAttribute('width',width-64);svg.setAttribute('height',h*(width-64)/w);doc.append(svg);
    y+=28+h*(width-64)/w+24;
  }
  doc.append(svgNode('text',{x:32,y:y+8,class:'viz-tick'},`成功率变化 = ${qShort()} − 原始精度；例如 90% → 87%，显示 −3%。`));y+=32;
  doc.setAttribute('height',y);doc.setAttribute('viewBox',`0 0 ${width} ${y}`);
  const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(doc)],{type:'image/svg+xml'}));
  const link=node('a');link.href=url;link.download='success-rates.svg';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function downloadTradeoffChart(rows,successKey){
  const width=900,chart=tradeoffFigure(rows,successKey,tradeoffMetric,width-64).querySelector('svg');if(!chart)return;
  const height=530,doc=svgNode('svg',{xmlns:'http://www.w3.org/2000/svg',width,height,viewBox:`0 0 ${width} ${height}`});
  doc.append(svgNode('style',{},exportStyle+'.tradeoff-arrow{stroke:#8d929b;stroke-width:1.6}.tradeoff-arrowhead{fill:none;stroke:#8d929b;stroke-width:1.4}.tradeoff-hit{fill:transparent}.tradeoff-model{fill:#454b56;font-size:12px;font-weight:600}'),svgNode('rect',{width:'100%',height:'100%',fill:'#fff'}));
  doc.append(svgNode('text',{x:32,y:34,fill:'#14171c','font-size':20,'font-weight':600},`EmbodiQ · 成功率与${tradeoffMetrics[tradeoffMetric].label}`));
  doc.append(svgNode('text',{x:32,y:57,class:'viz-tick'},reportSuite==='all'?'当前所选任务集合均值':suiteNames[reportSuite]));
  doc.append(svgNode('circle',{cx:40,cy:80,r:6,class:'viz-base'}),svgNode('text',{x:54,y:84,class:'viz-tick'},'原始精度（BF16）'),svgNode('circle',{cx:196,cy:80,r:5,class:'viz-quant'}),svgNode('text',{x:210,y:84,class:'viz-tick'},`${methodNames[reportMethod]||reportMethod} · 箭头由原始精度指向 ${qShort()}`));
  chart.setAttribute('x',32);chart.setAttribute('y',100);chart.setAttribute('width',width-64);chart.setAttribute('height',380);doc.append(chart);
  doc.append(svgNode('text',{x:32,y:508,class:'viz-tick'},tradeoffNotes[tradeoffMetric]||'左上方表示成功率更高、资源占用更低。缺失指标不绘入图中。'));
  const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(doc)],{type:'image/svg+xml'}));
  const link=node('a');link.href=url;link.download=`tradeoff-${tradeoffMetrics[tradeoffMetric].file}.svg`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function renderReport(){
  if(!reportData)return;const data=reportData,container=$('report');container.replaceChildren();tip.hidden=true;reportWidth=chartWidth();
  const order=(list,key)=>value=>list.indexOf(value[key]);
  const quantMethods=QUANT_ORDER.filter(m=>data.cells.some(c=>c.method===m));
  if(quantMethods.length&&!quantMethods.includes(reportMethod))reportMethod=quantMethods[0];
  const cells=data.cells.filter(c=>reportSuite==='all'||c.suite===reportSuite).sort((a,b)=>order(Object.keys(modelNames),'model')(a)-order(Object.keys(modelNames),'model')(b)||order(suiteOrder,'suite')(a)-order(suiteOrder,'suite')(b)||order(['fp16',...QUANT_ORDER],'method')(a)-order(['fp16',...QUANT_ORDER],'method')(b));
  const rows=reportSuite==='all'?data.aggregates:cells,successKey=reportSuite==='all'?'selected_suites_success_rate':'success_rate';
  const label=node('div',undefined,`report-label${data.formal?' formal':''}`);
  label.append(node('span',data.formal?'✓ 正式评测 · 结果已通过完整性检查':'! 结果未满足正式评测条件'));
  label.append(node('span',`${new Set(data.cells.map(c=>c.model+c.method)).size} 个模型/方法组合 · ${new Set(data.cells.map(c=>c.suite)).size} 个任务集合 · ${data.cells.reduce((sum,c)=>sum+c.n_episodes,0).toLocaleString('en-US')} 回合`,'meta'));
  container.append(label);
  const toolbar=node('div',undefined,'report-toolbar'),tabs=node('div',undefined,'suite-tabs');tabs.setAttribute('aria-label','筛选任务集合');
  for(const [value,text] of [['all','全部集合'],...suiteOrder.filter(s=>data.cells.some(c=>c.suite===s)).map(s=>[s,suiteNames[s]||s])]){const button=node('button',text);button.type='button';button.setAttribute('aria-pressed',String(reportSuite===value));button.onclick=()=>{reportSuite=value;renderReport();[...$('report').querySelectorAll('.suite-tabs button')].find(b=>b.getAttribute('aria-pressed')==='true')?.focus();};tabs.append(button);}
  if(quantMethods.length>1){const methods=node('div',undefined,'suite-tabs method-tabs');methods.setAttribute('aria-label','与原始精度对比的量化方法');
    for(const m of quantMethods){const button=node('button',`对比 ${methodShort[m]||m}`);button.type='button';button.setAttribute('aria-pressed',String(reportMethod===m));button.onclick=()=>{reportMethod=m;renderReport();[...$('report').querySelectorAll('.method-tabs button')].find(b=>b.getAttribute('aria-pressed')==='true')?.focus();};methods.append(button);}
    toolbar.append(methods);}
  toolbar.append(tabs,node('span',reportSuite==='all'?'成功率与耗时为所选集合均值，显存为峰值':'仅显示当前集合','muted'));container.append(toolbar);
  container.append(modelTiles(rows,successKey));
  container.append(node('p',changeNote,'change-note'));
  const modes=node('div',undefined,'chart-heading'),buttons=node('div',undefined,'chart-mode');buttons.setAttribute('aria-label','图表类型');
  for(const [value,text] of [['performance','任务成功率'],['resources','速度与显存'],['tradeoffs','性能与资源权衡']]){
    const button=node('button',text);button.type='button';button.setAttribute('aria-pressed',String(reportMode===value));button.onclick=()=>{reportMode=value;renderReport();[...$('report').querySelectorAll('.chart-mode button')].find(b=>b.getAttribute('aria-pressed')==='true')?.focus();};buttons.append(button);
  }
  modes.append(buttons,legend(rows));container.append(modes);
  if(reportMode==='performance'){
    reportWidth=chartWidth();
    const [lo]=successDomain(cells);
    container.append(node('p',`每行连线表示量化前后的变化；横轴从 ${lo}% 起，以放大差异。右侧为 ${qShort()} 成功率及与原始精度的差值。`,'chart-description'));
    container.append(successCharts(cells,reportSuite));
  }else if(reportMode==='tradeoffs'){
    container.append(tradeoffPanel(rows,successKey));
  }else{
    container.append(node('p',`条形从零开始；组标题旁为 ${qShort()} 相对原始精度的变化，越低越好。`,'chart-description'));
    const charts=node('div',undefined,'chart-grid');
    charts.append(pairedBars('运行峰值显存','GiB · 越低越节省显存',rows,'steady_nvml_gib',v=>metric(v,2),'GiB'),pairedBars('平均单次推理耗时','毫秒 / 次 · 越短越好；适合在同一模型内比较',rows,'query_ms',v=>metric(v,1),'ms'));
    container.append(charts);
  }
  container.append(comparisonConclusions(rows,successKey));
  if(reportSuite==='all'){
    container.append(node('h3','模型与方法对比','report-section'));
    container.append(table(['模型','量化方法','所选集合平均成功率','四集合平均成功率','成功率差值','平均单次推理耗时（ms）','每动作推理耗时（ms）','运行峰值显存（GiB）'],data.aggregates.map(r=>[modelNames[r.model]||r.model,methodNames[r.method]||r.method,percent(r.selected_suites_success_rate),percent(r.four_suite_macro_success_rate),r.method==='fp16'?'基准':deltaNode(r.delta_pp_vs_fp16,'%',true,2),metric(r.query_ms,1),metric(r.per_action_ms,1),metric(r.steady_nvml_gib)]),2));
    container.append(node('p','“—”表示当前实验不满足统计条件，或缺少原始精度对照；不表示得分为零。','hint'));
    container.append(node('h3','效率与量化保真度','report-section'));
    container.append(table(['模型','量化方法','P95 单次推理耗时（ms）','每动作能耗（mJ）','平均功耗（W）','量化范围比特/参数','量化范围压缩倍数','动作平均绝对误差','夹爪一致率'],data.aggregates.map(r=>[modelNames[r.model]||r.model,methodNames[r.method]||r.method,metric(r.query_p95_ms,1),metric(r.energy_per_action_mj,1),metric(r.mean_power_w,0),metric(r.bits_per_param_in_scope),metric(r.compression_in_scope),metric(r.action_mean_abs_err,4),percent(r.gripper_agreement)]),2));
    container.append(node('p','动作误差与夹爪一致率是在同一组固定输入上，量化模型相对原始精度的逐输入比较；功耗为整卡功耗，仅在独占显卡时有效。','hint'));
  }
  container.append(node('h3','分集合结果','report-section'));
  const verdictNames={HEADROOM:'有损',NO_HEADROOM:'近似无损',INCONCLUSIVE:'不足以判断'};
  container.append(table(['模型','量化方法','任务集合','成功率','回合数','单次推理耗时（ms）','运行峰值显存（GiB）','加载峰值显存（GiB）','动作平均绝对误差','夹爪一致率','保真度结论'],cells.map(c=>[modelNames[c.model]||c.model,methodNames[c.method]||c.method,suiteNames[c.suite]||c.suite,percent(c.success_rate),c.n_episodes.toLocaleString('en-US'),metric(c.query_ms),metric(c.steady_nvml_gib,3),metric(c.load_alloc_gib,3),metric(c.action_mean_abs_err,4),percent(c.gripper_agreement),c.fidelity_verdict?verdictNames[c.fidelity_verdict]||c.fidelity_verdict:'—']),3));
  container.append(node('p','运行峰值来自显卡监测，加载峰值来自推理框架，二者统计口径不同。各指标说明见下方“指标怎么看？”。','hint'));
  const links=node('div',undefined,'downloads');for(const [file,text] of [['report.md','下载完整报告'],['cells.csv','下载数据表'],['tradeoffs.svg','下载原始对比图']]){const a=node('a',text);a.href=`/api/runs/${current}/report/${file}`;a.download=file;links.append(a);}container.append(links);
  const chartDownload=node('button','下载成功率对比图（SVG）','text-button');chartDownload.type='button';chartDownload.onclick=()=>downloadSuccessChart(cells,reportSuite);links.append(chartDownload);
  const details=node('details',undefined,'technical');details.append(node('summary','数据说明'));
  for(const caveat of data.caveats||[])details.append(node('p',caveat));container.append(details);
}
let reportWidth=0;
window.addEventListener('resize',()=>{clearTimeout(window.reportResize);window.reportResize=setTimeout(()=>{if(reportData&&reportMode!=='resources'&&Math.abs(chartWidth()-reportWidth)>8){reportWidth=chartWidth();renderReport();}},150);});
$('load-report').onclick=async()=>{
  if(!current||readingReport)return;const id=current,revision=++reportRevision;readingReport=true;$('load-report').disabled=true;$('load-report').textContent='正在读取…';notice();
  try{const data=await api(`runs/${id}/report`);if(current!==id||revision!==reportRevision)return;reportData=data;reportSuite='all';renderReport();}
  catch(e){notice(e.message);}finally{readingReport=false;$('load-report').textContent='读取结果';if(state)$('load-report').disabled=state.phase!=='complete'||state.active;}
};
// -- Episode review: recorded failures, video + per-dimension action traces --
const actionDims=['Δx','Δy','Δz','Δroll','Δpitch','Δyaw','夹爪'];
const statusNames={success:'成功',timeout:'超时未完成',policy_error:'模型出错',env_error:'环境出错'};
const rescueNames={critical_point:'存在不可逆点',recoverable_to_end:'始终可挽回（拖延型）',not_quantization_induced:'非量化引入'};
const phaseNames={approach:'接近目标',holding:'夹持搬运',released:'松开之后'};
const rescueShort={critical_point:'不可逆点',recoverable_to_end:'拖延型',not_quantization_induced:'非量化引入'};
const EPISODE_PAGE=200;
let episodeCounts=[],episodeRun='',episodeRows=[],episodeRevision=0,episodePage={n:0,offset:0},episodeView=null,rescueGroups=[],rescueJobsState=[],rescueLogKey='';
const jobStatusNames={starting:'正在启动',running:'正在分析',complete:'已完成',failed:'运行失败',stopped:'已停止',interrupted:'运行中断'};
function setEpisodeRuns(options){
  const keep=episodeRun&&options.some(([,id])=>id===episodeRun)?episodeRun:options[0]?.[1]||'';
  setOptions('episode-run',options,keep);if(keep!==episodeRun){episodeRun=keep;episodeFilters();}
}
function episodeFilters(){
  const run=allRuns.find(r=>r.run_id===episodeRun);
  const fill=(id,values,names)=>{const el=$(id),old=el.value;el.replaceChildren(new Option('全部',''),...(values||[]).map(v=>new Option(names[v]||v,v)));if([...el.options].some(o=>o.value===old))el.value=old;};
  fill('episode-model',run?.models,modelNames);fill('episode-method',run?.methods,methodNames);fill('episode-suite',run?.suites,suiteNames);
  $('episode-hint').textContent=run&&run.record==='off'?'该实验未开启诊断录制：可以浏览回合结果和成功率，但没有视频与动作可回看。新建评测时选择“仅失败回合”录制即可。':'读取后点击“回看”，查看视频、事件时间轴与每一步的动作。';
}
async function loadEpisodes(offset=0){
  if(!episodeRun)return;const revision=++episodeRevision,params=new URLSearchParams({offset:String(offset),limit:String(EPISODE_PAGE)});
  for(const [key,id] of [['model','episode-model'],['method','episode-method'],['suite','episode-suite'],['status','episode-status'],['rescue','episode-rescue-filter']])if($(id).value)params.set(key,$(id).value);
  if($('episode-recorded').checked)params.set('recorded','1');
  $('load-episodes').disabled=true;$('load-episodes').textContent='正在读取…';notice();
  try{const [data,summary]=await Promise.all([api(`runs/${episodeRun}/episodes?${params}`),api(`runs/${episodeRun}/rescue-summary`)]);
    if(revision!==episodeRevision)return;episodeRows=data.episodes;episodePage={n:data.n??data.episodes.length,offset:data.offset??0};episodeCounts=data.counts||[];renderEpisodeOverview();renderEpisodeRows();renderRescueSummary(summary.groups);await refreshRescueJobs();}
  catch(e){notice(e.message);}finally{$('load-episodes').disabled=false;$('load-episodes').textContent='读取回合';}
}
function renderEpisodeRows(){
  const body=$('episode-rows');body.replaceChildren();$('episode-total').textContent=episodePage.n.toLocaleString('en-US');renderEpisodePager();
  if(!episodeRows.length){const tr=node('tr'),td=node('td',emptyEpisodeReason(),'empty');td.colSpan=7;tr.append(td);body.append(tr);return;}
  for(const row of episodeRows){
    const tr=node('tr'),task=node('td');task.append(node('strong',`${suiteNames[row.suite]||row.suite} · 任务 ${row.task_id}`),node('span',`${modelNames[row.model]||row.model} · ${methodNames[row.method]||row.method}`,'muted block'));
    const open=node('button',row.recorded?'回看':row.recording_cleaned?'录制已清理':'无录制','text-button');open.type='button';open.disabled=!row.recorded;open.onclick=()=>openEpisode(row);
    const recorded=node('td');recorded.append(open);
    tr.append(task,node('td',String(row.episode_idx)),node('td',statusNames[row.status]||row.status,row.status==='success'?'good':'bad'),node('td',String(row.env_steps??'—'),'num'),node('td',String(row.n_queries??'—'),'num'),rescueCell(row),recorded);body.append(tr);
  }
}
function renderEpisodePager(){
  const {n,offset}=episodePage,pager=$('episode-pager');pager.hidden=n<=EPISODE_PAGE;if(pager.hidden)return;
  const page=Math.floor(offset/EPISODE_PAGE)+1,pages=Math.ceil(n/EPISODE_PAGE);
  $('episode-page-text').textContent=`第 ${(offset+1).toLocaleString('en-US')}–${Math.min(n,offset+EPISODE_PAGE).toLocaleString('en-US')} 条，共 ${n.toLocaleString('en-US')} 条（第 ${page} / ${pages} 页）`;
  $('episode-prev').disabled=offset===0;$('episode-next').disabled=offset+EPISODE_PAGE>=n;
}
function selectedCounts(){
  return episodeCounts.filter(c=>[['model','episode-model'],['method','episode-method'],['suite','episode-suite']].every(([k,id])=>!$(id).value||c[k]===$(id).value));
}
function renderEpisodeOverview(){
  const section=$('episode-overview'),wrap=$('episode-overview-table'),rows=selectedCounts();wrap.replaceChildren();section.hidden=!rows.length;if(!rows.length)return;
  wrap.append(table(['模型 · 方法','任务集合','回合总数','成功','失败','失败中有录制','成功率'],
    rows.map(c=>[`${modelNames[c.model]||c.model} · ${methodLabel(c.method)}`,suiteNames[c.suite]||c.suite,c.total.toLocaleString('en-US'),c.success.toLocaleString('en-US'),
      c.failed.toLocaleString('en-US'),c.failed_recorded.toLocaleString('en-US'),percent(c.total-c.invalid?c.success/(c.total-c.invalid):null,1)]),2));
}
function emptyEpisodeReason(){
  const rows=selectedCounts(),run=allRuns.find(r=>r.run_id===episodeRun),status=$('episode-status').value;
  const total=rows.reduce((n,c)=>n+c.total,0),failed=rows.reduce((n,c)=>n+c.failed,0),recorded=rows.reduce((n,c)=>n+c.failed_recorded,0);
  if(!total)return '所选范围内还没有完成的回合。';
  if(status==='failed'&&!failed)return `所选范围内 ${total.toLocaleString('en-US')} 个回合全部成功（成功率 100%），没有失败回合可回看。`;
  if($('episode-recorded').checked&&(!recorded||run?.record==='off'))return run?.record==='off'
    ?`共有 ${failed} 个失败回合，但该实验没有开启诊断录制，没有视频与动作可回看。取消勾选“仅显示有录制的回合”可查看列表；新建评测时选择“仅失败回合”录制即可回看。`
    :`共有 ${failed} 个失败回合，但都没有录制。取消勾选“仅显示有录制的回合”可查看列表。`;
  if($('episode-rescue-filter').value)return '没有符合所选归因结论的回合。';
  return '没有符合条件的回合。';
}
function rescueCell(row){
  const td=node('td');
  if(row.status==='success'){td.textContent='—';return td;}
  // failure attribution hands control to original precision, so it does not apply to original precision itself
  if(row.method==='fp16'){const s=node('span','不适用','muted');s.title='失败归因用原始精度模型接管量化模型；原始精度自身的失败不做归因';td.append(s);return td;}
  if(!row.rescue){td.append(node('span','尚未分析','muted'));return td;}
  td.append(node('span',rescueShort[row.rescue.category]||row.rescue.category,`rescue-tag ${row.rescue.category}`));
  if(row.rescue.t_star!=null)td.append(node('span',` ${row.rescue.t_star} → ${row.rescue.t_lost} 步`,'muted'));
  return td;
}
function renderRescueSummary(groups){
  rescueGroups=groups;renderRescueRunner();
  const section=$('rescue-summary'),wrap=$('rescue-summary-table');section.hidden=!groups.some(g=>g.analysed);wrap.replaceChildren();if(section.hidden)return;
  groups=groups.filter(g=>g.analysed);
  const phases=g=>g.phases?`${g.phases.approach} / ${g.phases.holding} / ${g.phases.released}`:'—';
  const dist=g=>g.categories?`不可逆 ${g.categories.critical_point} · 拖延 ${g.categories.recoverable_to_end} · 非量化 ${g.categories.not_quantization_induced}`:'—';
  wrap.append(table(['模型 · 方法','任务集合','已分析 / 失败','结论分布','不可逆点位置','阶段（接近 / 夹持 / 松开）','含暂时区间','平均接管'],
    groups.map(g=>[`${modelNames[g.model]||g.model} · ${methodNames[g.method]||g.method}`,suiteNames[g.suite]||g.suite,`${g.analysed} / ${g.recorded_failures}`,dist(g),
      finite(g.t_star_fraction_median)?`回合 ${percent(g.t_star_fraction_median,0)} 处`:'—',phases(g),
      g.with_transient_window!=null?String(g.with_transient_window):'—',finite(g.takeovers_per_episode)?`${metric(g.takeovers_per_episode,1)} 次`:'—']),2));
  wrap.append(rescueCharts(groups));
  const links=node('p',undefined,'export-links');
  for(const [fmt,label,hint] of [['csv','导出 CSV','每个已分析失败回合一行，可用表格软件打开'],['json','导出 JSON','逐回合记录与上方汇总']]){
    const a=node('a',label);a.href=`/api/runs/${encodeURIComponent(episodeRun)}/rescue-export.${fmt}`;a.setAttribute('download','');a.title=hint;links.append(a);}
  wrap.append(links);
}
const comboLabel=g=>`${modelNames[g.model]||g.model} · ${methodNames[g.method]||g.method} · ${suiteNames[g.suite]||g.suite}`;
// Attribution charts: conclusions per combination, where the point of no return falls, and per task.
const rescueKinds=[['critical_point','不可逆点','viz-cat-critical'],['recoverable_to_end','拖延至结束','viz-cat-recoverable'],['not_quantization_induced','非量化导致','viz-cat-other'],['pending','尚未分析','viz-cat-pending']];
function chartCard(title,hint,svg,wide){const card=node('section',undefined,'chart'+(wide?' chart-wide':''));card.append(node('h3',title),node('p',hint,'hint'),svg);return card;}
function hitRow(g,x,y,w,h,lines){const hit=svgNode('rect',{x,y,width:w,height:h,rx:4,class:'viz-hit',tabindex:0,role:'img','aria-label':lines.join('；')});hit.dataset.tip=lines.join('\n');g.append(hit);return hit;}
function rescueCategoryChart(groups,width){
  const left=4,right=64,top=4,rowH=50,height=top+groups.length*rowH+26,span=width-left-right;
  const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'group','aria-label':'各组合失败回合的归因结论',class:'trend-svg'});
  groups.forEach((g,i)=>{
    const y=top+i*rowH,row=svgNode('g',{class:'viz-row'}),n=g.recorded_failures,counts={...(g.categories||{}),pending:n-g.analysed};
    hitRow(row,0,y,width,rowH-4,[comboLabel(g),`失败回合 ${n}（已分析 ${g.analysed}）`,...rescueKinds.filter(([k])=>counts[k]).map(([k,label])=>`${label} ${counts[k]}（${percent(counts[k]/n,0)}）`)]);
    row.append(svgNode('text',{x:left,y:y+14,class:'viz-row-label'},comboLabel(g)));
    const by=y+22,bh=18;let x=left;
    for(const [k,,cls] of rescueKinds){const w=n?span*(counts[k]||0)/n:0;if(w>0){row.append(svgNode('rect',{x,y:by,width:w,height:bh,class:cls}));
      if(w>22)row.append(svgNode('text',{x:x+w/2,y:by+13,'text-anchor':'middle',class:k==='pending'?'viz-tick':'viz-bar-label'},String(counts[k])));}x+=w;}
    row.append(svgNode('text',{x:width-4,y:by+13,'text-anchor':'end',class:'viz-value'},`${n} 回合`));
    for(const el of row.querySelectorAll(':not(.viz-hit)'))el.setAttribute('pointer-events','none');svg.append(row);
  });
  let lx=left;const ly=height-8;for(const [,label,cls] of rescueKinds){svg.append(svgNode('rect',{x:lx,y:ly-9,width:10,height:10,rx:2,class:cls}),svgNode('text',{x:lx+14,y:ly,class:'viz-tick'},label));lx+=label.length*12+30;}
  return svg;
}
function rescuePositionChart(groups,width){
  const bins=10,left=42,right=12,top=10,panelH=96,gap=30,height=top+groups.length*(panelH+gap);
  const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'group','aria-label':'不可逆点在回合中的位置分布',class:'trend-svg'});
  groups.forEach((g,i)=>{
    const counts=Array(bins).fill(0);for(const f of g.t_star_fractions||[])counts[Math.min(bins-1,Math.floor(f*bins))]++;
    const peak=Math.max(1,...counts),y0=top+i*(panelH+gap)+18,h=panelH-30,bw=(width-left-right)/bins;
    svg.append(svgNode('text',{x:left,y:y0-6,class:'viz-row-label'},`${comboLabel(g)} · ${(g.t_star_fractions||[]).length} 个不可逆点`));
    svg.append(svgNode('line',{x1:left,y1:y0+h,x2:width-right,y2:y0+h,class:'viz-axis'}),svgNode('text',{x:left-6,y:y0+8,'text-anchor':'end',class:'viz-tick'},String(peak)));
    counts.forEach((c,b)=>{const row=svgNode('g',{class:'viz-row'}),bh=h*c/peak,x=left+b*bw;
      hitRow(row,x,y0,bw,h,[comboLabel(g),`回合进度 ${b*10}–${(b+1)*10}%`,`不可逆点 ${c} 个`]);
      if(c)row.append(svgNode('rect',{x:x+2,y:y0+h-bh,width:bw-4,height:bh,class:'viz-cat-critical'}));
      for(const el of row.querySelectorAll(':not(.viz-hit)'))el.setAttribute('pointer-events','none');svg.append(row);});
    for(const t of [0,50,100])svg.append(svgNode('text',{x:left+(width-left-right)*t/100,y:y0+h+14,'text-anchor':t===0?'start':t===100?'end':'middle',class:'viz-tick'},`${t}%`));
  });
  return svg;
}
function rescueTaskChart(groups,width){
  const left=42,right=12,top=10,panelH=110,gap=30,height=top+groups.length*(panelH+gap);
  const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'group','aria-label':'各任务的失败回合与不可逆点',class:'trend-svg'});
  groups.forEach((g,i)=>{
    const known=new Map((g.by_task||[]).map(t=>[t.task_id,t])),last=Math.max(9,...known.keys());
    const tasks=Array.from({length:last+1},(_,id)=>known.get(id)||{task_id:id,failures:0,analysed:0,critical_point:0});
    const peak=Math.max(1,...tasks.map(t=>t.failures)),y0=top+i*(panelH+gap)+18,h=panelH-34,bw=(width-left-right)/tasks.length;
    svg.append(svgNode('text',{x:left,y:y0-6,class:'viz-row-label'},comboLabel(g)));
    svg.append(svgNode('line',{x1:left,y1:y0+h,x2:width-right,y2:y0+h,class:'viz-axis'}),svgNode('text',{x:left-6,y:y0+8,'text-anchor':'end',class:'viz-tick'},String(peak)));
    tasks.forEach((t,j)=>{const row=svgNode('g',{class:'viz-row'}),x=left+j*bw;
      hitRow(row,x,y0,bw,h+16,[`${comboLabel(g)} · 任务 ${t.task_id}`,`失败回合 ${t.failures}（已分析 ${t.analysed}）`,`其中不可逆点 ${t.critical_point}`]);
      const fh=h*t.failures/peak,ch=h*t.critical_point/peak;
      row.append(svgNode('rect',{x:x+3,y:y0+h-fh,width:bw-6,height:fh,class:'viz-cat-pending'}),svgNode('rect',{x:x+3,y:y0+h-ch,width:bw-6,height:ch,class:'viz-cat-critical'}),
        svgNode('text',{x:x+bw/2,y:y0+h+14,'text-anchor':'middle',class:'viz-tick'},bw<44?String(t.task_id):`任务 ${t.task_id}`));
      for(const el of row.querySelectorAll(':not(.viz-hit)'))el.setAttribute('pointer-events','none');svg.append(row);});
  });
  return svg;
}
function rescueCharts(groups){
  const width=Math.max(300,Math.min(1100,($('rescue-summary').clientWidth||900)-34)),half=Math.max(300,Math.floor((width-16)/2));
  const grid=node('div',undefined,'chart-grid rescue-charts');
  grid.append(chartCard('归因结论','每条为一个“模型 · 方法 · 任务集合”组合的失败回合；红色越多，量化造成的不可挽回错误越多。',rescueCategoryChart(groups,width),true),
    chartCard('不可逆点在回合中的位置','横轴为回合进度（不可逆点步数 ÷ 回合总步数），看错误集中在开始、中段还是接近完成时。',rescuePositionChart(groups,half)),
    chartCard('各任务的失败与不可逆点','灰色为失败回合，红色为其中找到不可逆点的回合；看失败集中在哪些任务。',rescueTaskChart(groups,half)));
  return grid;
}
function renderRescueRunner(){
  const run=allRuns.find(r=>r.run_id===episodeRun),section=$('rescue-runner');
  section.hidden=!run||run.record==='off'||!rescueGroups.length||!uploadCaps?.enabled;if(section.hidden)return;
  const combo=$('rescue-combo'),old=combo.value;
  combo.replaceChildren(...rescueGroups.map(g=>new Option(`${comboLabel(g)}（${g.analysed} / ${g.recorded_failures} 已分析）`,`${g.model}.${g.method}.${g.suite}`)));
  if([...combo.options].some(o=>o.value===old))combo.value=old;
  const gpu=$('rescue-gpu');if(!gpu.options.length){gpu.replaceChildren(...[...$('gpu').options].filter(o=>o.value!=='').map(o=>new Option(o.textContent,o.value)));}
}
async function refreshRescueJobs(){
  if(!episodeRun||$('rescue-runner').hidden)return;
  try{rescueJobsState=(await api(`runs/${episodeRun}/rescue-jobs`)).jobs;}catch(e){notice(e.message);return;}
  const body=$('rescue-jobs');body.replaceChildren();
  if(!rescueJobsState.length){const tr=node('tr'),td=node('td','尚未运行失败归因。','empty');td.colSpan=6;tr.append(td);body.append(tr);}
  for(const job of rescueJobsState){
    const g=rescueGroups.find(x=>`${x.model}.${x.method}.${x.suite}`===job.key),tr=node('tr'),ops=node('td');
    const log=node('button','日志','text-button');log.type='button';log.onclick=()=>{rescueLogKey=job.key;$('rescue-log-details').hidden=false;$('rescue-log-details').open=true;refreshRescueLog();};ops.append(log);
    if(job.status==='running'){const stop=node('button','停止','text-button');stop.type='button';stop.onclick=async()=>{stop.disabled=true;try{await api(`runs/${episodeRun}/rescue-jobs/${job.key}/cancel`,{});}catch(e){notice(e.message);}await refreshRescueJobs();};ops.append(stop);}
    tr.append(node('td',g?comboLabel(g):job.key),node('td',jobStatusNames[job.status]||job.status,`job-${job.status}`),
      node('td',g?`${g.analysed} / ${g.recorded_failures}`:'—','num'),node('td',(job.started||'—').replace('T',' ')),node('td',(job.finished||'—').replace('T',' ')),ops);
    body.append(tr);
  }
  $('rescue-start').disabled=rescueJobsState.some(j=>j.key===$('rescue-combo').value&&j.status==='running');
  if(rescueLogKey)refreshRescueLog();
}
async function refreshRescueLog(){
  if(!rescueLogKey)return;
  try{const data=await api(`runs/${episodeRun}/rescue-jobs/${rescueLogKey}/log`);$('rescue-log').textContent=(data.truncated?'…\n':'')+(data.text||'暂无输出。');$('rescue-log-key').textContent=rescueLogKey;}
  catch(e){$('rescue-log').textContent=e.message;}
}
$('rescue-start').onclick=async()=>{
  const [model,method,suite]=$('rescue-combo').value.split('.');if(!model)return;
  $('rescue-start').disabled=true;notice();
  try{await api(`runs/${episodeRun}/rescue`,{model,method,suite,gpu:Number($('rescue-gpu').value),mode:$('rescue-mode').value,record_branch:$('rescue-branch').checked});
    rescueLogKey=`${model}.${method}.${suite}`;setTimeout(refreshRescueJobs,800);}
  catch(e){notice(e.message);$('rescue-start').disabled=false;}
};
$('rescue-combo').onchange=()=>{$('rescue-start').disabled=rescueJobsState.some(j=>j.key===$('rescue-combo').value&&j.status==='running');};
// While an analysis runs, keep its progress, verdicts and summary current.
setInterval(async()=>{
  if($('view-episodes').hidden||!rescueJobsState.some(j=>j.status==='running'||j.status==='starting'))return;
  try{const summary=await api(`runs/${episodeRun}/rescue-summary`);renderRescueSummary(summary.groups);}catch(e){return;}
  await refreshRescueJobs();
},3000);
function episodePath(row,method=row.method){return `runs/${episodeRun}/episodes/${row.model}/${method}/${row.suite}/${row.task_id}/${row.episode_idx}`;}
async function openEpisode(row){
  const revision=++episodeRevision;notice();
  try{
    const main=await api(episodePath(row));let ref=null;
    // FP16 on the same initial state: this run's own recording if it kept one ("record failures"
    // keeps only failures), otherwise the full reference episode recorded by the failure attribution.
    if(row.method!=='fp16'){
      ref=await api(episodePath(row,'fp16')).catch(()=>null);
      if(!ref&&main.rescue?.has_reference)ref=await api(`${episodePath(row)}/reference`).catch(()=>null);
    }
    if(revision!==episodeRevision)return;renderEpisode(row,main,ref);
  }catch(e){notice(e.message);}
}
const methodLabel=m=>methodNames[m]||m;
function episodeSummary(row,main,ref){
  const r=main.rescue,parts=[];
  parts.push(main.status==='success'?`${methodLabel(row.method)}模型在第 ${main.env_steps} 步完成了任务。`
    :`${methodLabel(row.method)}模型${main.status==='timeout'?`用满 ${main.env_steps} 步仍未完成任务（超时）`:`在第 ${main.env_steps} 步${statusNames[main.status]||main.status}`}。`);
  if(ref)parts.push(`原始精度模型从同一初始状态出发，${ref.status==='success'?`第 ${ref.env_steps} 步完成了任务`:`用满 ${ref.env_steps} 步也未完成`}。`);
  else if(row.method!=='fp16')parts.push('本次实验没有原始精度在同一初始状态的录制，无法并排对照。');
  if(r?.category==='critical_point')parts.push(`失败归因：在第 ${r.t_star} 步之前把控制权交给原始精度模型，任务仍能完成；从第 ${r.t_lost} 步起无论何时交接都无法挽回——量化模型在这两步之间做出了决定性的错误动作。`);
  else if(r?.category==='recoverable_to_end')parts.push('失败归因：任何时刻交给原始精度模型都还能完成任务，量化模型并没有犯下不可挽回的错误，只是没能在时限内完成。');
  else if(r?.category==='not_quantization_induced')parts.push('失败归因：原始精度模型从一开始接手也无法完成，这次失败不能归咎于量化。');
  else if(main.status!=='success'&&row.method!=='fp16')parts.push('这一回合尚未做失败归因，可在上方“运行失败归因”中分析。');
  return parts;
}
function renderEpisode(row,main,ref){
  stopEpisodePlayer();
  const panel=$('episode-detail');panel.hidden=false;tip.hidden=true;
  const r=main.rescue;
  $('episode-title').textContent=`${suiteNames[row.suite]||row.suite} · 任务 ${row.task_id} · 回合 ${row.episode_idx}`;
  $('episode-meta').textContent=`${modelNames[row.model]||row.model} · 初始状态 ${row.initial_state_id??'—'} · 随机种子 ${main.seed??'—'}`;
  $('episode-task').textContent=main.task_description?`任务指令：${main.task_description}`:'';
  const summary=$('episode-summary');summary.replaceChildren(...episodeSummary(row,main,ref).map(t=>node('p',t)));
  // media: each video is placed on the shared step clock by its own offset and length
  const media=[];
  const add=(label,status,offset,last,src,note)=>media.push({label,status,offset,last,src,note});
  if(main.has_video)add(methodLabel(row.method),main.status,0,main.env_steps,`/api/${episodePath(row)}/video`);
  if(ref?.has_video)add('原始精度',ref.status,0,ref.env_steps,ref.source==='reference'?`/api/${episodePath(row)}/reference-video`:`/api/${episodePath(row,'fp16')}/video`);
  if(r?.has_branch_video&&r.branch_steps!=null)add('原始精度接管',r.branch_status,r.t_star,r.branch_steps,`/api/${episodePath(row)}/takeover-video`);
  const videos=$('episode-videos');videos.replaceChildren();
  for(const m of media){
    const figure=node('figure','',''),frame=node('div',undefined,'video-frame'),v=node('video'),overlay=node('div',undefined,'video-overlay');
    v.preload='auto';v.muted=true;v.playsInline=true;v.src=m.src;v.onclick=()=>toggleEpisodePlay();
    overlay.hidden=true;frame.append(v,overlay);
    const cap=node('figcaption');cap.append(node('strong',m.label),node('span',` · ${m.offset?`第 ${m.offset}–${m.last} 步`:`共 ${m.last} 步`} · ${statusNames[m.status]||m.status||''}`,m.status==='success'?'good':'bad'));
    if(m.note)cap.append(node('span',` · ${m.note}`,'muted'));
    figure.append(frame,cap);videos.append(figure);m.video=v;m.overlay=overlay;
  }
  if(!media.length)videos.append(node('p','这一回合没有视频录制。','empty'));
  $('episode-sync').textContent=media.length>1
    ?'所有视频按“执行步数”对齐播放：同一时刻显示的是各自第几步的画面。先结束的视频会停在最后一帧并标出结果，其余视频继续播放；接管视频只在接管之后有画面。点击画面也可播放/暂停。'
    :'点击画面或“播放”开始回放。';
  const maxStep=Math.max(1,...media.map(m=>m.last),main.env_steps||0,ref?.env_steps||0);
  episodeView={row,main,ref,fps:main.fps||20,cursors:[],media,maxStep,step:0,playing:false,raf:0,last:0};
  renderRescue(r,main.env_steps);
  $('episode-rescue-block').hidden=!r;$('episode-charts-no').textContent=r?'5':'4';
  renderTimeline();renderEpisodeCharts();
  const ms=main.query_ms.slice().sort((x,y)=>x-y),mid=ms.length?ms[Math.floor(ms.length/2)]:null;
  $('episode-latency').textContent=ms.length?`本回合共调用模型 ${ms.length} 次，每次输出 ${main.num_valid[0]} 步动作；单次推理耗时中位数 ${metric(mid,1)} ms，最大 ${metric(ms[ms.length-1],1)} ms（录制时测得，仅供参考，正式耗时见评测结果页）。`:'';
  const err=$('episode-error');err.hidden=!main.error;err.textContent=main.error?`${main.error.type}: ${main.error.msg}`:'';
  seekEpisode(0);
  panel.scrollIntoView({behavior:'smooth',block:'start'});
}
// -- shared step clock --------------------------------------------------------
function stopEpisodePlayer(){if(episodeView){episodeView.playing=false;cancelAnimationFrame(episodeView.raf);for(const m of episodeView.media||[])m.video?.pause();}}
function toggleEpisodePlay(){
  const v=episodeView;if(!v)return;
  if(v.playing){v.playing=false;cancelAnimationFrame(v.raf);syncEpisode(true);}
  else{if(v.step>=v.maxStep)v.step=0;v.playing=true;v.last=performance.now();v.raf=requestAnimationFrame(tickEpisode);syncEpisode(true);}
  $('episode-play').textContent=v.playing?'暂停':'播放';
}
function tickEpisode(now){
  const v=episodeView;if(!v||!v.playing)return;
  v.step=Math.min(v.maxStep,v.step+(now-v.last)/1000*v.fps*Number($('episode-speed').value));v.last=now;
  if(v.step>=v.maxStep){v.playing=false;$('episode-play').textContent='播放';}
  syncEpisode(false);
  if(v.playing)v.raf=requestAnimationFrame(tickEpisode);
}
function seekEpisode(step){const v=episodeView;if(!v)return;v.step=Math.max(0,Math.min(v.maxStep,step));v.last=performance.now();syncEpisode(true);}
function syncEpisode(hard){
  const v=episodeView,rate=Number($('episode-speed').value);
  for(const m of v.media){
    const local=v.step-m.offset,video=m.video;
    let msg='';
    if(local<0)msg=`将于第 ${m.offset} 步接管`;
    else if(v.step>=m.last)msg=m.status==='success'?`第 ${m.last} 步完成任务 ✓`:`第 ${m.last} 步结束：${statusNames[m.status]||m.status}`;
    m.overlay.hidden=!msg;m.overlay.textContent=msg;m.overlay.className=`video-overlay ${local<0?'pending':m.status==='success'?'done':'ended'}`;
    const target=Math.max(0,Math.min(local,m.last-m.offset))/v.fps;
    const active=v.playing&&local>=0&&local<m.last-m.offset;
    if(hard||!active||Math.abs(video.currentTime-target)>0.25)
      try{video.currentTime=Math.min(target,Math.max(0,(video.duration||target+1)-0.001));}catch(e){}
    video.playbackRate=rate;
    if(active&&video.paused)video.play().catch(()=>{});
    if(!active&&!video.paused)video.pause();
  }
  const step=Math.round(v.step);
  $('episode-step').textContent=`第 ${step} / ${v.maxStep} 步`;
  for(const [cursor,x] of v.cursors){const px=x(step).toFixed(1);cursor.setAttribute('x1',px);cursor.setAttribute('x2',px);}
}
// -- event timeline -----------------------------------------------------------
function renderTimeline(){
  const v=episodeView,{main,ref}=v,r=main.rescue,wrap=$('episode-timeline');wrap.replaceChildren();
  const W=Math.max(320,(wrap.clientWidth||900)),l=12,rr=12,x=t=>l+(W-l-rr)*Math.min(t,v.maxStep)/v.maxStep;
  const marks=[];
  if(r?.t_star!=null)marks.push([r.t_star,'tl-ok',`最晚可挽回 · ${r.t_star}`],[r.t_lost,'tl-lost',`不可逆 · ${r.t_lost}`]);
  if(ref)marks.push([ref.env_steps,ref.status==='success'?'tl-done':'tl-end',`原始精度${ref.status==='success'?'完成':'结束'} · ${ref.env_steps}`]);
  marks.push([main.env_steps,main.status==='success'?'tl-done':'tl-end',`${methodLabel(v.row.method)}${main.status==='success'?'完成':'结束'} · ${main.env_steps}`]);
  marks.sort((a,b)=>a[0]-b[0]);
  // label rows: a label goes to the first row where it does not overlap an earlier one
  const rowsEnd=[],laid=marks.map(([t,cls,label])=>{
    const w=label.length*12+10,px=x(t),left=Math.min(W-rr-w,Math.max(l,px-w/2));
    let row=0;while(rowsEnd[row]!=null&&rowsEnd[row]>left)row++;rowsEnd[row]=left+w;
    return {t,cls,label,px,left,w,row};});
  const rowH=18,top=8+rowsEnd.length*rowH,trackY=top+14,H=trackY+30;
  const svg=svgNode('svg',{viewBox:`0 0 ${W} ${H}`,width:W,height:H,class:'timeline-svg',role:'group','aria-label':'事件时间轴，点击跳转到对应步数'});
  svg.append(svgNode('rect',{x:l,y:trackY-4,width:W-l-rr,height:8,rx:4,class:'tl-track'}));
  if(r?.t_star!=null){
    for(const [a,b] of r.transient||[])svg.append(svgNode('rect',{x:x(a),y:trackY-7,width:Math.max(5,x(b)-x(a)),height:14,class:'tl-transient'}));
    svg.append(svgNode('rect',{x:x(r.t_star),y:trackY-7,width:Math.max(6,x(r.t_lost)-x(r.t_star)),height:14,class:'tl-critical'}));
  }
  for(const m of laid){
    const ly=top-6-m.row*rowH;
    const g=svgNode('g',{class:`tl-mark ${m.cls}`,tabindex:0,role:'button','aria-label':`跳到第 ${m.t} 步：${m.label}`});
    g.append(svgNode('line',{x1:m.px,x2:m.px,y1:ly+4,y2:trackY+8}),svgNode('text',{x:m.left+m.w/2,y:ly,'text-anchor':'middle'},m.label));
    g.addEventListener('click',e=>{e.stopPropagation();seekEpisode(m.t);});g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();seekEpisode(m.t);}});
    svg.append(g);
  }
  for(const t of [0,Math.round(v.maxStep/2),v.maxStep])svg.append(svgNode('text',{x:x(t),y:H-6,class:'viz-tick','text-anchor':t===0?'start':t===v.maxStep?'end':'middle'},`${t}`));
  const head=svgNode('line',{x1:l,x2:l,y1:trackY-12,y2:trackY+12,class:'tl-head'});svg.append(head);
  v.cursors.push([head,x]);
  svg.addEventListener('click',e=>{const b=svg.getBoundingClientRect();seekEpisode(Math.round((e.clientX-b.left)/b.width*W-l)/(W-l-rr)*v.maxStep);});
  wrap.append(svg);
  const legend=$('episode-timeline-legend');legend.replaceChildren();
  const items=[['tl-head','当前播放位置']];
  if(r?.t_star!=null)items.push(['tl-ok','最晚可挽回：此前交给原始精度仍能完成'],['tl-critical','红色区间：决定性错误发生在这里'],['tl-lost','不可逆：此后交接也无法完成']);
  if(r?.transient?.length)items.push(['tl-transient','黄色区间：此处交接会失败，但之后又能挽回（暂时困难，任务未丢失）']);
  items.push(['tl-done','完成任务'],['tl-end','超时或出错结束']);
  for(const [cls,label] of items){const s=node('span');s.append(node('i',undefined,`tl-key ${cls}`),document.createTextNode(label));legend.append(s);}
}
// -- action charts ------------------------------------------------------------
const actionDimNames=['前后移动','左右移动','上下移动','绕前后轴转动','绕左右轴转动','绕竖直轴转动','夹爪'];
function renderEpisodeCharts(){
  const v=episodeView,{main,ref}=v,wrap=$('episode-charts');wrap.replaceChildren();
  v.cursors=v.cursors.filter(([c])=>c.classList.contains('tl-head'));
  const legend=$('episode-legend');legend.replaceChildren();
  const r=main.rescue,items=[['line-quant',`${methodLabel(v.row.method)}的动作`]];
  if(ref)items.push(['line-base','原始精度在同一初始状态下的动作（对照）']);
  items.push(['line-cursor','当前播放位置']);
  if(r?.t_star!=null)items.push(['line-ok','最晚可挽回步'],['line-lost','不可逆步（红色阴影为两者之间）']);
  if(r?.transient?.length)items.push(['line-transient','暂时不可挽回区间']);
  items.push(['line-flip','夹爪开合切换（仅夹爪图）']);
  for(const [cls,label] of items){const s=node('span');s.append(node('i',undefined,`line-key ${cls}`),document.createTextNode(label));legend.append(s);}
  const dims=$('episode-show-rot').checked?[0,1,2,3,4,5,6]:[0,1,2,6];
  const cols=dims.length===4?2:3;wrap.style.gridTemplateColumns=`repeat(${cols},minmax(0,1fr))`;
  const W=Math.max(260,Math.floor(((wrap.clientWidth||900)-(cols-1)*18)/cols)),H=130,pad={l:44,r:10,t:24,b:20};
  const x=t=>pad.l+(W-pad.l-pad.r)*Math.min(t,v.maxStep)/v.maxStep;
  for(const d of dims){
    const series=[[main,'quant'],...(ref?[[ref,'base']]:[])],vals=series.flatMap(([s])=>s.actions.map(a=>a[d]));
    let lo=Math.min(...vals),hi=Math.max(...vals);if(d===6){lo=-1.2;hi=1.2;}if(!(hi>lo)){lo-=1;hi+=1;}
    const y=val=>pad.t+(H-pad.t-pad.b)*(1-(val-lo)/(hi-lo));
    const svg=svgNode('svg',{viewBox:`0 0 ${W} ${H}`,width:W,height:H,class:'episode-chart',role:'img','aria-label':`${actionDimNames[d]}随执行步变化`});
    svg.append(svgNode('text',{x:pad.l,y:14,class:'viz-row-label'},actionDimNames[d]+(d===6?'（+1 闭合 / −1 张开）':'')));
    const ticks=d===6?[-1,1]:[lo,hi];
    for(const t of ticks)svg.append(svgNode('text',{x:pad.l-4,y:y(t)+4,class:'viz-tick','text-anchor':'end'},d===6?(t>0?'闭合':'张开'):(Math.abs(t)>=10?t.toFixed(0):t.toFixed(2))));
    svg.append(svgNode('line',{x1:pad.l,y1:H-pad.b,x2:W-pad.r,y2:H-pad.b,class:'viz-axis'}));
    svg.append(svgNode('text',{x:W-pad.r,y:H-4,class:'viz-tick','text-anchor':'end'},`${v.maxStep} 步`));
    if(r?.t_star!=null){
      for(const [a,b] of r.transient||[])svg.append(svgNode('rect',{x:x(a),y:pad.t,width:Math.max(4,x(b)-x(a)),height:H-pad.t-pad.b,class:'viz-transient'}));
      svg.append(svgNode('rect',{x:x(r.t_star),y:pad.t,width:Math.max(6,x(r.t_lost)-x(r.t_star)),height:H-pad.t-pad.b,class:'viz-critical'}));
      for(const [t,cls] of [[r.t_star,'viz-rescue-ok'],[r.t_lost,'viz-rescue-lost']])svg.append(svgNode('line',{x1:x(t),y1:pad.t,x2:x(t),y2:H-pad.b,class:cls}));
    }
    if(d===6)for(const f of main.gripper_flips)svg.append(svgNode('line',{x1:x(f),y1:pad.t,x2:x(f),y2:H-pad.b,class:'viz-flip'}));
    for(const [s,cls] of series.slice().reverse())
      svg.append(svgNode('polyline',{points:s.actions.map((a,i)=>`${x(i*s.stride).toFixed(1)},${y(a[d]).toFixed(1)}`).join(' '),class:`episode-line ${cls}`}));
    const cursor=svgNode('line',{x1:pad.l,y1:pad.t,x2:pad.l,y2:H-pad.b,class:'episode-cursor'});svg.append(cursor);v.cursors.push([cursor,x]);
    const hit=svgNode('rect',{x:pad.l,y:0,width:W-pad.l-pad.r,height:H,class:'viz-hit',tabindex:0});
    hit.dataset.tip=`${actionDimNames[d]}：移动指针查看数值，点击跳转`;
    const stepAt=e=>{const b=hit.getBoundingClientRect();return Math.round(v.maxStep*Math.min(1,Math.max(0,(e.clientX-b.left)/b.width)));};
    hit.addEventListener('pointermove',e=>{const t=stepAt(e),at=s=>{const i=Math.min(s.actions.length-1,Math.round(t/s.stride));return t<=s.env_steps&&s.actions[i]?metric(s.actions[i][d],3):'已结束';};
      hit.dataset.tip=`第 ${t} 步 · ${actionDimNames[d]}\n${methodLabel(v.row.method)}：${at(main)}${ref?`\n原始精度：${at(ref)}`:''}\n点击跳到这一步`;});
    hit.addEventListener('click',e=>seekEpisode(stepAt(e)));
    svg.append(hit);wrap.append(svg);
  }
  syncEpisode(true);
}
function renderRescue(rescue,steps){
  const el=$('episode-rescue');el.replaceChildren();if(!rescue)return;
  const verdict=node('p',undefined,'rescue-verdict');verdict.append(node('strong',rescueNames[rescue.category]||rescue.category));el.append(verdict);
  const dl=node('dl',undefined,'rescue-facts'),fact=(k,val)=>{dl.append(node('dt',k),node('dd',val));};
  if(rescue.category==='critical_point'){
    const mae=rescue.action_vs_reference?.mean_abs_err;
    fact('最晚可挽回步',`第 ${rescue.t_star} 步：在这一步把控制权交给原始精度模型，任务仍能完成。`);
    fact('不可逆点',`第 ${rescue.t_lost} 步：从这一步起，无论何时交接都无法再完成任务。量化模型在第 ${rescue.t_star}–${rescue.t_lost} 步之间做出了决定性的错误动作（共 ${steps} 步）。`);
    fact('当时的任务阶段',`${phaseNames[rescue.phase]||rescue.phase}${rescue.phase==='approach'?'（夹爪尚未闭合，还在靠近目标）':''}`);
    fact('两模型动作差异',`${finite(mae)?`平均差 ${metric(mae,3)}`:'—'}${rescue.gripper_flip?'，夹爪方向不一致':'，夹爪方向一致（错误来自移动/转动，而非开合）'}`);
    const windows=(rescue.transient||[]).map(([a,b])=>a===b?`第 ${a} 步`:`第 ${a}–${b} 步`).join('、');
    if(windows)fact('暂时不可挽回区间',`${windows}：在这里交接也会失败，但之后交接又能成功——说明这只是对原始精度模型也难处理的中间状态，任务当时并未丢失。`);
  }else if(rescue.category==='recoverable_to_end')fact('说明','任何时刻交给原始精度模型都还能完成任务：量化模型没有犯下不可挽回的错误，只是没能在时限内完成。');
  else fact('说明','原始精度模型从第 0 步接手也无法完成，这次失败不归因于量化。');
  fact('分析方式',`共尝试接管 ${rescue.tried.length} 次（${rescue.mode==='scan'?'逐点扫描全部查询点':'从回合末尾向前搜索'}）。`);
  el.append(dl);
}
$('episode-run').onchange=()=>{episodeRun=$('episode-run').value;episodeFilters();episodeRows=[];episodeCounts=[];renderEpisodeOverview();renderEpisodeRows();stopEpisodePlayer();$('episode-detail').hidden=true;};
$('load-episodes').onclick=()=>loadEpisodes();
$('episode-prev').onclick=()=>loadEpisodes(Math.max(0,episodePage.offset-EPISODE_PAGE));
$('episode-next').onclick=()=>loadEpisodes(episodePage.offset+EPISODE_PAGE);
$('episode-play').onclick=toggleEpisodePlay;
$('episode-speed').onchange=()=>{if(episodeView)syncEpisode(true);};
$('episode-show-rot').onchange=()=>{if(episodeView)renderEpisodeCharts();};
for(const id of ['episode-model','episode-method','episode-suite','episode-status','episode-rescue-filter','episode-recorded'])$(id).onchange=()=>loadEpisodes();
window.addEventListener('resize',()=>{if(episodeView&&!$('episode-detail').hidden){clearTimeout(window.episodeResize);window.episodeResize=setTimeout(()=>{renderTimeline();renderEpisodeCharts();},150);}});
// The live workbench owns its API. Only a standalone demo installs the read-only transport.
async function initialCapabilities(){
  if(location.protocol!=='file:' && location.pathname==='/'){
    const response=await fetch('/api/capabilities');
    if(response.status!==404){
      if(!response.ok)throw new Error('无法读取评测服务配置');
      return response.json();
    }
  }
  const stylesheet=node('link');
  stylesheet.rel='stylesheet';stylesheet.href='./guide.css';document.head.append(stylesheet);
  for(const file of ['demo-data.js','demo.js','guide.js']){
    await new Promise((resolve,reject)=>{
      const script=node('script');script.src='./'+file;
      script.onload=resolve;script.onerror=()=>reject(new Error('无法载入 '+file));
      document.head.append(script);
    });
  }
  document.querySelector('.demo-banner').hidden=false;
  return api('capabilities');
}
(async()=>{
  try{const caps=await initialCapabilities();token=caps.csrf_token;
    choices('models',caps.models,modelNames);choices('suites',caps.suites,suiteNames);
    syncCapabilities(caps);choices('asset-suites',caps.suites,suiteNames,()=>true,()=>false);initDiagnostics(caps);uploadCaps=caps.uploads||{enabled:false};
    if(uploadCaps.enabled)renderAssetQuota(uploadCaps);else $('asset-storage-limit').textContent='只读演示不接收文件。请在真实工作台使用上传功能。';
    if(!uploadCaps.enabled){for(const el of $('asset-form').querySelectorAll('input,select,button'))el.disabled=true;}
    if(uploadCaps.enabled)restoreUploadForm();renderWeightSources();assetGuidance();if(uploadCaps.enabled)await refreshAssets();else renderAssetLibrary();
    await refreshGpuList();await refresh();setInterval(refresh,3000);setInterval(()=>refreshGpuMemory(),3000);
  }catch(e){notice('页面初始化失败：'+e.message);}
})();
