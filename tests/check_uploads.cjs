/* Real local upload API; intercept evaluation submission so no GPU job starts.
   Start a disposable workbench first, then set EMBODIQ_TEST_URL and PLAYWRIGHT_MODULE. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),os=require('node:os'),path=require('node:path');
const base=process.env.EMBODIQ_TEST_URL||'http://127.0.0.1:8791';
const out=fs.mkdtempSync(path.join(os.tmpdir(),'embodiq-uploads-'));
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try{
  const page=await browser.newPage({viewport:{width:1600,height:1100}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  const name='浏览器检查-'+Date.now();
  await page.goto(base+'/#assets');
  await page.waitForFunction(()=>document.getElementById('asset-suite-field').querySelectorAll('input').length===4);
  await page.locator('#asset-name').fill(name);
  await page.locator('#asset-suites input[value="libero_spatial"]').check();
  const files={
   'config.json':JSON.stringify({model_type:'openvla'}),'preprocessor_config.json':'{}',
   'tokenizer_config.json':'{}','tokenizer.json':'{}','dataset_statistics.json':JSON.stringify({libero_spatial:{}}),
   'model.safetensors':Buffer.alloc(5*1024*1024,1)
  };
  const folder=path.join(out,'weights');fs.mkdirSync(folder);
  for(const [name,data] of Object.entries(files))fs.writeFileSync(path.join(folder,name),data);
  await page.locator('#asset-files').setInputFiles(Object.keys(files).map(name=>path.join(folder,name)));
  let chunkStarted=false,release;const gate=new Promise(resolve=>{release=resolve;});let first=true,created=0;
  page.on('request',req=>{if(req.url()===base+'/api/assets'&&req.method()==='POST')created++;});
  await page.route('**/api/assets/*/files/*',async route=>{if(first){first=false;chunkStarted=true;await gate;}await route.continue().catch(()=>{});});
  await page.locator('#asset-upload').click();
  await page.waitForFunction(()=>document.getElementById('asset-stop').hidden===false);
  while(!chunkStarted)await page.waitForTimeout(20);
  await page.locator('#asset-stop').click();release();
  await page.waitForFunction(()=>document.getElementById('asset-progress-text').textContent.includes('已暂停'));
  await page.waitForFunction(()=>!document.getElementById('asset-upload').disabled);
  await page.reload();
  await page.waitForFunction(expected=>document.getElementById('asset-name').value===expected,name);
  await page.locator('#asset-folder').setInputFiles(folder);
  await page.locator('#asset-upload').click();
  await page.waitForFunction(()=>document.getElementById('asset-progress-text').textContent.startsWith('文件检查通过'));
  assert.equal(created,1,'继续上传不应重复创建资源');
  const library=await page.evaluate(async()=>await(await fetch('/api/assets')).json());
  const asset=library.assets.find(a=>a.name===name);assert(asset&&asset.status==='ready'&&asset.sha256);
  await page.waitForFunction(()=>!document.getElementById('asset-outcome').hidden);
  assert.equal(await page.locator('#asset-step-use').getAttribute('aria-current'),'step');
  await page.locator('#asset-outcome').getByRole('button',{name:'用于评测',exact:true}).click();
  await page.waitForFunction(()=>location.hash==='#create');
  assert.deepEqual(await page.locator('#models input:checked').evaluateAll(inputs=>inputs.map(input=>input.value)),['openvla']);
  assert.deepEqual(await page.locator('#suites input:checked').evaluateAll(inputs=>inputs.map(input=>input.value)),['libero_spatial']);
  assert.equal(await page.locator('#weight-openvla-libero_spatial').inputValue(),asset.id);
  assert((await page.locator('#selection-summary').textContent()).includes(name));
  let submitted;
  await page.route('**/api/runs',async route=>{
   if(route.request().method()==='POST'){submitted=route.request().postDataJSON();return route.fulfill({status:400,contentType:'application/json',body:JSON.stringify({error:'浏览器检查已拦截提交，不启动模型。'})});}
   return route.continue();
  });
  // A server without GPUs cannot submit; validate the same selection through preview.
  const selection=await page.evaluate(()=>selection());
  assert.equal(selection.weights.openvla.libero_spatial,asset.id);
  const preview=await page.evaluate(async request=>{
   const caps=await(await fetch('/api/capabilities')).json();
   return(await fetch('/api/preview',{method:'POST',headers:{'Content-Type':'application/json','X-Embodiq-Token':caps.csrf_token},body:JSON.stringify({...request,gpu:0})})).status;
  },selection);assert.equal(preview,200);
  if(selection.gpu!==null){await page.waitForFunction(()=>!document.getElementById('submit').disabled);await page.locator('#submit').click();assert.equal(submitted.weights.openvla.libero_spatial,asset.id);}
  await page.goto(base+'/#assets');
  await page.waitForFunction(()=>document.getElementById('asset-suites').children.length===4);
  await page.locator('#asset-name').fill(name+'-量化代码');await page.locator('#asset-kind').selectOption('quant_code');await page.locator('#asset-family').selectOption('custom');
  await page.locator('#asset-files').setInputFiles({name:'quant.py',mimeType:'text/plain',buffer:Buffer.from('raise RuntimeError("must never execute uploaded code")')});
  await page.locator('#asset-upload').click();
  await page.waitForFunction(()=>document.getElementById('asset-progress-text').textContent.includes('待完成模型或量化接口适配'));
  await page.waitForFunction(()=>document.getElementById('asset-library-list').textContent.includes('待适配'));
  await page.locator('#asset-filter').selectOption('ready');
  assert(!(await page.locator('#asset-library-list').textContent()).includes(name+'-量化代码'));
  await page.locator('#asset-search').fill(name);
  const record=page.locator('[data-asset-id="'+asset.id+'"]');
  await record.getByText('查看文件清单',{exact:true}).click();
  await page.waitForFunction(()=>document.getElementById('asset-library-list').textContent.includes('model.safetensors'));
  await record.getByRole('button',{name:'用于评测',exact:true}).click();
  assert.equal(await page.locator('#weight-openvla-libero_spatial').inputValue(),asset.id);
  await page.goto(base+'/#assets');
  await page.locator('#asset-filter').selectOption('all');
  await page.locator('#asset-search').fill('');
  await page.waitForFunction(()=>document.getElementById('asset-library-list').textContent.includes('待适配'));
  for(const theme of ['light','dark'])for(const width of [390,1600]){
   await page.emulateMedia({colorScheme:theme});await page.setViewportSize({width,height:1100});
   assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`${theme} ${width} 不应横向溢出`);
   await page.screenshot({path:path.join(out,`uploads-${theme}-${width}.png`),fullPage:true});
  }
  assert.deepEqual(errors,[]);console.log('PASS: 真实文件上传、暂停续传、自动带入评测配置、文件筛选与清单、预览与提交参数、量化代码待适配、浅深主题与手机布局。');console.log('截图：'+out);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
