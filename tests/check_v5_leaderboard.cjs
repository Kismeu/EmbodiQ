/* EmbodiQ v7 desktop, tablet and phone regression. Never writes to results/.
 * PLAYWRIGHT_CHANNEL=chrome node tests/check_v5_leaderboard.cjs
 */
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const root = path.resolve(__dirname, '..');
const url = pathToFileURL(path.join(root,'demo/index.html')).href;
const out = process.env.EMBODIQ_SCREENSHOTS || fs.mkdtempSync(path.join(os.tmpdir(),'embodiq-v7-ui-'));
const ids = ['libero','libero_plus','robodojo','robolab120','simpler','calvin','robotwin2','robocasa','maniskill3','rlbench'];
const methods = ['fp16','smoothquant','fp8','rtn_mixed','quantvla','qvla','eaqvla','quarot','awq','nf4','hqq','rtn','gptq'];
const sizes = [{width:1440,height:900},{width:680,height:1024},{width:390,height:844}];
const backgrounds = {
  blueprint:'rgb(244, 246, 249)', industrial:'rgb(235, 236, 238)', acid:'rgb(15, 15, 15)',
  pixel:'rgb(6, 7, 10)', brutal:'rgb(255, 253, 245)', sketch:'rgb(253, 251, 247)',
};
const themes = Object.keys(backgrounds);
const darkCards = {pixel:'rgb(13, 16, 23)',acid:'rgb(24, 24, 24)'};
const cardColor = theme => darkCards[theme] || 'rgb(255, 255, 255)';

function checkDemoAssets() {
  const asset = (directory,file) => fs.readFileSync(path.join(root,directory,file),'utf8');
  const live = file => asset('src/embodiq/web/static',file);
  const demo = file => asset('demo',file);
  for (const file of ['app.js','style.css']) assert.ok(live(file) === demo(file),file+' out of sync');
  const html = demo('index.html');
  assert.deepEqual([...html.matchAll(/\.\/(.+?\.(?:css|js)\?v=\d+)"/g)].map(m=>m[1]),
    ['style.css?v=78','three.min.js?v=78','demo-data.js?v=78','demo.js?v=78','app.js?v=78']);
  assert.equal(html.replace(/  <script defer src="\.\/demo(?:-data)?\.js\?v=78"><\/script>\n/g,''),live('index.html'));
}

async function noOverflow(page) {
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'page overflows');
  assert.equal(await page.locator('#notice:visible').count(),0);
  assert.equal(await page.locator('[style],[onclick]').count(),0);
}

// Check the text colors the browser actually paints, including inherited SVG fills.
async function checkContrast(page) {
  const failures = await page.evaluate(() => {
    const ctx = document.createElement('canvas').getContext('2d',{willReadFrequently:true});
    const luminance = () => {
      const [r,g,b] = Array.from(ctx.getImageData(0,0,1,1).data, v =>
        v <= 10 ? v / 3294.6 : ((v/255 + .055)/1.055)**2.4);
      return .2126*r + .7152*g + .0722*b;
    };
    const paint = color => { ctx.fillStyle = color; ctx.fillRect(0,0,1,1); };
    const errors = [];
    const targets = document.querySelectorAll('.topnav a, #theme-select, .primary-btn, .stat, .stat b, .hero-hl, .hero-copy p, ' +
      '.hero-prompt, .method-card small, .ctx-tab, .seg-group .active, .plot-val, .plot-lab, .tip-loss, .tip-sr, .pareto-item text, ' +
      '#scores th, .gate-badge, .loss-rate, .gpu-pop-top, .gpu-pop-row small, .batch-methods span, .batch-name small, ' +
      '.kpi-label, .turn-card dt, .recording-link, .field-hint, .muted-txt');
    for (const el of targets) {
      if (!el.getClientRects().length || el.matches(':disabled')) continue;
      const css = getComputedStyle(el), layers = [];
      for (let parent = el; parent; parent = parent.parentElement) {
        const bg = getComputedStyle(parent).backgroundColor;
        layers.push(bg);
        if (bg.startsWith('rgb(')) break;
      }
      layers.reverse().forEach(paint);
      const bg = luminance();
      paint(el instanceof SVGElement ? css.fill : css.color);
      const fg = luminance(), ratio = (Math.max(fg,bg)+.05) / (Math.min(fg,bg)+.05);
      const large = parseFloat(css.fontSize) >= (+css.fontWeight >= 700 ? 18.67 : 24);
      const min = document.documentElement.dataset.theme === 'acid' && el.matches('.primary-btn,.ctx-tab.active') ? 7 : large ? 3 : 4.5;
      if (ratio < min) errors.push([el.id || el.getAttribute('class'),el.textContent.trim().slice(0,20),ratio]);
    }
    return errors;
  });
  assert.deepEqual(failures,[]);
}

async function checkThemeLayout(page, theme) {
  const width = page.viewportSize().width;
  const chips = await page.locator('.select-chip select').evaluateAll(nodes => nodes.map(el => ({
    id:el.id, backgroundImage:getComputedStyle(el).backgroundImage, appearance:getComputedStyle(el).appearance,
  })));
  assert.ok(chips.length >= 3);
  for (const chip of chips) {
    assert.equal(chip.backgroundImage,'none',chip.id+' has a background arrow');
    assert.equal(chip.appearance,'none',chip.id+' has a native arrow');
  }
  const offset = await page.locator('#model-filter').evaluate(el => {
    const centerY = node => { const r = node.getBoundingClientRect(); return r.top + r.height/2; };
    const spanCenterY = centerY(el.querySelector('span'));
    const selectCenterY = centerY(el.querySelector('#model-select'));
    return Math.abs(spanCenterY - selectCenterY);
  });
  assert.ok(offset <= 1.5,`${theme} at ${width}px has a ${offset}px model selector offset`);
  const state = await page.evaluate(() => {
    const root = document.documentElement;
    const controls = [...document.querySelectorAll('.brand,.topnav,.theme-picker,#gpu-pill,#open-create-btn')]
      .filter(el => el.offsetWidth).map(el => el.getBoundingClientRect());
    const overlaps = controls.some((a,i) => controls.slice(i+1).some(b =>
      Math.min(a.right,b.right)>Math.max(a.left,b.left) && Math.min(a.bottom,b.bottom)>Math.max(a.top,b.top)));
    const ctx = document.createElement('canvas').getContext('2d');
    const carets = [...document.querySelectorAll('select')].filter(el => {
      const css = getComputedStyle(el), wrapper = el.parentElement;
      const arrow = getComputedStyle(wrapper,'::after');
      if (!wrapper.matches('.select-chip')) return css.appearance === 'none' || css.backgroundImage !== 'none';
      if (el.clientWidth) {
        ctx.font = css.fontWeight+' '+css.fontSize+' '+css.fontFamily;
        const usable = el.clientWidth-parseFloat(css.paddingLeft)-parseFloat(css.paddingRight);
        if (el.getBoundingClientRect().right > wrapper.getBoundingClientRect().right+1 ||
          ctx.measureText(el.selectedOptions[0].text).width > usable+2) return true;
      }
      return parseFloat(css.paddingRight)<20 ||
        arrow.content !== '""' || !parseFloat(arrow.borderBottomWidth) || !parseFloat(arrow.borderRightWidth);
    }).map(el => el.id);
    return {
      theme:root.dataset.theme, value:document.getElementById('theme-select').value,
      saved:localStorage.getItem('embodiq_theme'), scheme:getComputedStyle(root).colorScheme,
      background:getComputedStyle(document.body).backgroundColor,
      gap:getComputedStyle(document.querySelector('.hero')).paddingBottom,
      surface:getComputedStyle(document.querySelector('.board-card')).backgroundColor,
      overflow:root.scrollWidth>innerWidth || controls.some(r => r.left<0 || r.right>innerWidth),
      overlaps,carets,
    };
  });
  assert.deepEqual(state, {
    theme, value:theme, saved:theme, scheme:theme in darkCards?'dark':'light',
    background:backgrounds[theme],gap:width<=720?'36px':'48px',
    surface:cardColor(theme),overflow:false,overlaps:false,carets:[],
  },`${theme} layout at ${width}px: ${JSON.stringify(state)}`);
}

async function checkThemes(page) {
  const picker = page.getByRole('combobox',{name:'视觉主题'});
  assert.ok(await picker.isVisible());
  assert.equal(await picker.inputValue(),'blueprint');
  assert.deepEqual(await picker.locator('option').evaluateAll(options => options.map(o => o.value)),themes);
  for (const theme of themes) {
    await picker.selectOption(theme);
    await checkThemeLayout(page,theme);
    await page.reload();
    await page.waitForSelector('#scores .clickable-row');
    await checkThemeLayout(page,theme);
    await chartGeometry(page);
    await checkContrast(page);
    assert.equal(await page.locator('#ptq-hatch').getAttribute('patternTransform'),'rotate(45)');
    assert.match(await page.locator('.sq.precision-ptq').evaluate(el => getComputedStyle(el).backgroundImage),/repeating-linear-gradient/);
    assert.deepEqual(await page.locator('.overview-plot .precision-native').evaluateAll(nodes =>
      nodes.map(el => el.getAttribute('aria-label').split(' · ')[1])),['RTN-Mixed','QuantVLA','QVLA','EaqVLA']);
    if (theme === 'sketch') {
      const readable = await page.evaluate(() => ['.stat b','#scores .loss-rate','.plot-val','.pareto-chart .ax'].every(sel => {
        const style = getComputedStyle(document.querySelector(sel));
        return style.fontFamily.includes('monospace') && style.fontVariantNumeric.includes('tabular-nums');
      }));
      assert.ok(readable);
    }
    await page.screenshot({caret:'initial',path:path.join(out,`cover-${theme}-${page.viewportSize().width}.png`)});
  }
  await picker.selectOption('blueprint');
}

async function checkThemeDetails(page) {
  for (const [link, surface] of [
    [null, '#upload'],
    ['#open-create-btn', '#create'],
    ['#close-create', '#assets .agent-box'],
    ['.topnav [href="#runs"]', '#runs-root .surface-card'],
    ['#runs-root a[href^="#method?report=closed_loop_vla_adapter_long_n100_v1"]', '#method .matrix-card'],
    ['.ep-sq.has-vid', '#replay .media-stage'],
  ]) {
    if (link) await page.locator(link).first().click();
    const card = page.locator(surface).first();
    await card.waitFor();
    for (const theme of themes) {
      await page.selectOption('#theme-select',theme);
      assert.equal(await card.evaluate(el => getComputedStyle(el).backgroundColor),cardColor(theme),surface);
      await noOverflow(page);
      await checkContrast(page);
    }
  }
}

async function checkVerdicts(page) {
  const badge = id => page.locator(`#scores [data-row="libero:VLA-Adapter:${id}"] .gate-badge`);
  assert.equal(await badge('eaqvla').innerText(),'通过');
  assert.match(await badge('eaqvla').getAttribute('title'),/2\/95.*≤ 5% 上限（95% 单侧上界 6.5%）/);
  assert.deepEqual(await page.evaluate(() => [
    evaluateGate({paired:{n10:0,n11:0}},.05).label,
    evaluateGate({paired:{n10:null,n11:5}},.05).label,
    evaluateGate({paired:{n10:1,n11:19}},.05).label,
    evaluateGate({paired:{n10:100,n11:1899}},.05).label,
    evaluateGate({paired:null},.05).label,
    evaluateGate({paired:{n10:0,n11:20},provenance:{validation_status:'INVALID'}},.05).label,
  ]),['基线 0 胜局','基线 0 胜局','通过','退化超 5%','未配对','未配对']);
  for (const limit of [5,2,10,5]) {
    await page.click(`#gate-pills [data-limit="${limit/100}"]`);
    const text = `退化超 ${limit}%`;
    assert.equal(await badge('nf4').innerText(),text);
    assert.equal(await badge('rtn_mixed').innerText(),limit === 2 ? text : '通过');
    assert.match(await badge('nf4').getAttribute('title'),/14\/95.*95% 单侧上界/);
    assert.deepEqual(await page.locator('#pareto-svg-host .decision').allTextContents(),['FP16',`通过 (≤${limit}%)`,text]);
    assert.equal(await page.locator('#scores .gate-badge.insufficient').count(),0);
  }
}

async function checkOverviewTooltip(page, mixed, rate, width) {
  const tip = page.getByRole('tooltip',{includeHidden:true});
  const group = mixed.locator('.plot-loss-group');
  const hit = group.locator('.plot-loss-hit');
  assert.equal(await hit.getAttribute('stroke-width'),'14');
  await group.hover();
  assert.ok(await tip.isVisible());
  assert.equal(await tip.locator('strong').innerText(),'VLA-Adapter · RTN-Mixed');
  assert.equal(await tip.locator('.tip-loss').innerText(),`退化率 ${rate}（退化 42 / 1952 局）`);
  assert.match(await tip.locator('.tip-sr').innerText(),/全 40 任务均值.*1943\/2000 局/);
  assert.equal(await group.locator('.plot-loss').evaluate(line => parseFloat(getComputedStyle(line).strokeWidth)),3.2);
  assert.equal(await tip.evaluate(el=>getComputedStyle(el).pointerEvents),'none');
  await page.screenshot({path:path.join(out,`tooltip-${width}.png`),caret:'initial'});
  const columns = page.locator('.overview-col');
  for (const col of [columns.first(), columns.last()]) {
    await col.locator('.plot-bar').hover();
    assert.ok(await tip.isVisible());
    const box = await tip.boundingBox(), host = await page.locator('#board-overview-chart').boundingBox();
    assert.ok(box.x>=host.x && box.x+box.width<=host.x+host.width);
    assert.equal(await tip.locator('.tip-loss').count(),await col.locator('.plot-loss').count());
  }
  await page.mouse.move(0,0);
  assert.ok(await tip.isHidden());
  await mixed.focus();
  assert.ok(await tip.isVisible());
  await mixed.blur();
  assert.ok(await tip.isHidden());
  await mixed.focus();
}

async function chartGeometry(page) {
  const collisions = await page.locator('.overview-plot').evaluateAll(plots => {
    const errors = [];
    for (const plot of plots) {
      const bounds = plot.getBoundingClientRect();
      const card = getComputedStyle(plot.closest('.board-card')).backgroundColor;
      const reference = plot.querySelector('.plot-ref')?.getBoundingClientRect();
      for (const bar of plot.querySelectorAll('.plot-bar')) {
        const link = bar.parentElement, label = link.querySelector('.plot-val');
        const r = label.getBoundingClientRect(), css = getComputedStyle(label);
        if (reference && reference.top >= r.top-1 && reference.top <= r.bottom+1) errors.push(label.textContent+' hits FP16');
        if (css.stroke !== card || parseFloat(css.strokeWidth) < 4 || !css.paintOrder.startsWith('stroke'))
          errors.push('missing label halo');
        const halo = link.querySelector('.plot-loss-halo');
        if (halo && getComputedStyle(halo).stroke !== card) errors.push('wrong marker halo');
        if (getComputedStyle(bar).fill.includes('ptq-hatch') !== link.classList.contains('precision-ptq'))
          errors.push('incorrect hatch for '+link.getAttribute('aria-label'));
      }
      const texts = [...plot.querySelectorAll('text')].map(el => [el.textContent,el.getBoundingClientRect()]);
      for (const [i,[label,r]] of texts.entries()) {
        if (r.left < bounds.left-1 || r.right > bounds.right+1 || r.top < bounds.top-1 || r.bottom > bounds.bottom+1)
          errors.push(label+' clipped');
        for (const [other,s] of texts.slice(i+1)) {
          if (Math.min(r.right,s.right) > Math.max(r.left,s.left) && Math.min(r.bottom,s.bottom) > Math.max(r.top,s.top))
            errors.push(label+' overlaps '+other);
        }
      }
    }
    return errors;
  });
  assert.deepEqual(collisions,[]);
  assert.equal(await page.locator('.overview-plots').evaluate(el => el.scrollWidth <= el.clientWidth),true);
}

async function checkPareto(page) {
  for (const axis of ['peak_vram','weights','kernel_p95','query_p50']) {
    await page.locator(`[data-axis="${axis}"]`).click();
    const points = await page.locator('.pareto-item').evaluateAll(items => items.map(el => {
      const dot = el.querySelector('circle').getBoundingClientRect();
      return {x:dot.x+dot.width/2, y:dot.y+dot.height/2, label:el.querySelector('.lab').getBoundingClientRect().y,
        segments:el.querySelector('.leader').points.length-1};
    }));
    assert.ok(points.length > 1);
    for (const [i,a] of points.entries()) {
      assert.equal(a.segments,2);
      for (const b of points.slice(i+1)) {
        assert.ok(b.label-a.label>=22 && Math.hypot(a.x-b.x,a.y-b.y)>=8,axis);
      }
    }
  }
  const item = page.locator('.pareto-item').first();
  const stroke = () => item.locator('.leader').evaluate(line => getComputedStyle(line).stroke);
  await item.locator('circle').evaluate(el => el.scrollIntoView({block:'center',inline:'center',behavior:'instant'}));
  await page.mouse.move(0,0);
  const before = await stroke();
  await item.locator('circle').hover();
  await page.waitForFunction(([el,initial]) =>
    el.matches(':hover') && getComputedStyle(el.querySelector('.leader')).stroke !== initial,
    [await item.elementHandle(),before]);
}

async function checkReplaySwitch(page, mani, plus, hold) {
  const report = id => page.locator(`.replay-reports a[href*="${id}"]`);
  const apiUrl = id => 'http://embodiq.test/api/reports/' + id;
  const ready = async id => {
    await page.waitForSelector(`#vid-a[src*="/${id}/"]`);
    const active = page.locator('.replay-reports a.active[aria-current="page"]');
    assert.ok((await active.getAttribute('href')).includes(id));
    assert.ok((await page.innerText('#replay h1')).startsWith(await active.innerText()));
    assert.ok((await page.getAttribute('#vid-b','src')).includes('/'+id+'/'));
  };
  await report(mani).click();
  await ready(mani);
  const videos = await page.locator('#video-pair video').elementHandles();
  await page.click('#sync-play');
  await page.waitForFunction(() => [...document.querySelectorAll('#video-pair video')].every(v => !v.paused && v.readyState >= 2));
  await report(plus).hover();
  const fill = link => link.evaluate(el => getComputedStyle(el).backgroundColor);
  assert.notEqual(await fill(report(plus)),await fill(report(mani)));

  // Fail the first fetch and hold the single retry while checking the old media.
  const release = hold(plus);
  let requests = 0;
  const retry = page.waitForRequest(r => r.url() === apiUrl(plus) && ++requests === 2);
  await page.route(apiUrl(plus),r => r.abort('aborted'),{times:1});
  await report(plus).click();
  await retry;
  for (const video of videos) assert.ok(await video.evaluate(v => v.paused && !v.hasAttribute('src')));
  assert.equal(await page.locator('#replay h1, #video-pair, .replay-reports .active').count(),0);
  release();
  await ready(plus);

  // A real HTTP error stays visible until the user retries.
  await page.evaluate(id => reportCache.delete(id),mani);
  await page.route(apiUrl(mani),r => r.fulfill({status:503,json:{error:'offline'}}),{times:1});
  await report(mani).click();
  const alert = page.locator('#replay-root [role="alert"]');
  assert.match(await alert.innerText(),/offline/);
  assert.equal(await page.locator('#replay h1, #video-pair, .replay-reports .active').count(),0);
  await alert.getByRole('button',{name:'重新加载'}).click();
  await ready(mani);

  // A superseded request must never retry or replace the latest selection.
  await page.evaluate(id => reportCache.delete(id),plus);
  const finish = hold(plus);
  let stale = 0;
  const count = request => { if (request.url() === apiUrl(plus)) stale++; };
  page.on('request',count);
  const pending = page.waitForRequest(apiUrl(plus));
  const cancelled = page.waitForEvent('requestfailed',r => r.url() === apiUrl(plus));
  await report(plus).click();
  await pending;
  await report(mani).click();
  await ready(mani);
  finish();
  await cancelled;
  page.off('request',count);
  assert.equal(stale,1);
  await ready(mani);
}

// Exercise the served build without a live workbench. Hold files individually so
// progress and canvas preservation can be asserted without fixed-duration sleeps.
async function checkLoading(page) {
  const data = JSON.parse(fs.readFileSync(path.join(root,'demo/demo-data.js'),'utf8')
    .replace('window.EMBODIQ_DEMO = ','').replace(/;\s*$/,''));
  // Exercise a video-only pair without publishing any synthetic recordings.
  const featured = 'closed_loop_vla_adapter_long_n100_v1', rid = 'closed_loop_pi05_long_n40_v1';
  const [sample, other] = data.report_details[rid].episodes_manifest;
  const mani = 'closed_loop_openvla7b_maniskill3_n40_v1', plus = 'closed_loop_vla_adapter_liberoplus_v1';
  const source = data.report_details[rid];
  data.report_details[mani] = {...source,report_id:mani,entries:source.entries.map(e =>
    ({...e,report_id:mani,model:'OpenVLA-7B',benchmark:'ManiSkill3'}))};
  const tracks = data.video_replays['task3_ep006.json'].methods;
  const recordings = [rid,mani,plus].map(id => {
    const rep = data.report_details[id], {model,benchmark} = rep.entries[0];
    const ep = id === plus ? rep.episodes_manifest.find(e => e.task_id === 1242) : sample;
    const item = {...ep,file:'task0_ep000.json',scene:null,quant_method:'nf4'};
    const manifest = {report_id:id,model,benchmark,default_sample:item.sample_id,
      quant_method:'nf4',episodes:[item],has_3d:false};
    const doc = {...item,report_id:id,scene_json:null,cameras_caption:'Camera test',
      methods:{fp16:{...tracks.fp16,video:`/replays/${id}/videos/fp16.mp4`},
        nf4:{...tracks.rtn_uniform,label:'NF4',video:`/replays/${id}/videos/nf4.mp4`}}};
    return {manifest,doc};
  });
  data.replays = {replays:[{report_id:featured,model:'VLA-Adapter',benchmark:'LIBERO-Long',
    default_sample:'libero_10:t3:e6',quant_method:'rtn_uniform',has_3d:true},...recordings.map(r => r.manifest)]};
  const sampleGpu = (used,util) => ({status:'ok',utilization_pct:util,
    memory:{used_gib:used,total_gib:80,free_gib:80-used}});
  let samples = [sampleGpu(28.5,92),sampleGpu(34,96)];
  const job = {
    status:'running',methods:['fp16','fp8','rtn','quarot','eaqvla','qvla','quantvla','smoothquant','hqq','nf4'],
    completed_methods:['fp16'],current_method:'fp8',tasks_g0:'0,1',tasks_g1:'2,3',
    trials:6,report_json:rid+'.json',progress:{method:'fp8',tasks_done:1,tasks_total:4,
      episodes_done:9,episodes_total:24,partial_tasks:{OpenDrawer:3}},
  };
  const jobs = [{...job,title:'π0.5 · RoboCasa',tasks_g0:'CloseFridge,OpenDrawer',tasks_g1:''},
    {...job,title:'SpatialVLA · SIMPLER',workers:[{gpu:1,pid:12345}],completed_methods:['fp16','fp8'],
      current_method:'rtn',progress:{...job.progress,method:'rtn',partial_tasks:{}}}];
  data.batch = {status:'running',supervisor_alive:true,jobs};
  let indexRequests = 0;
  const files = new Map();
  function hold(file) {
    let release;
    files.set(file,new Promise(resolve => { release = resolve; }));
    return release;
  }
  const board = hold('leaderboard'), mesh = hold('scene_task3.bin'), pose = hold('task3_ep006.json');
  await page.route('http://embodiq.test/**',async route => {
    const {pathname,searchParams} = new URL(route.request().url());
    const file = path.basename(pathname);
    await files.get(file);
    if (pathname.startsWith('/api/')) {
      if (file === 'replays') indexRequests++;
      if (file === 'gpus') return route.fulfill({json:{gpus:[0,1]}});
      if (file === 'gpu-memory') return route.fulfill({json:samples[Number(searchParams.get('gpu'))]});
      const json = data[file] || data.report_details[file];
      return route.fulfill({json});
    }
    if (pathname.startsWith('/replays/')) {
      const {manifest,doc} = recordings.find(r => r.manifest.report_id === pathname.split('/')[2]);
      if (file === 'manifest.json') return route.fulfill({json:manifest});
      if (file === doc.file) return route.fulfill({json:doc});
      const track = file === 'fp16.mp4' ? tracks.fp16 : tracks.rtn_uniform;
      return route.fulfill({path:path.join(root,'demo',track.video)});
    }
    const target = pathname === '/' ? 'src/embodiq/web/static/index.html' :
      pathname.startsWith('/videos/') ? 'demo'+pathname : 'src/embodiq/web/static'+pathname;
    return route.fulfill({path:path.join(root,target)});
  });
  await page.goto('http://embodiq.test/#leaderboard');
  await page.waitForSelector('#board-loading .lattice-loader');
  assert.equal(await page.locator('#board-loading .lattice-trace').first().evaluate(el => getComputedStyle(el).animationName),'none');
  board();
  await page.waitForSelector('#hero-3d-stage progress[value="25"]');
  assert.equal(await page.locator('#board-loading .lattice-loader').count(),0);
  mesh();
  await page.waitForSelector('#hero-3d-stage progress[value="75"]');
  pose();
  const canvas = await page.waitForSelector('#hero-3d-stage canvas');
  await page.waitForSelector('#gpu-pill:has-text("94%")');
  assert.match(await page.innerText('#gpu-pill'),/2\/2 卡运行中 · 94%/);
  await page.click('#gpu-pill');
  const panel = page.locator('#gpu-popover');
  assert.match(await panel.innerText(),/利用率 92%[\s\S]*28.5 \/ 80 GiB[\s\S]*利用率 96%/);
  await checkContrast(page);
  await page.keyboard.press('Escape');
  assert.ok(await panel.isHidden());
  await page.click('#hero-cam-pills [data-cam="front"]');
  await page.locator('#hero-3d-scrub').press('ArrowRight');
  for (const viewport of sizes) {
    await page.setViewportSize(viewport);
    for (const theme of themes) {
      await page.selectOption('#theme-select',theme);
      await checkThemeLayout(page,theme);
      assert.equal(await page.evaluate(() => '#' + viewer.scene.background.getHexString().toUpperCase()),
        await page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue('--scene-bg').trim()));
      assert.equal(await page.inputValue('#hero-3d-scrub'),'1');
      assert.ok(await canvas.isVisible());
      assert.equal(await page.locator('#hero-cam-pills .active').getAttribute('data-cam'),'front');
      await chartGeometry(page);
      if (['industrial','acid','pixel','brutal'].includes(theme))
        await page.screenshot({caret:'initial',path:path.join(out,`live-${theme}-${viewport.width}.png`)});
    }
  }
  await page.setViewportSize(sizes[0]);
  await page.selectOption('#theme-select','blueprint');
  for (const [stage,selector,file] of [
    ['hero','#hero-sample-pills [data-sample*="t0:"]','task0_ep004.json'],
    ['replay','#replay .recording-link[href*="t9%3Ae4"]','task9_ep004.json']
  ]) {
    if (stage === 'replay') {
      await page.click('#hero-open-replay');
      await page.waitForSelector('#replay-3d-stage canvas');
    }
    const release = hold(file);
    await page.click(selector);
    const host = page.locator(`#${stage}-3d-stage`);
    await host.locator('progress[value="75"]').waitFor();
    assert.ok(await canvas.isVisible());
    release();
    await host.locator('progress').waitFor({state:'detached'});
    assert.ok(await host.locator('canvas').evaluate((el,old) => el === old,canvas));
  }
  await page.click(`.replay-reports a[href*="${rid}"]`);
  await page.waitForSelector('.video-only video');
  assert.equal(await page.locator('#replay-media-mode, #replay-3d-pane:visible, #replay-root progress').count(),0);
  assert.ok((await page.locator('.media-head').innerText()).includes('实测闭环相机录像'));
  assert.ok((await page.locator('#video-pair').innerText()).includes('Camera test'));
  assert.equal(await page.locator('#vid-b').getAttribute('src'),recordings[0].doc.methods.nf4.video);
  await page.waitForFunction(() => [...document.querySelectorAll('#video-pair video')].every(v => v.readyState >= 2));
  await page.click('#rollout-method-pills [data-track="nf4"]');
  await page.click('#rollout-list [data-turn="2"] button');
  assert.equal(await page.inputValue('#sync-scrub'),'8');
  assert.equal(await page.locator('.turn-card.active').getAttribute('data-turn'),'2');
  await page.click('#sync-step-back');
  assert.equal(await page.locator('.turn-card.active').getAttribute('data-turn'),'1');
  await page.click('#sync-step-fwd');
  for (const rate of [.5,1,2]) {
    await page.click(`#sync-rate [data-rate="${rate}"]`);
    assert.deepEqual(await page.locator('#video-pair video').evaluateAll(vs => vs.map(v => v.playbackRate)),[rate,rate]);
  }
  await page.click('#sync-play');
  await page.waitForFunction(() => +document.querySelector('#sync-scrub').value > 10);
  await page.click('#sync-play');
  await page.locator('#sync-scrub').press('End');
  assert.equal(await page.locator('.turn-card.active').getAttribute('data-turn'),'65');
  await page.selectOption('#episode-select',other.sample_id);
  await page.waitForSelector('.outcome-pane');
  assert.equal(await page.locator('.replay-reports a').count(),data.replays.replays.length);
  await page.click('.replay-samples a');
  await page.waitForSelector('.video-only video');
  await checkReplaySwitch(page,mani,plus,hold);
  await page.click(`.replay-reports a[href*="${featured}"]`);
  await page.waitForSelector('#replay-3d-stage canvas');
  assert.equal(indexRequests,1);

  // Distinguish reservations from actual compute and memory pressure.
  samples = [sampleGpu(0,0),sampleGpu(0,0)];
  await page.click('.topnav [href="#runs"]');
  await page.waitForSelector('#gpu-pill:has-text("0%")');
  assert.equal(await page.innerText('#gpu-pill'),'2/2 卡运行中 · 0%');
  assert.match(await page.innerText('#batch-status'),/2 项并行/);
  assert.deepEqual(await page.locator('.batch-job[data-state="running"] .current').allTextContents(),['FP8','RTN']);
  const rows = await page.locator('#batch-jobs .batch-name').allTextContents();
  assert.match(rows[0],/GPU 0/);
  assert.match(rows[1],/GPU 1/);
  assert.ok(!rows[1].includes('12345'));
  await page.click('#gpu-pill');
  for (const viewport of sizes) {
    await page.setViewportSize(viewport);
    for (const theme of themes) {
      await page.selectOption('#theme-select',theme);
      await checkContrast(page);
      const {x,width} = await panel.boundingBox();
      assert.ok(x >= 0 && x+width <= viewport.width);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      if (theme === 'pixel') {
        assert.equal(await page.locator('.batch-methods .current').first().evaluate(el => getComputedStyle(el).backgroundColor),
          'rgb(18, 45, 66)');
        await page.screenshot({caret:'initial',path:path.join(out,`runs-${viewport.width}.png`)});
      }
    }
  }
  await page.setViewportSize(sizes[0]);
  // Six active processes share two cards. The queue order stays intact on the server.
  const parallel = ['SmolVLA','SpatialVLA','MolmoAct2'].map((title,i) =>
    ({...job,title,workers:[0,1].map(gpu => ({gpu,pid:2000+2*i+gpu}))}));
  data.batch.jobs = [{...job,title:'Waiting',status:'idle',current_method:null},...parallel];
  await page.evaluate(() => refreshBatch());
  assert.match(await page.innerText('#batch-status'),/3 项并行/);
  assert.deepEqual(await page.locator('#batch-jobs .batch-name strong').allTextContents(),
    ['SmolVLA ↗','SpatialVLA ↗','MolmoAct2 ↗','Waiting ↗']);
  await page.waitForSelector('#gpu-pill:has-text("2/2 卡运行中 · 0%")');
  data.batch.jobs = [{...jobs[0],status:'paused'},jobs[1]];
  await page.evaluate(() => refreshTopGpuStatus());
  assert.equal(await page.innerText('#gpu-pill'),'1/2 卡运行中 · 0%');
  data.batch.jobs[1].workers = [];
  await page.evaluate(() => refreshTopGpuStatus());
  assert.equal(await page.innerText('#gpu-pill'),'2 卡空闲');
  data.batch = {status:'idle',supervisor_alive:false,jobs:[]};
  for (const [readings,expected] of [
    [[sampleGpu(2,0),sampleGpu(0,10)],'2/2 卡运行中 · 5%'],
    [[sampleGpu(1.99,9),sampleGpu(0,40)],'1/2 卡运行中 · 40%'],
    [[sampleGpu(1.99,9),sampleGpu(0,0)],'2 卡空闲'],
    [[{status:'unavailable'},sampleGpu(0,0)],'1/2 卡未读取'],
  ]) {
    samples = readings;
    await page.evaluate(() => refreshTopGpuStatus());
    assert.equal(await page.innerText('#gpu-pill'),expected);
  }
}

async function check(page, viewport) {
  const {width} = viewport, errors = [];
  const click = selector => page.locator(selector).click();
  const shot = async name => {
    await page.locator('#context-tabs').evaluate(el => window.scrollTo({behavior:'instant',
      top:el.getBoundingClientRect().top+scrollY-document.querySelector('.topbar').offsetHeight-12}));
    await page.screenshot({caret:'initial',path:path.join(out,`${name}-${width}.png`)});
  };
  page.on('pageerror',e => errors.push(e.message));
  page.on('console',m => { if (m.type()==='error') errors.push(m.text()); });
  page.setDefaultTimeout(10000);
  await page.goto(url+'#leaderboard');
  await page.waitForSelector('#scores .clickable-row');
  await checkThemes(page);
  const catalog = await page.evaluate(() => window.EMBODIQ_DEMO.leaderboard.suite_catalog);
  assert.deepEqual(catalog.tabs.map(t => t.id),ids);
  const populated = catalog.tabs.filter(t => t.rows.length), open = catalog.tabs.filter(t => !t.rows.length);
  assert.deepEqual(await page.locator('#context-tabs [data-bench]').evaluateAll(bs => bs.map(b => b.dataset.bench)),
    populated.map(t => t.id));
  assert.equal(await page.locator('[data-bench="libero"] small').textContent(),'40 任务');
  assert.match(await page.locator('[data-bench="libero"]').getAttribute('title'),/40 任务 × 50 种初态 = 2,000 局.*累计同初态配对记录/);
  assert.match(await page.locator('#scores .baseline-row td:nth-child(5)').first().getAttribute('title'),/40 任务 × 50 种初态 = 2,000 局/);
  assert.ok((await page.locator('.overview-head').innerText()).includes('* 仅测 Long (10 任务)'));
  assert.deepEqual(await page.locator('#open-benchmarks option:enabled').evaluateAll(opts => opts.map(o => o.value)),
    open.map(t => t.id));
  const measured = new Set(populated.flatMap(t => t.rows.filter(r => !r.is_baseline).map(r => r.canonical_id)));
  assert.deepEqual(await page.locator('#scale b').allTextContents(),
    [catalog.summary.n_models,populated.length,measured.size,catalog.summary.total_paired_episodes].map(n => n.toLocaleString('en-US')));
  assert.equal(await page.locator('.hero').evaluate(el => getComputedStyle(el).paddingBottom),width <= 720 ? '36px' : '48px');
  await click('#hero-toggle');
  assert.ok(await page.locator('#hero-body').isHidden());
  assert.equal(await page.locator('.toolbar').count(),1);
  if (width >= 680) assert.ok(await page.locator('.toolbar').evaluate(el => el.clientHeight < 60));
  const models = [...new Set(catalog.tabs[0].rows.map(r => r.model))];
  const dots = page.locator('.overview-pager [aria-current]');
  assert.equal(await page.locator('.overview-panel').count(),1);
  assert.equal(await page.locator('.overview-plots + .overview-pager').count(),1);
  assert.deepEqual(await dots.evaluateAll(bs => bs.map(b => b.title)),models);
  assert.equal(await page.locator('.plot-name').innerText(),models[0]);
  assert.equal(await page.locator('.plot-meta').count(),0);
  await checkVerdicts(page);
  assert.equal(await page.locator('.precision-fp16 .plot-loss').count(),0);
  const {n10,n11} = catalog.tabs[0].rows.find(r => r.model === models[0] && r.canonical_id === 'rtn_mixed').paired;
  const loss = n10 / (n10+n11);
  const rate = loss.toLocaleString('en-US',{style:'percent',minimumFractionDigits:1,maximumFractionDigits:1});
  const mixed = page.locator('.overview-plot a[aria-label*="RTN-Mixed"]');
  assert.ok((await mixed.getAttribute('aria-label')).includes(`退化率 ${rate} (${n10}/${n10+n11})`));
  assert.equal(await mixed.locator('title').count(),0);
  assert.equal(await mixed.locator('.plot-loss-halo + .plot-loss').count(),1);
  assert.equal(+(await mixed.locator('.plot-loss').getAttribute('y1')),92 - 74 * loss);
  await checkOverviewTooltip(page,mixed,rate,width);
  await mixed.press('ArrowRight');
  assert.ok(await page.locator('#overview-tooltip').isHidden());
  assert.equal(await page.locator('.plot-name').innerText(),models[1]);
  await click('.overview-pager [aria-label="上一页"]');
  const search = page.locator('#board-search');
  await search.fill('awQ');
  assert.equal(await page.locator('#scores .clickable-row').count(),3);
  assert.equal(await page.locator('.plot-ref').count(),1);
  assert.equal(await page.locator('.plot-bar').count(),1);
  assert.equal(await page.locator('.plot-loss').count(),1);
  await search.fill('FastWAM');
  assert.equal(await page.locator('.plot-name').innerText(),'FastWAM');
  await search.clear();
  await noOverflow(page);
  await chartGeometry(page);
  await shot('ranking');
  await checkPareto(page);
  const templates = [];
  for (const t of open) {
    await page.selectOption('#open-benchmarks',t.id);
    assert.equal(await page.locator('#open-benchmarks option:checked').innerText(),t.label);
    assert.equal(await page.locator('.board-card > .toolbar:visible, #board-overview-chart:visible, #analysis-model:visible').count(),0);
    assert.equal(await page.locator('#scores tbody tr').count(),0);
    assert.deepEqual(await page.locator('#scores th').evaluateAll(h => h.map(el => el.firstChild.nodeValue)),t.columns.map(c => c.label));
    assert.equal(await page.locator('.open-suites code').innerText(),t.template_hint);
    const pending = page.waitForEvent('download');
    await click('#board-onboarding [data-template]');
    const dl = await pending;
    assert.equal(dl.suggestedFilename(),`closed_loop_${t.id}_template.json`);
    const json = JSON.parse(fs.readFileSync(await dl.path(),'utf8'));
    assert.equal(json.benchmark,t.label);
    assert.equal(json.task_suite,t.template_hint.split(' / ')[0]);
    for (const g of Object.values(json.groups)) {
      assert.deepEqual(Object.keys(g.suite_scores),t.columns.map(c => c.key));
      assert.ok(Object.values(g.suite_scores).every(x => x === null));
    }
    templates.push({name:dl.suggestedFilename(),mimeType:'application/json',buffer:Buffer.from(JSON.stringify(json))});
    await noOverflow(page);
    if (t.id==='robodojo') await shot('open');
  }

  await click('[data-bench="libero"]');
  await click('#filter-btn');
  await click('[data-category="vla_native"]');
  await page.keyboard.press('Escape');
  const count = catalog.tabs[0].rows.filter(r => r.method_category==='vla_native').length;
  assert.equal(await page.locator('#scores .clickable-row').count(),count);
  assert.equal(await page.locator('#scores .vla-badge').count(),count);
  assert.match(page.url(),/category=vla_native/);
  const csvDownload = page.waitForEvent('download');
  await click('#export-csv');
  const csv = fs.readFileSync(await (await csvDownload).path(),'utf8');
  assert.ok(csv.includes('"RTN-Mixed"') && !csv.includes('RTN-MixedVLA'));
  await page.reload();
  await page.waitForSelector('[data-category="vla_native"].active',{state:'attached'});
  await click('[data-view="matrix"]');
  // Coverage includes unmeasured methods. Only measured four-suite means
  // can have navigable cells in the default matrix.
  assert.equal(await page.locator('#scores .vla-badge').count(),4);
  assert.equal(await page.locator('#scores .matrix-link').count(),
    catalog.tabs[0].rows.filter(r => r.method_category==='vla_native' && r.avg_sr != null).length);
  await click('#filter-btn');
  await click('#filter-reset');
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#scores tbody tr').count(),catalog.methods.length);
  for (const [metric,unit] of [['delta','pp'],['lost','%'],['peak_vram','GiB'],['kernel_p95','ms']]) {
    await click(`[data-metric="${metric}"]`);
    assert.ok((await page.locator('.matrix-link').first().innerText()).includes(unit));
    assert.ok(page.url().includes('metric='+metric));
    if (['delta','lost'].includes(metric)) assert.ok(await page.locator('#scores td.loss').count());
  }
  await click('[data-metric="sr"]');
  await click('[data-view="table"]');

  // Stress a full set of protocols in memory only. The published snapshot
  // must never gain a score from this fixture.
  await page.evaluate(methods => {
    const catalog = boardData.suite_catalog;
    const first = bench.rows.find(r => r.is_baseline);
    const other = bench.rows.find(r => !r.is_baseline);
    bench.rows = methods.map((id,i) => {
      const m = catalog.methods.find(x => x.id === id);
      return {...(i ? other : first), ...m, method_id:id,canonical_id:id,method_label:m.label,
        primary_sr: i===0 ? 1 : (i===12 ? 0 : 1-i/23), row_id:'synthetic-'+id};
    }).concat(bench.rows.filter(r => r.model!==first.model));
    for (let i=0;i<13;i++) {
      const model = 'Synthetic model '+i;
      catalog.models.push(model);
      bench.rows.push({...first,model,row_id:'synthetic-'+i});
    }
    renderBoard();
  },methods);
  assert.equal(await page.locator('.overview-plot').first().locator('.plot-lab').count(),13);
  await chartGeometry(page);
  await shot('all-methods');
  assert.equal(await dots.count(),models.length + 13);
  assert.equal(await dots.last().getAttribute('title'),'Synthetic model 12');
  await dots.last().click();
  assert.ok((await page.locator('.plot-name').allTextContents()).includes('Synthetic model 12'));
  await page.keyboard.press('ArrowLeft');
  assert.equal(await page.locator('.plot-name').innerText(),'Synthetic model 11');
  await dots.first().click();
  await click('[data-model="VLA-Adapter"]');
  assert.equal(await page.inputValue('#model-select'),'VLA-Adapter');
  await click('#filter-btn');
  for (const [category,n] of [['vla_native',4],['llm_ptq',6],['industrial',2]]) {
    await click(`[data-category="${category}"]`);
    assert.equal(await page.locator('#scores .clickable-row').count(),n);
    assert.equal(await page.locator('.plot-lab').count(),n);
    await chartGeometry(page);
  }
  await click('[data-bits="8"]');
  assert.equal(await page.locator('#filter-count').textContent(),'(2)');
  assert.equal(await page.locator('#scores .clickable-row').count(),0);
  await page.keyboard.press('Escape');
  await click('[data-clear]');
  assert.equal(await page.locator('#category-pills .active').getAttribute('data-category'),'');
  await click('#filter-btn');
  await click('[data-category="vla_native"]');
  await click('[data-bits="mixed"]');
  await page.keyboard.press('Escape');
  assert.ok((await page.locator('#scores').innerText()).includes('QVLA'));
  await noOverflow(page);
  await click('#open-create-btn');
  await page.waitForSelector('#methods input');
  for (const mid of methods) {
    const box = page.locator(`#methods input[value="${mid}"]`);
    if (mid === 'fp16') assert.ok(await box.isDisabled() && await box.isChecked());
    else {
      await box.check();
      assert.ok(await box.isChecked());
    }
  }
  assert.equal(await page.locator('#methods [data-method-group="vla_native"] input').count(),4);
  assert.ok(await page.locator('#create-submit').isDisabled());
  await click('#close-create');
  await click('.topnav [href="#assets"]');
  for (const file of templates) {
    await page.locator('#file').setInputFiles(file);
    await page.waitForSelector('#submission-preview tbody tr');
    assert.match(await page.locator('#upload-status').innerText(),/汇总计数一致/);
  }
  if (templates.length) {
    const bad = JSON.parse(templates[0].buffer.toString());
    const key = Object.keys(bad.groups.fp16.suite_scores)[0];
    bad.groups.fp16.suite_scores[key] = 120;
    await page.locator('#file').setInputFiles({...templates[0],buffer:Buffer.from(JSON.stringify(bad))});
    await page.waitForFunction(() => document.querySelector('#upload-status').innerText.includes('校验未通过'));
    assert.ok((await page.locator('#upload-status').innerText()).includes(key));
    assert.ok(await page.locator('#upload-submit').isDisabled());
  }
  await noOverflow(page);
  await checkThemeDetails(page);
  assert.deepEqual(errors,[]);
  console.log(`${width}px passed. Six themes, ${templates.length} templates, 13 methods, filters, contrast and chart geometry.`);
}

(async()=>{
  checkDemoAssets();
  const browser = await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL});
  try {
    for (const viewport of sizes) {
      const page = await browser.newPage({viewport,reducedMotion:'reduce'});
      await check(page,viewport);
      await page.close();
    }
    const replay = await browser.newPage({viewport:sizes[0],reducedMotion:'reduce'});
    await checkLoading(replay);
    await replay.close();
    console.log('Screenshots saved to '+out);
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
