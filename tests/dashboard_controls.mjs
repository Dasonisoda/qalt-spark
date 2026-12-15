// Node 22+ built-in WebSocket. Connect only to the temporary test Edge profile.
import assert from 'node:assert/strict';
import {writeFile,readFile} from 'node:fs/promises';
import {setTimeout as wait} from 'node:timers/promises';

const [profile, out, mode] = process.argv.slice(2);
const until = async (f, message, attempts=100) => {
  for (let i=0; i<attempts; i++) {
    if (await f()) return;
    await wait(100);
  }
  throw Error(message);
};
let port;
await until(async () => {
  try { port = (await readFile(profile+'/DevToolsActivePort','utf8')).split(/\s/)[0]; }
  catch { return false; }
  return Number(port)>0;
},'Edge did not start');
const tabs = await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
const tab = tabs.find(t => t.type==='page' && t.url.startsWith('http://127.0.0.1:8089/'));
assert(tab);
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{ ws.onopen=resolve; ws.onerror=reject; });
let seq=0;
const errors=[];
const pending = new Map();
ws.onmessage = ({data}) => {
  const {id,result,error,method,params}=JSON.parse(data);
  if(method==="Runtime.exceptionThrown") errors.push(params.exceptionDetails);
  if (pending.has(id)) {
    pending.get(id)(result,error);
    pending.delete(id);
  }
};
function call(method,params={}) {
  const id=++seq;
  return new Promise((resolve,reject)=>{
    pending.set(id,(r,e)=>e?reject(Error(JSON.stringify(e))):resolve(r));
    ws.send(JSON.stringify({id,method,params}));
  });
}
async function js(expression) {
  const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  assert(!r.exceptionDetails,JSON.stringify(r.exceptionDetails));
  return r.result.value;
}
const ready=()=>until(()=>js('document.querySelector("#state")?.dataset.state==="idle" && !document.querySelector("#preset").disabled'),'not ready');
async function change(id,value) {
  await js(`$('${id}').value='${value}'; $('${id}').dispatchEvent(new Event('change'))`);
  await ready();
  assert.equal(await js(`$('${id}').value`),value);
}
async function size(width,height) {
  await call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});
  await wait(250);
  const dims=await js(`[innerWidth,document.documentElement.scrollWidth,document.documentElement.scrollHeight,$('panel').scrollHeight-$('panel').clientHeight]`);
  console.log('layout',dims);
  assert.deepEqual(dims.slice(0,3),[width,width,height]);
  if(width===1440) assert(dims[3]<=1,'desktop panel cutoff');
}
async function shot(name) {
  const {data}=await call('Page.captureScreenshot',{format:'png'});
  await writeFile(out+'/'+name+'.png',Buffer.from(data,'base64'));
}
async function standby() {
  const phase = name => js("document.body.dataset.state==='"+name+"'");
  await until(()=>phase('standby'),'standby');
  await size(1440,920);
  assert.equal(await js("document.documentElement.lang"),'ko');
  assert(await js("$('load').innerText.includes('모델 로드') && !$('load').disabled"));
  await shot('qalt_standby_ko');
  const before=await js('performance.timeOrigin');
  await js("$('en').click()");
  assert.equal(await js('performance.timeOrigin'),before);
  assert.equal(await js("localStorage.getItem('qalt.lang')"),'en');
  const english=async()=>{
    const labels=await js("[document.body.innerText,...Array.from(document.querySelectorAll('option,[aria-label],[placeholder],[title]'),e=>[e.title,e.placeholder,e.getAttribute('aria-label'),e.tagName==='OPTION'?e.textContent:''].join(' '))].join(' ')");
    assert(!/[가-힣]/.test(labels),labels);
    for(const key of ['System status','Utilization','Dual NVMe','System memory','Expert cache','Context & prefix KV','Slots','Snapshots','Throughput','Recent requests','Chat console','Type a message'])
      assert(labels.includes(key),key);
  };
  await english();
  await size(1440,920);
  await shot('qalt_standby_en');
  const motion=()=>js("Array.from(document.querySelectorAll('.wave i,.ring,.flow,.glow'),e=>[getComputedStyle(e).transform,getComputedStyle(e).strokeDashoffset,getComputedStyle(e).opacity])");
  const frame=await motion();
  await wait(230);
  const next=await motion();
  for(const index of [0,5,7,9]) assert.notDeepEqual(frame[index],next[index]);
  const reduce=value=>call('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value}]});
  await reduce('reduce');
  await wait(120);
  assert.equal(await js('document.getAnimations().length'),0);
  await reduce('no-preference');
  await size(390,844);
  console.log('input',await js("[input.value,input.placeholder,input.scrollHeight,input.scrollTop,input.clientHeight,input.clientWidth]"));
  await shot('qalt_standby_mobile');
  await js("$('toggle').click()");
  assert(await js("$('panel').scrollWidth<=$('panel').clientWidth"));
  await js("$('toggle').click()");
  await size(1440,920);
  console.log('PASS standby KO/EN, motion, reduced motion and mobile');
  if(mode==='preview') return;
  await js("$('load').click()");
  await until(()=>phase('loading'),'load button');
  await until(()=>phase('idle'),'model did not load',2400);
  await ready();
  await english();
  await js("$('effort').value='none'");
  for(const language of ['ko','en']) {
    await js("$('"+language+"').click()");
    for(let i=0;i<3;i++) {
      const prompt=await js("$('tests').children["+i+"].click(); $('input').value");
      assert(prompt && /[가-힣]/.test(prompt)===(language==='ko'));
    }
  }
  await js("$('input').value='Explain the purpose of a KV cache in two short sentences.'; resize(); $('send').click()");
  await until(()=>js("document.querySelector('.metrics span')!==null"),'stream failed',1200);
  assert(await js("document.querySelector('.markdown').innerText.trim().length>0 && document.querySelector('.metrics').innerText.includes('Cached')"));
  await js("$('ko').click()");
  assert(await js("document.querySelector('.metrics').innerText.includes('캐시')"));
  await js("$('en').click()");
  await ready();
  await js("$('saveKV').click()");
  await until(()=>js("$('actionStatus').textContent.includes('saved to disk')"),'snapshot');
  await wait(3600);
  await size(1440,920);
  await shot('qalt_loaded_en');
  await size(390,844);
  await shot('qalt_loaded_mobile');
  await js("$('unload').click()");
  await until(()=>phase('standby'),'unload button',600);
  assert(await js("!$('load').disabled && $('diskCount').textContent.includes('1/8')"));
  console.log('PASS live load, prompts, streaming, footer toggle, snapshot, unload');
}
async function originalControls() {
  await ready();
  await change('preset','balanced');
  await change('prefillMode','cap16');
  await change('preset','exact');
  assert(await js("$('prefillMode').disabled && $('prefillMode').value==='full'"));
  await change('preset','fast');
  await change('prefillMode','vram-only');
  assert(await js("$('tier').textContent.includes('VRAM')"));
  assert(await js("!$('saveKV').disabled && $('slots').textContent.includes('/3')"));
  await js("$('saveKV').click()");
  await ready();
  assert(await js("$('actionStatus').textContent.includes('저장') && $('diskCount').textContent.includes('/8')"));
  await wait(3650);
  await size(1440,920);
  await shot('qalt_cyberpunk_preview');
  for (const width of [320,360,390]) await size(width,844);
  await shot('qalt_cyberpunk_mobile');
  await js("$('toggle').click(); $('slotRow').scrollIntoView({block:'center'})");
  await wait(250);
  assert(await js("$('slotRow').getBoundingClientRect().right<=390 && $('saveKV').getBoundingClientRect().bottom<=844"));
  await shot('qalt_cyberpunk_slots');
  console.log('PASS Edge controls, snapshot and layout');
}
async function storageLayouts() {
  // Simulate the telemetry payload only. Do not modify the actual stripe set.
  for (const width of [1440,320,390]) {
    await size(width,width===1440 ? 920 : 844);
    await js("panel(true); $('en').click()");
    for (const count of [1,2,3,4]) {
      const result=await js('('+((count)=>{
        const drives=Array.from({length:count},(_,i)=>({letter:'WXYZ'[i]+':',
          stripe_pct:Math.floor(100/count)+(i===0?100%count:0),read_mb_s:2890+i,
          write_mb_s:620.6,active_pct:100,queue_depth:3}));
        const samples=Array.from({length:60},(_,i)=>Object.fromEntries(drives.map(
          (d,j)=>[d.letter[0].toLowerCase()+'_read_mb_s',20+i*(1+j)])));
        renderDisks({drives,total_read_mb_s:9999,peak_read_mb_s:11100},samples);
        const recent=['web','api','anthropic'].map((source,i)=>({source,ts:i+1,
          prompt_tokens:12345,completion_tokens:234,decode_tok_s:21.9,finish_reason:'stop',cached_tokens:0}));
        feed(recent);
        return [document.querySelector('.storageTitle').textContent,
          document.querySelectorAll('#driveRows .key').length,
          document.querySelectorAll('#driveLines path[d*="L"]').length,
          $('panel').scrollWidth-$('panel').clientWidth,
          $('panel').scrollHeight-$('panel').clientHeight,
          Array.from(document.querySelectorAll('#recent .source'),el=>el.textContent),
          $('recent').scrollWidth-$('recent').clientWidth];
      }).toString()+')('+count+')');
      assert.deepEqual(result.slice(0,3),[count===1?'NVMe Storage':count===2?'Dual NVMe':'Multi-NVMe',count,count]);
      assert.deepEqual(result[5],['API/Anthropic','API/OpenAI','WEB']);
      assert(result[3]<=1 && result[6]<=1,JSON.stringify({width,count,result}));
      if(width===1440) assert(result[4]<=1,JSON.stringify({width,count,result}));
      if(count===4) await shot('s19_fixture_multi_'+width);
    }
    await js('render(latest)');
  }
  await size(1440,920);
  console.log('PASS simulated storage rows, titles and graph data, 1..4 drives');
}
async function trayStandby() {
  await until(()=>js("phase==='standby' && !$('autoWake').disabled && latest.series.length>=2"),'tray defaults');
  for (const language of ['ko','en']) {
    await js("$('"+language+"').click()");
    await size(1440,920);
    assert(await js("$('autoWake').checked && $('autoSleep').value==='20' && $('sleepClock').hidden && !$('load').disabled"));
    await shot('qalt_tray_ui_'+language);
  }
  await storageLayouts();
  console.log('PASS standby launcher UI');
}
async function automation() {
  const check = (expr, name) => until(()=>js(expr),name);
  await check("phase==='standby' && !$('autoWake').disabled",'standby controls');
  await size(1440,920);
  assert(await js("$('autoWake').checked && $('autoSleep').value==='20' && $('sleepClock').hidden"));
  await js("$('load').click()");
  await check("!applying && $('actionStatus').textContent.includes('9999 MiB')",'KO guard toast');
  await js("$('en').click()");
  assert(await js("$('actionStatus').textContent.includes('Insufficient free GPU VRAM')"));
  for (const expected of [false,true]) {
    await js("$('autoWake').click()");
    await check("!applying && latest.engine.auto_load==="+expected,'wake control');
  }
  for (const minutes of [0,5,15,30,60,20]) {
    await js("$('autoSleep').value='"+minutes+"'; $('autoSleep').dispatchEvent(new Event('change'))");
    await check("!applying && latest.engine.idle_unload_min==="+minutes,'sleep control');
  }
  // The harness uses a mock decoder even on a busy GPU. Simulate a manual override.
  assert(await js("latest.engine.model==='qalt-test-mock'"));
  assert.equal(await js("fetch('/v1/chat/completions',{method:'POST',body:JSON.stringify({messages:[{role:'user',content:'test'}]})}).then(r=>r.status)"),503);
  await check("$('actionStatus').textContent.includes('Insufficient free GPU VRAM')",'automatic wake guard toast');
  await js("control('model/load',{force:true})");
  await ready();
  await wait(3600);
  const initial = await js("$('sleepClock').innerText");
  assert.match(initial,/Sleep in 19:\d\d/);
  await check("$('sleepClock').innerText!=='"+initial+"'",'countdown changed');
  for(const language of ['ko','en']) {
    await js("$('"+language+"').click()");
    await size(1440,920);
    const labels=await js("$('automation').innerText+' '+$('sleepClock').innerText");
    for(const label of language==='ko'?['자동 웨이크','자동 절전','절전까지']:['Auto-wake','Auto-sleep','Sleep in'])
      assert(labels.includes(label),labels);
    assert(await js("$('unload').getBoundingClientRect().right<=innerWidth && $('automation').getBoundingClientRect().bottom<=$('chat').getBoundingClientRect().top"));
    await shot('qalt_tray_countdown_'+language);
    for (const width of [320,390,820,1150]) await size(width,844);
    await size(390,844);
    if (language==='en') await shot('qalt_tray_mobile');
  }
  await size(1440,920);
  await js("$('unload').click()");
  await check("phase==='standby' && $('sleepClock').hidden",'manual unload');
  console.log('PASS mock UI, both languages, 503 recovery, wake, idle options and countdown');
}
try {
  await call('Runtime.enable');
  // DevTools can attach between navigation and the inline controller script.
  await until(()=>js("document.readyState === 'complete' && typeof renderDisks === 'function' && typeof phase === 'string'"),'dashboard script initialization');
  if (mode==='multiarch') {
    await until(()=>js("latest?.engine?.arch && $('modelChoice').options.length>=2"),'model registry');
    for(const width of [320,390,1440]) {
      await size(width,width===1440?920:844);
      assert(await js("$('modelChoice').getBoundingClientRect().right<=innerWidth"));
      if(width===390) await shot('qalt_multiarch_mobile');
    }
    if(await js("canLoad()")) {
      await js("$('standbyChoice').selectedIndex=1; $('standbyChoice').dispatchEvent(new Event('change'))");
      assert.equal(await js("$('modelChoice').selectedIndex"),1);
      await js("$('modelChoice').selectedIndex=0; $('modelChoice').dispatchEvent(new Event('change'))");
      assert.equal(await js("$('standbyChoice').selectedIndex"),0);
    } else {
      assert(await js("latest.engine.loaded && $('arch').textContent==='qwen_moe'"));
      await shot('qalt_multiarch_preview');
    }
  }
  else if (mode==='trayStandby') await trayStandby();
  else if (mode==='automation') await automation();
  else if (mode) await standby();
  else await originalControls();
  assert.deepEqual(errors,[]);
  console.log('PASS no JavaScript exceptions');
} finally {
  await call('Browser.close').catch(()=>{});
  ws.close();
}
