'use strict';
const $=id=>document.getElementById(id), qa=q=>[...document.querySelectorAll(q)];
const set=(id,v)=>{$(id).textContent=v};
const pressed=(e,v)=>e.setAttribute('aria-pressed',String(!!v));
const val=id=>$(id).value;
const event=(id,fn)=>$(id).addEventListener('click',fn);
const paths={
  jack:'M16 3l5 5-3 3-5-5z M17 4l2-2m1 5 2-2M13 7 6 14a3.5 3.5 0 005 5l7-7M6 18l-3 3',
  question:'M21.5 12a9.5 9.5 0 11-19 0 9.5 9.5 0 1119 0M9 9a3 3 0 016 0c0 2-3 2-3 4M12 17h.01',
  plus:'M12 4v16M4 12h16',close:'M5 5l14 14M19 5 5 19',left:'M15 6l-6 6 6 6',right:'M9 6l6 6-6 6',
  unlock:'M5 10h14v11H5zM8 10V7a4 4 0 018-1M12 14v3',
  lock:'M5 10h14v11H5zM8 10V7a4 4 0 018 0v3M12 14v3',
  save:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  volume:'M3 9v6h4l5 4V5L7 9zM16 8a6 6 0 010 8m3-11a10 10 0 010 14',
  quiet:'M3 9v6h4l5 4V5L7 9zM16 9l6 6m0-6-6 6',
  step:'M5 5v14l10-7zM19 5v14',restart:'M19 5v14L8 12zM5 5v14',
  loop:'M3 11V8a3 3 0 013-3h13m-3-3 3 3-3 3M21 13v3a3 3 0 01-3 3H5m3-3-3 3 3 3',
  play:'M7 4.5v15L20 12z',pause:'M6 5h4v14H6zM14 5h4v14h-4z',stop:'M5 5h14v14H5z',
  shuffle:'M3 6h3c6 0 6 12 12 12h3m-3-3 3 3-3 3M3 18h2c3 0 4-2 5-3m4-6c1-2 2-3 4-3h3m-3-3 3 3-3 3',
  tune:'M4 5h6m4 0h6M4 12h11m4 0h1M4 19h1m4 0h11M10 3h4v4h-4zM15 10h4v4h-4zM5 17h4v4H5z',
  trash:'M4 6h16M6 6l1 15h10l1-15M9 6V3h6v3M10 10v7M14 10v7',
  copy:'M9 9h11v12H9zM5 15H4V3h11v2',
  music:'M2 11v3m4-7v10m4-14v18m4-13v9m4-11v11m4-6v3',
  refresh:'M20 10a8 8 0 10-1 7M20 4v6h-6'
};
function icon(el,name){
  const path=paths[name];
  const fill=['play','pause','stop'].includes(name)?'currentColor':'none';
  // Only fixed glyphs from paths above, never file names or result labels.
  el.innerHTML='<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="'+fill+'"><path d="'+path+'"/></svg>'
}
qa('[data-ico]').forEach(el=>icon(el,el.dataset.ico));
function changeIcon(id,key){icon($(id).querySelector('i'),key)}
const modeCopy={answer:'承接原句的重音和旋律走向。',space:'让出更多空隙，缩短回应。',develop:'展开动机，尝试更长的乐句。'};
const instruments={electric:'电吉他',nylon:'古典吉他',steel:'钢弦木吉他',drive:'电吉他'};
const actions={strum:'扫弦',pick:'拨弦',finger:'指弹',double:'双音',chord:'和弦',harmonic:'泛音','pinch-harmonic':'人工泛音',hammer:'击弦','pull-off':'勾弦',staccato:'断奏','palm-mute':'掌根闷音',dead:'闷弦',tremolo:'轮拨',trill:'颤音',vibrato:'揉弦','vibrato-like':'疑似揉弦','bend-like':'疑似推弦',bend:'推弦','slide-like':'疑似滑音',slide:'滑音','moving-pair':'双音滑动','moving-chord':'和弦变音','sustained-chord':'和弦余音',arpeggio:'分解和弦',snap:'勾拨'};
const roles={respond:'对答','echo-space':'留白',answer:'对答',develop:'动机发展',counterline:'对位旋律',resolve:'收束',support:'伴奏',recall:'主题再现',lead:'引出新句',contrast:'对比',groove:'节奏变奏','listen-back':'跟随变化',invite:'引出新句',yield:'让出空间'};
const phases={listening:'等待起音',playing:'听你演奏',thinking:'准备接句',waiting:'等待交接',armed:'已就位',responding:'正在回应',accompanying:'轻声伴奏',idle:'待机',error:'设备异常'};
const token=document.querySelector('meta[name=session]').content;
let noticeTimer;
function notify(msg,error=false){
  clearTimeout(noticeTimer);set('notice',msg);
  $('notice').classList.toggle('error',error);$('notice').hidden=false;
  noticeTimer=setTimeout(()=>$('notice').hidden=true,error?8500:3250)
}
function confirmAction(title,msg,fn){
  set('confirmTitle',title);set('confirmText',msg);
  $('confirmYes').onclick=()=>{$('confirm').close();fn()};
  $('confirm').showModal()
}
async function request(path,options,raw=false) {
  const cfg={method:options===undefined?'GET':'POST',headers:{'X-Guitar-Session':token}};
  if(options!==undefined)cfg.body=options instanceof File?options:JSON.stringify(options);
  let reply;
  try{reply=await fetch('/api/'+path,cfg)}catch(e){throw new Error('本机服务没有响应，请检查启动窗口。')}
  if(!reply.ok){
    const info=await reply.json().catch(()=>({}));
    throw new Error(info.error||'无法完成此操作。')
  }
  return raw?reply.blob():reply.json()
}
let current={revision:-1},bank=[],tab='library',live={},mode='answer',busy=false;
let track='dialogue',side='call',ix=0,tl={length:0,lanes:[]};
let serial=0,lastBlob=null,ready=false,offset=0,fetchVersion=0,cancelled=false,offline=false;
const player=new Audio();
player.volume=.68;
function modeSet(k){
  mode=k;set('modeHint',modeCopy[k]);
  qa('[data-mode]').forEach(b=>pressed(b,b.dataset.mode===k))
}
function tabSet(which){
  tab=which;
  qa('[data-tab]').forEach(b=>pressed(b,b.dataset.tab===tab));
  $('sampleList').hidden=tab!=='library';$('historyList').hidden=tab==='library'
}
function state(){
  const blocked=busy||live.connected;
  const loaded=!!current.loaded;
  for(const id of ['save','vary','track'])$(id).disabled=blocked||!loaded;
  $('pin').disabled=blocked||(!loaded&&!current.locked);
  $('calibrate').disabled=blocked||current.revision<0;
  $('rigCompare').disabled=blocked;
  for(const id of ['back','forward','restart','loop'])$(id).disabled=blocked||!loaded;
  for(const id of ['setup','pacing','continue','import','clear','export','openBook','openDrums','replay'])$(id).disabled=blocked;
  $('tone').disabled=blocked||current.locked;
  $('play').disabled=blocked||!loaded||!ready;
  $('stop').hidden=!live.connected;$('setup').hidden=!!live.connected;
  $('stop').disabled=false;
  $('cue').disabled=!live.active;
  qa('.row,[data-mode],[data-side],#hits button').forEach(e=>e.disabled=blocked);
  $('processing').hidden=!busy;
}
function row(root,title,sub,seconds,selected,activate){
  const b=document.createElement('button');b.className='row';
  b.setAttribute('aria-current',String(selected));b.title=title;
  const i=document.createElement('i');i.className='sense';icon(i,'music');
  const txt=document.createElement('span');txt.className='txt';
  const name=document.createElement('b'),type=document.createElement('small'),time=document.createElement('time');
  name.textContent=title;type.textContent=sub;time.textContent=seconds<1?seconds.toFixed(2)+'s':stamp(Math.round(seconds),0);
  txt.append(name,type);b.append(i,txt,time);
  b.addEventListener('click',activate);root.append(b);return b
}
function catalog(){
  const main=$('sampleList'),recent=$('historyList');
  main.replaceChildren();recent.replaceChildren();
  for(const privateTake of [true,false]){
    const group=bank.filter(f=>f.local===privateTake);
    if(!group.length)continue;
    let title=document.createElement('h3');title.textContent=privateTake?'我的现场 · 同一把电吉他':'练习录音';main.append(title);
    for(const f of group){
      const b=row(main,f.title,f.type,f.seconds,current.source===f.id,()=>sample(f));
      b.dataset.id=f.id
    }
  }
  const n=current.history?.length||0;set('historyCount',n);
  if(!n){
    const h=document.createElement('h3');h.textContent='还没有接句记录';recent.append(h)
  }
  for(const v of current.history||[]){
    const caption='第 '+v.turn+' 轮 · '+v.key+' · '+(v.exported?'已保存':v.live?'现场':'变奏 '+v.seed);
    const b=row(recent,v.title,caption,v.seconds,v.id===current.id,()=>run('载入录音',()=>request('select',{id:v.id})));
    b.dataset.take=v.id
  }
}
function reading(){
  const r=current, el=$('stats');el.replaceChildren();
  const pair=(name,val)=>{
    const line=document.createElement('div'),label=document.createElement('span'),out=document.createElement('b');
    label.textContent=name;out.textContent=val;line.append(label,out);el.append(line)
  };
  if(!r.loaded){set('role','接句后可查看调性、速度和音色。');return}
  const confidence=r.intent.pulse.confidence;
  const approximate=r.call.length<3||confidence<.28;
  const family=instruments[r.instrument]||'吉他';
  const effect=r.tone.drive>.55?'失真':r.tone.drive>.16?'过载':r.tone.echo>.08?'延迟':r.tone.chorus>.08?'合唱':r.tone.room>.115?'混响':r.instrument==='electric'?'清音':'';
  pair('音色',[family,effect].filter(Boolean).join(' · '));
  if(r.personal_tone)pair('这句参考',r.personal_tone.rounds+' 段原琴');
  pair('调性中心',r.estimated_key+(r.call.length<3?' ？':''));
  pair('局部脉速',approximate?'尚不明确':Math.round(r.estimated_bpm)+' BPM');
  pair('触弦次数',r.call.length+' → '+r.answer.length);
  const gap=Math.round(1000*(r.reply_at-r.handoff.estimated_release));
  pair('尾音后接入',(gap>=0?'': '约提前 ')+Math.abs(gap)+' ms');
  let harmony=r.search.harmonies||[];
  if(harmony.length)pair('回应和声',harmony.slice(0,5).join(' · ')+(harmony.length>5?' …':''));
  const role=roles[r.intent.role]||'接句',origin=r.intent.theme.from_turn;
  const topic=origin&&origin<r.intent.turn?' · 参考第 '+origin+' 轮动机':'';
  set('role','第 '+r.intent.turn+' 轮 · '+role+topic+'。'+(r.live?'现场记录。':'离线计算 '+Math.round(r.ms.total)+' ms。'))
}
function showFolder(s){
  $('folder').hidden=!s;set('folderText',s||'')
}
function accept(r,reset=true){
  if(!r||r.revision<current.revision)return;
  current=r;
  bookStatus(r.book);
  $('rigCompare').hidden=!r.personal_tone||!r.can_compare_tone;
  if(r.loaded){
    set('title',r.name);
    const f=bank.find(v=>v.id===r.source);
    const type=r.live?'现场演奏':f?.local?'本机录音':f?'练习录音':'导入录音';
    set('meta',type+'   ·   '+(r.sample_rate/1000)+' kHz   ·   '+(r.channels===1?'单声道':'立体声')+'   ·   变奏 '+r.seed);
    if(reset)modeSet(r.mode);
    set('flags',r.warning||'');
  }else{
    set('meta','本机工作室');set('title','新演奏');set('flags','');if(reset)modeSet('answer')
  }
  showFolder(r.saved);set('count',(r.count||0)+' 轮');
  pressed($('pin'),r.locked);changeIcon('pin',r.locked?'lock':'unlock');
  $('pin').title=r.locked?'取消音色锁定':'锁定当前音色';
  $('pin').setAttribute('aria-label',$('pin').title);
  $('referenceInfo').hidden=!r.reference;
  $('tone').hidden=!!r.reference;
  if(r.reference)set('referenceInfo',instruments[r.reference.family]+(r.reference.calibrated?' · 本场已校准':' · 已锁定')+'，点锁解除');
  set('calibrate',r.reference?.calibrated?'重新校准':'认识你的吉他');
  for(const v of ['prior','legacy']){
    const option=$('track').querySelector('[value="'+v+'"]');option.hidden=option.disabled=!r.legacy
  }
  catalog();reading();
  if(reset){
    $('track').value='dialogue';openTrack('dialogue')
  }
  state()
}
function options(){
  return {mode,tone:val('tone'),pacing:val('pacing'),continue:$('continue').checked}
}
async function run(label,fn,reset=true){
  if(busy||live.connected)return;
  player.pause();busy=true;cancelled=false;
  set('working',label);state();
  try{
    const result=await fn();
    if(result?.revision!=null)accept(result,reset);
    return result
  }catch(e){notify(cancelled?'已取消接句。':e.message,!cancelled)}
  finally{busy=false;state()}
}
function sample(f,original=f.local){
  return run('听取原句，准备回应',()=>request('sample',{id:f.id,...options(),original}))
}
async function upload(files){
  if(busy||live.connected||!files.length)return;
  const opts=options();
  let failed=[];
  await run('正在导入',async()=>{
    let r;
    for(const [j,f] of files.entries()){
      if(cancelled)break;
      set('working','正在接句 '+(j+1)+' / '+files.length);
      if(f.size>160*1024*1024){failed.push(f.name+' 超过 160 MB');continue}
      try{
        const q=new URLSearchParams({...opts,name:f.name});
        r=await request('upload?'+q.toString(),f)
      }catch(e){if(!cancelled)failed.push(f.name+' · '+e.message)}
    }
    if(failed.length)notify(failed.length+' 段未完成。'+failed[0],true);
    if(r)tabSet('history');
    return r
  })
}
function currentEvents(){
  return current.loaded?current[side]:[]
}
function activeLane(s){return tl.lanes.find(l=>l.side===s)}
function cueAt(t){
  const lane=tl.lanes.findLast(l=>t>=l.start-.00005)||tl.lanes[0];
  if(!lane||lane.side==='old')return;
  const events=current[lane.side], rel=t-lane.start;
  if(!events?.length)return;
  let lo=0,hi=events.length;
  while(lo<hi){const j=(lo+hi)>>1;if(events[j].start<=rel)lo=j+1;else hi=j}
  const next=Math.max(0,lo-1);
  if(lane.side!==side)choose(lane.side,next);
  else if(next!==ix)highlight(next);
  const g=events[next];
  if(!player.paused)drawFret($('fret'),g,lane.side,Math.max(0,rel-g.start),events.slice(Math.max(0,next-5),next).reverse())
}
function highlight(index){
  const hits=$('hits'),e=currentEvents();
  const prev=hits.children[ix];if(prev){prev.classList.remove('selected');prev.removeAttribute('aria-current')}
  ix=clamp(index,0,Math.max(0,e.length-1));
  const g=e[ix],b=hits.children[ix];
  if(b){
    b.classList.add('selected');b.setAttribute('aria-current','true');
    const left=b.offsetLeft-hits.offsetLeft-hits.scrollLeft;
    if(left<0||left+b.offsetWidth>hits.clientWidth)hits.scrollLeft+=left-(hits.clientWidth-b.offsetWidth)/2
  }
  const color=side==='call'?mint:amber;
  hits.style.setProperty('--mark',color);$('note').style.color=color;
  set('note',g?.name||'—');
  const name=g?.direction?(g.direction==='up'?'↑ 上扫':'↓ 下扫'):actions[g?.action]||'拨弦';
  set('gesture',g?(g.spread_ms>0&&g.direction?name+' · '+Math.round(g.spread_ms)+' ms':name):'');
  set('timing',g?stamp(g.start,2)+'  ·  '+Math.round(g.duration*1000)+' ms':'');
  set('position',!g?'从上到下 1 至 6 弦':g.strings.map(s=>s.string+'弦'+(s.fret===0?'空弦':s.fret+'品')).join('  '));
  drawFret($('fret'),g,side);
}
function seekGesture(index){
  if(!current.loaded||busy||live.connected)return;
  const events=currentEvents();
  const g=events[clamp(index,0,events.length-1)];if(!g)return;
  const lane=activeLane(side);
  if(!lane)openTrack('dialogue',side,g.start);
  else seek(lane.start+g.start+.00002);
  highlight(index)
}
function choose(which,index=0,move=false){
  side=which;ix=0;
  qa('[data-side]').forEach(b=>pressed(b,b.dataset.side===side));
  const hits=$('hits'),frag=document.createDocumentFragment();hits.replaceChildren();
  for(const [i,g] of currentEvents().entries()){
    const b=document.createElement('button');
    b.textContent=(g.direction==='down'?'↓ ':g.direction==='up'?'↑ ':'')+g.name;
    b.title=stamp(g.start,2)+' · '+(actions[g.action]||g.name)+' · '+Math.round(g.duration*1000)+' ms';
    b.disabled=busy||!!live.connected;
    b.onclick=()=>seekGesture(i);frag.append(b)
  }
  hits.append(frag);hits.scrollLeft=0;highlight(index);
  if(move)seekGesture(index)
}
function paint(){
  plot($('wave'),tl);drawFret($('fret'),currentEvents()[ix],side)
}
function displayTime(t){
  t=clamp(t,0,tl.length);
  set('now',stamp(t));
  $('cursor').style.left=(100*t/(tl.length||1))+'%';
  $('wave').setAttribute('aria-valuenow',t.toFixed(3));
  $('wave').setAttribute('aria-valuetext',stamp(t));
  if(!['prior','legacy'].includes(track))cueAt(t)
}
function seek(t){
  if(live.connected||busy||!tl.length)return;
  offset=clamp(t,0,tl.length);
  if(ready)player.currentTime=offset;
  displayTime(offset)
}
function controlsPlayback(){
  const on=!player.paused;
  changeIcon('play',on?'pause':'play');
  $('play').setAttribute('aria-label',on?'暂停':'播放')
}
function tick(){
  if(player.paused)return;
  displayTime(player.currentTime);
  requestFrame=requestAnimationFrame(tick)
}
let requestFrame;
player.onplay=()=>{controlsPlayback();cancelAnimationFrame(requestFrame);requestFrame=requestAnimationFrame(tick)};
player.onpause=()=>{controlsPlayback();cancelAnimationFrame(requestFrame);displayTime(player.currentTime)};
player.onended=()=>{displayTime(tl.length);drawFret($('fret'),currentEvents()[ix],side)};
player.onloadedmetadata=()=>{
  if(player.src!==lastBlob)return;
  ready=true;player.currentTime=offset;state()
};
player.onerror=()=>{if(lastBlob&&player.src===lastBlob)notify('无法解码这条预听音轨。',true)};
function play(){
  if(!ready||!current.loaded||live.connected||busy)return;
  if(!player.paused){player.pause();return}
  if(player.ended||player.currentTime>=tl.length-.001)player.currentTime=0;
  player.play().catch(e=>{if(e.name!=='AbortError')notify('请重新点播放。',true)})
}
function openTrack(name,startSide=null,first=0){
  fetchVersion++;const version=fetchVersion;
  player.pause();ready=false;
  if(lastBlob){player.removeAttribute('src');player.load();URL.revokeObjectURL(lastBlob);lastBlob=null}
  track=name;$('track').value=track;
  tl=timeline(current,track);
  $('empty').hidden=!!current.loaded;
  $('cursor').hidden=!current.loaded;
  $('wave').setAttribute('aria-valuemax',tl.length.toFixed(3));
  const old=['legacy','prior'].includes(track);
  $('old').hidden=!old;$('performance').hidden=old;
  set('duration','/ '+stamp(tl.length));
  set('answerLegend',old?'旧版回应':'回应');
  $('answerLegend').hidden=track==='input';
  document.querySelector('.tag.call').hidden=track==='reply'||track==='legacy';
  if(!old)choose(startSide||((track==='reply')?'answer':'call'));
  offset=first+(activeLane(startSide)?.start||0);
  displayTime(offset);paint();state();
  if(!current.loaded||live.connected)return;
  request('audio?track='+track+'&rev='+current.revision,undefined,true).then(blob=>{
    if(version!==fetchVersion||live.connected)return;
    lastBlob=URL.createObjectURL(blob);player.src=lastBlob;player.preload='auto';player.load()
  }).catch(e=>{if(version===fetchVersion)notify(e.message,true)})
}
const pointerTime=e=>{
  const rect=$('wave').getBoundingClientRect();
  return clamp((e.clientX-rect.left)/rect.width,0,1)*tl.length
};
$('wave').onpointerdown=e=>{
  if(!tl.length)return;
  $('wave').setPointerCapture(e.pointerId);seek(pointerTime(e))
};
$('wave').onpointermove=e=>{
  if(!tl.length||busy||live.connected)return;
  if(e.buttons===1&&$('wave').hasPointerCapture(e.pointerId))seek(pointerTime(e));
  $('hoverTime').hidden=false;
  const t=pointerTime(e);$('hoverTime').style.left=clamp(t/tl.length*100,9,91)+'%';set('hoverTime',stamp(t,2))
};
$('wave').onpointerleave=()=>{$('hoverTime').hidden=true};
$('wave').onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)){
    seek(player.currentTime+(e.key==='ArrowLeft'?-.25:.25));e.preventDefault()
  }
};
new ResizeObserver(paint).observe($('scope'));
function volume(){
  player.volume=Number(val('volume'))/100;
  changeIcon('mute',player.muted||!player.volume?'quiet':'volume')
}
$('volume').oninput=()=>{player.muted=false;volume()};
event('mute',()=>{player.muted=!player.muted;volume()});
event('play',play);event('restart',()=>seek(0));
event('loop',()=>{player.loop=!player.loop;pressed($('loop'),player.loop)});
event('back',()=>seekGesture(ix-1));event('forward',()=>seekGesture(ix+1));
$('track').onchange=()=>openTrack(val('track'));
qa('[data-side]').forEach(b=>b.onclick=()=>choose(b.dataset.side,0,true));
qa('[data-mode]').forEach(b=>b.onclick=()=>modeSet(b.dataset.mode));
qa('[data-tab]').forEach(b=>b.onclick=()=>tabSet(b.dataset.tab));
qa('[data-close]').forEach(b=>b.onclick=()=>b.closest('dialog').close());
event('help',()=>$('guide').showModal());
event('clear',()=>confirmAction('清空本场记录？','会释放本场接句、尚未保存的现场录音和锁定的音色。已保存的文件和原始素材都会保留。',async()=>{
  const r=await run('正在清空',()=>request('clear',{}));
  if(r){tabSet('library');$('continue').checked=false;await poll(true)}
}));
event('pin',async()=>{
  const r=await run('更新音色',()=>request('pin',{rev:current.revision,lock:!current.locked}),false);
  if(r)notify(r.locked?'已锁定这次的琴与音色。':'已恢复音色跟随。')
});
event('vary',()=>run('展开另一种回应',()=>request('vary',{...options(),rev:current.revision,seed:(current.seed+1)%2147483648})));
event('save',async()=>{
  const d=await run('写入 24 位 WAV',()=>request('save',{rev:current.revision}));
  if(d){
    const item=current.history.find(h=>h.id===current.id);if(item)item.exported=true;
    catalog();current.saved=d.folder;showFolder(d.folder);notify('已保存原句、回应、合听和演奏记录。')
  }
});
event('copy',()=>navigator.clipboard.writeText($('folderText').textContent).then(()=>notify('已复制目录地址。')).catch(()=>notify('请直接选中路径复制。')));
event('cancel',async()=>{cancelled=true;try{await request('stop',{})}catch(e){notify(e.message,true)}});
event('import',()=>$('file').click());
$('file').onchange=()=>{const files=Array.from($('file').files);$('file').value='';upload(files)};
$('pacing').onchange=()=>{$('pacingHint').hidden=val('pacing')!=='manual'};
let dragDepth=0;
document.addEventListener('dragenter',e=>{
  e.preventDefault();
  if(!e.dataTransfer.types.includes('Files'))return;
  dragDepth++;
  if(!busy&&!live.connected&&!document.querySelector('dialog[open]'))$('drop').hidden=false
});
document.addEventListener('dragleave',e=>{dragDepth=Math.max(0,dragDepth-1);if(!dragDepth)$('drop').hidden=true});
document.addEventListener('dragover',e=>e.preventDefault());
document.addEventListener('drop',e=>{
  e.preventDefault();dragDepth=0;$('drop').hidden=true;
  if(!document.querySelector('dialog[open]'))upload([...e.dataTransfer.files])
});
let hardware=[],refreshKey=0,pendingStart=false,roundTrip=0;
function fillSelect(key,rows,selected){
  const el=$(key);el.replaceChildren();
  for(const item of rows){
    const b=document.createElement('option');b.value=item.index;b.textContent=item.name;b.selected=String(selected)===String(b.value);el.append(b)
  }
  el.disabled=!rows.length
}
function checkDevices(){
  const output=hardware.find(d=>d.kind==='output'&&String(d.index)===val('output'));
  const input=hardware.find(d=>d.kind==='input'&&String(d.index)===val('input'));
  const rate=input?.rates.find(v=>output?.rates.includes(v));
  $('start').disabled=pendingStart||!rate;
  set('deviceStatus',rate?input.host+' · '+(rate/1000)+' kHz · '+input.channels+' 路输入':input?'找不到同驱动的可用输出。':'没有找到支持 44.1 或 48 kHz 的输入。')
}
function changeInput(){
  const input=hardware.find(d=>d.kind==='input'&&String(d.index)===val('input'));
  const outputs=hardware.filter(d=>input&&d.kind==='output'&&d.host===input.host&&d.rates.some(v=>input.rates.includes(v)));
  fillSelect('output',outputs,val('output'));
  fillSelect('channel',Array.from({length:input?.channels||0},(_,k)=>({index:k,name:'通道 '+(k+1)})),val('channel'));
  checkDevices()
}
async function devices(){
  const k=++refreshKey;
  $('start').disabled=true;
  set('deviceStatus','正在查询声卡…');
  try{
    const d=await request('devices',{});
    if(k!==refreshKey)return;
    hardware=d.devices;
    const a=hardware.filter(d=>d.kind==='input').map(d=>({...d,name:d.host.replace('Windows ','')+' · '+d.name}));
    const eligible=a.find(d=>hardware.some(o=>o.kind==='output'&&o.host===d.host&&o.rates.some(v=>d.rates.includes(v))));
    fillSelect('input',a,val('input')||eligible?.index);changeInput()
  }catch(e){set('deviceStatus',e.message)}
}
$('input').onchange=changeInput;$('output').onchange=checkDevices;
$('gate').oninput=()=>set('gateValue',val('gate')+' dB');
$('gain').oninput=()=>{set('gainValue',val('gain')+'%');$('liveGain').value=val('gain')};
$('liveGain').oninput=()=>{
  $('gain').value=val('liveGain');set('gainValue',val('gain')+'%');
  request('gain',{gain:Number(val('liveGain'))/100}).catch(e=>notify(e.message,true))
};
event('refresh',devices);
function showGear(){
  if(busy||live.connected)return;
  player.pause();stopDrums();syncKit();gearHint();$('gear').showModal();devices()
}
event('setup',()=>{
  if(live.recorded&&!live.saved_session)confirmAction('上一场还未导出','新合奏会覆盖上一场的整场录音。要放弃未保存的整场录音，继续打开设置吗？',showGear);
  else showGear()
});
let boardFrame;
function liveDrawing(info){
  cancelAnimationFrame(boardFrame);
  const d=info.display;if(!d)return;
  set('liveTime',stamp(d.clock_s,1));
  const [g,w,h]=pen($('rolling'));
  if(!g)return;
  const n=d.levels.length,dx=w/800;
  for(let i=0;i<8;i++){
    const x=(i+1-d.clock_s%1)*w/8;
    stroke(g,x,0,x,h,'#262e29')
  }
  stroke(g,0,h/2,w,h/2,'#303b34');
  [mint,amber].forEach((color,j)=>{
    const cy=h*(j===0?.25:.75);
    stroke(g,0,cy,w,cy,color+'55');g.fillStyle=color;
    for(let i=0;i<n;i++){
      const amp=Math.min(1,d.levels[i][j]/212)*h*.21;
      if(amp>.34)g.fillRect(w-dx*(n-i),cy-amp,dx+.2,2*amp)
    }
  });
  set('tip',info.status==='error'?'请先停止合奏，重新选择声卡。':
      info.status==='waiting'?'在等你继续弹，空格可示意接句。':
      info.status==='armed'?'已在等合适的拍点。':
      val('pacing')==='manual'?'空格示意接句，回应时按空格收声。':
      info.status==='accompanying'?'伴奏中，可以继续演奏。':'随时续弹，或按空格示意。');
  const start=performance.now();
  function draw(){
    const delta=(performance.now()-start)*.001;
    const now=d.elapsed+delta-(info.latencies?.[1]||0)/1000;
    const k=d.events.findLastIndex(t=>t.start<=now);
    const t=d.events[k];
    set('sounding',info.band?.chord||t?.name||'');
    set('playing',info.band?'伴奏和声':t?(t.direction?(t.direction==='up'?'↑ 上扫':'↓ 下扫'):actions[t.action]||'拨弦'):'');
    set('markLive',info.band?'按空格暂停或恢复伴奏':t?t.strings.map(s=>s.string+'弦'+(s.fret===0?'空弦':s.fret+'品')).join('  '):'回应时显示弦位与动作');
    set('pulseLive',info.band?info.band.bpm+' BPM':d.bpm?d.key+' · '+d.bpm+' BPM':'');
    drawFret($('liveBoard'),t,'answer',t?now-t.start:0,k>0?d.events.slice(0,k).reverse():[]);
    if(d.events.length&&delta<.285)boardFrame=requestAnimationFrame(draw)
  }
  draw()
}
function updateLive(info){
  const changed=!!info.connected!==!!live.connected;
  live=info;
  if(info.book)bookStatus(info.book);
  $('liveBar').hidden=!live.connected;
  $('monitorView').hidden=!live.connected;
  document.body.classList.toggle('connected',!!live.connected);
  $('exporter').hidden=live.connected||!live.recorded;
  $('liveGain').value=Math.round(100*(live.gain??.48));
  if(!live.connected&&live.recorded)set('tape',(live.truncated?'最近 ':'现场 ')+stamp(live.tape_seconds,0)+(live.saved_session?' · 已保存':' · 尚未保存'));
  if(live.connected){
    if(!player.paused)player.pause();
    set('stage',info.band?.status||phases[info.status]||'等待');
    $('drumStrip').hidden=!info.drums;
    if(info.drums){
      set('beatNow',info.drums.bpm+' BPM　'+Array.from({length:info.drums.beats},(_,i)=>i+1===info.drums.beat?'●':'○').join('  '));
      if(changed)$('drumGain').value=Math.round(info.drums.volume*100);
    }
    const active=['responding','accompanying'].includes(info.status);
    $('cue').querySelector('span').textContent=info.band?(info.band.muted?'恢复伴奏':'暂停伴奏'):active?'收声':'请接句';
    set('rounds',(info.band?'同步伴奏 · '+info.band.hits+' 次拨弦':'第 '+(info.count+1)+' 轮')+(info.recorded?' · 录音 '+stamp(info.tape_seconds,0):''));
    liveDrawing(info);
    set('level',Math.round(info.level)+' dB');
    $('signal').style.width=clamp((info.level+74)*100/74,0,100)+'%';
    $('signal').style.background=info.level>-3?'#fd8577':mint;
    const parts=[info.rate/1000+' kHz'];
    if(info.band?.references)parts.push('音色参考 '+info.band.references+' 段');
    if(info.band?.late)parts.push('伴奏超时 '+info.band.late+' 次');
    if(info.latencies?.length)parts.push('驱动报告输入 / 输出 '+info.latencies.map(v=>v.toFixed(1)).join(' / ')+' ms');
    if(info.withdrawn)parts.push('等待续弹 '+info.withdrawn+' 次');
    if(info.yields)parts.push('让奏 '+info.yields+' 次');
    if(info.clipped)parts.push('输入过载，请减小增益');
    if(info.xruns||info.drops||info.clock_gaps)parts.push('音频流有中断');
    if(info.message)parts.push(info.message);
    if(info.book?.rig&&info.book.note)parts.push(info.book.note);
    $('health').classList.toggle('error',!!info.clipped||info.status==='error');
    set('health',parts.join(' · '));
  }
  if(changed){
    if(info.connected){tabSet('history');document.querySelector('.workspace').scrollTop=0}
    else if(current.loaded)openTrack('dialogue');
    state()
  }
}
$('gearForm').onsubmit=async e=>{
  e.preventDefault();if(pendingStart||$('start').disabled)return;
  pendingStart=true;
  const payload=options();
  payload.drums=kitOptions();
  for(const k of ['input','output','channel','monitor','policy','gate'])payload[k]=val(k);
  payload.record=$('record').checked;payload.gain=Number(val('gain'))/100;
  $('start').disabled=true;set('deviceStatus','正在连接输入与输出…');
  try{
    const status=await request('start',payload);
    if(!$('gear').open){await request('stop',{});return}
    $('gear').close();updateLive(status);startPolling(100)
  }catch(e){set('deviceStatus',e.message);$('start').disabled=false}
  finally{pendingStart=false}
};
event('stop',async()=>{
  try{
    const info=await request('stop',{});
    updateLive(info);await poll(true);notify('现场输入已关闭。')
  }catch(e){notify(e.message,true)}
});
async function cue(){
  if(!live.active)return;
  try{await request('finish',{})}catch(e){notify(e.message,true)}
}
event('cue',cue);
event('export',async()=>{
  const res=await run('保存现场录音与分轨',()=>request('export',{}));
  if(res){showFolder(res.folder);await poll(true);notify('现场合听和分轨已保存。')}
});
document.addEventListener('keydown',e=>{
  if(e.code!=='Space'||e.repeat||['SELECT','INPUT','TEXTAREA'].includes(e.target.tagName)||document.querySelector('dialog[open]'))return;
  if(!live.active&&e.target.tagName==='BUTTON'&&e.target.matches(':focus-visible')&&e.target.id!=='play'&&e.target.id!=='cue')return;
  e.preventDefault();if(live.active)cue();else play()
});
let timer,polling=false;
function startPolling(ms){
  clearTimeout(timer);timer=setTimeout(()=>poll(false),ms)
}
async function poll(force){
  clearTimeout(timer);
  if(polling&&!force){startPolling(500);return}
  const k=++roundTrip;polling=true;
  try{
    const info=await request('status');
    if(k!==roundTrip)return;
    offline=false;
    updateLive(info);
    if(!busy&&info.revision>current.revision){
      const r=await request('result');
      if(!busy&&k===roundTrip&&r.revision>current.revision)accept(r)
    }
  }catch(e){if(!offline)notify(e.message,true);offline=true}
  finally{
    if(k===roundTrip){polling=false;startPolling(offline?3500:live.connected?120:3500)}
  }
}
window.addEventListener('pagehide',()=>{
  if(live.connected||pendingStart)fetch('/api/stop',{method:'POST',keepalive:true,headers:{'X-Guitar-Session':token}}).catch(()=>{})
});
async function boot(){
  state();modeSet('answer');
  try{
    const d=await request('init');
    bank=d.examples;updateLive(d.live);accept(d.result);
    if(!current.loaded&&!live.connected&&!current.locked){
      const first=bank.find(f=>f.id==='groove');
      if(first)await sample(first)
    }
  }catch(e){notify(e.message,true)}
  startPolling(live.connected?150:2400)
}
// Auditioning is separate from the musical history. The current reference
// stays active until the player explicitly accepts a finished draft.
const toneModal=$('toneDialog'),toneAudio=$('toneAudio');
let draft='',toneWork='',toneDevices=[],tonePoll,toneTicket=0,listenTicket=0,toneURL='';
function toneMessage(msg,error=false){
  $('toneMessage').classList.toggle('error',error);set('toneMessage',msg)
}
function toneControls(){
  const has=$('toneDevice').options.length>0;
  const rec=toneWork==='record';
  $('toneRecord').disabled=!has||!!toneWork&&!rec;
  set('toneRecord',rec?'结束录音':toneWork==='opening'?'正在打开输入…':'开始录音');
  for(const id of ['toneDevice','toneChannel'])$(id).disabled=!has||!!toneWork;
  $('toneFamily').disabled=$('toneImport').disabled=$('toneApply').disabled=$('toneBase').disabled=!!toneWork;
  $('toneMeter').hidden=!rec;
  $('audition').hidden=!draft;
  $('toneCancel').disabled=$('toneClose').disabled=toneWork==='applying';
  set('toneCancel',toneWork?'取消校准':'暂不使用')
}
function endPreview(){
  listenTicket++;toneAudio.pause();toneAudio.removeAttribute('src');toneAudio.load();
  if(toneURL)URL.revokeObjectURL(toneURL);
  toneURL='';
  qa('[data-audition]').forEach(b=>pressed(b,false))
}
function discard(){
  endPreview();
  if(draft)request('discard-tone',{draft}).catch(()=>{});
  draft='';$('audition').hidden=true
}
function closeTone(){
  if(toneWork==='applying')return;
  toneTicket++;clearTimeout(tonePoll);
  if(toneWork)request('stop',{}).catch(()=>{});
  discard();toneModal.close()
}
toneModal.oncancel=e=>{e.preventDefault();closeTone()};
event('toneCancel',closeTone);event('toneClose',closeTone);
function toneChannels(){
  const d=toneDevices.find(d=>String(d.index)===val('toneDevice'));
  fillSelect('toneChannel',Array.from({length:d?.channels||0},(_,k)=>({index:k,name:'通道 '+(k+1)})),val('toneChannel')||val('channel'));
  toneControls()
}
$('toneDevice').onchange=toneChannels;
$('toneFamily').onchange=()=>{
  if(draft){discard();toneMessage('琴种已改，请重新录制或导入参考。')}
};
event('calibrate',async()=>{
  if(busy||live.connected)return;
  player.pause();const id=++toneTicket;
  toneDevices=[];fillSelect('toneDevice',[]);toneChannels();
  toneMessage('建议 12 至 18 秒，最长 24 秒。录音只在本机临时使用，不计入对话。');
  toneModal.showModal();
  try{
    const d=await request('devices',{});
    if(id!==toneTicket||toneWork)return;
    toneDevices=d.devices.filter(x=>x.kind==='input').map(x=>({...x,name:x.host.replace('Windows ','')+' · '+x.name}));
    fillSelect('toneDevice',toneDevices,val('input'));toneChannels();
    if(!toneDevices.length)toneMessage('没有可用的声卡输入。可以导入 2.5 至 24 秒的录音。')
  }catch(e){if(id===toneTicket&&!toneWork)toneMessage('无法读取声卡。仍可导入参考录音。',true)}
});
async function meter(id){
  if(id!==toneTicket||!['opening','record'].includes(toneWork))return;
  try{
    const {calibrating:c}=await request('status');
    if(id!==toneTicket||!['opening','record'].includes(toneWork))return;
    if(c){
      toneWork='record';toneControls();$('toneMeter').value=Math.sqrt(c.peak);
      toneMessage('录音中  '+c.seconds.toFixed(1)+' / 24 秒'+(c.peak>=.998?'   输入过强，请调低增益':''),c.peak>=.998)
    }else if(toneWork==='record'){
      toneWork='preparing';toneControls();toneMessage('正在提取音色并试弹…')
    }
  }catch(e){if(id===toneTicket)toneMessage(e.message,true)}
  if(id===toneTicket)tonePoll=setTimeout(()=>meter(id),260)
}
async function prepareTone(file){
  if(busy||live.connected||toneWork)return;
  if(file&&file.size>40*1024*1024){toneMessage('参考录音不能超过 40 MB。',true);return}
  discard();const id=++toneTicket;
  busy=true;state();toneWork=file?'preparing':'opening';toneControls();
  set('working','校准音色');toneMessage(file?'正在提取音色并试弹…':'正在打开输入，请等待录音提示…');
  const opts={family:val('toneFamily'),rev:current.revision};
  if(!file)tonePoll=setTimeout(()=>meter(id),180);
  try{
    const info=await (file?request('calibrate?'+new URLSearchParams(opts),file):
      request('record-tone',{...opts,input:Number(val('toneDevice')),channel:Number(val('toneChannel'))}));
    if(id!==toneTicket){request('discard-tone',{draft:info.draft}).catch(()=>{});return}
    draft=info.draft;
    const weak=info.singles<4||info.strings<3;
    const coverage=info.standard_open?'已识别六根标准空弦。':'自由录音 · 估计 '+info.singles+' 次单音，覆盖 '+info.strings+' 根弦。';
    toneMessage(instruments[info.family]+' · '+info.seconds+' 秒 · '+coverage+
                (weak?'覆盖较少，建议分开拨弦再试。':'若琴种不符，选择琴种后重新提取。'),weak)
  }catch(e){if(id===toneTicket)toneMessage(e.message,true)}
  finally{
    clearTimeout(tonePoll);toneWork='';busy=false;state();toneControls();
    if(draft)$('audition').scrollIntoView({block:'nearest'})
  }
}
event('toneRecord',async()=>{
  if(!toneWork)return prepareTone();
  if(toneWork==='record'){
    toneWork='preparing';toneControls();toneMessage('正在提取音色并试弹…');
    try{await request('end-calibration',{})}catch(e){toneMessage(e.message,true)}
  }
});
event('toneImport',()=>$('toneFile').click());
$('toneFile').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)prepareTone(f)};
qa('[data-audition]').forEach(b=>b.onclick=async()=>{
  endPreview();const id=listenTicket;
  try{
    const blob=await request('preview?'+new URLSearchParams({draft,voice:b.dataset.audition}),undefined,true);
    if(id!==listenTicket)return;
    toneURL=URL.createObjectURL(blob);toneAudio.src=toneURL;pressed(b,true);
    toneAudio.volume=player.volume;await toneAudio.play()
  }catch(e){if(id===listenTicket)toneMessage(e.message,true)}
});
async function useTone(variant){
  if(!draft||toneWork)return;
  toneWork='applying';toneControls();endPreview();
  try{
    const r=await request('use-tone',{draft,variant});draft='';
    accept(r,false);toneModal.close();notify('下一次接句将使用所选音色。点锁可解除。')
  }catch(e){toneMessage(e.message,true)}
  finally{toneWork='';toneControls()}
}
event('toneApply',()=>useTone('new'));
event('toneBase',()=>useTone('old'));
window.addEventListener('pagehide',()=>{
  if(toneWork||draft)fetch('/api/'+(toneWork?'stop':'discard-tone'),{
    method:'POST',keepalive:true,headers:{'X-Guitar-Session':token},body:JSON.stringify({draft})}).catch(()=>{})
});
// Rhythm practice and stage output use the same two bars. Only the stage opens a sound device.
let kitContext,kitSource,kitOutput,kitStart=0,kitFrame,kitTicket=0,kitTimer,taps=[];
function kitOptions(){
  return {style:val('pattern'),bpm:Math.round(clamp(Number(val('bpm'))||100,40,220)),
          enabled:$('withKit').checked,volume:Number(val('kitVol'))/100}
}
function gearHint(){
  const sync=val('policy')==='together',rig=current.book?.rig;
  set('policyHint',sync?'边弹边伴奏。'+($('liveKit').checked?'跟随鼓机拍点。':'从设定速度开始，听到稳定起音后跟拍。')+'空格暂停或恢复。':
      ($('continue').checked&&current.loaded?'从第 '+(current.count+1)+' 轮接下去。':'从第一轮开始。')+(val('pacing')==='manual'?'按空格交棒。':'等你留出空隙后回应。'));
  set('sessionHint',rig?.learning?'个人库将学习现场演奏'+(rig.keep?'并保存你的原声。':'，仅保存特征。'):'本场不会新增个人资料。'+
      '勾选保留合奏后可以回听，导出后文件会留在本机。')
}
function syncKit(){
  const k=kitOptions();
  $('liveKit').checked=k.enabled;
  set('kitSummary',$('pattern').selectedOptions[0].textContent+' · '+k.bpm+' BPM');
  set('drumLabel',k.enabled?'鼓机 · '+k.bpm:'鼓机');
  $('beatMeter').lastElementChild.hidden=k.style==='waltz';
  gearHint()
}
function stopDrums(){
  clearTimeout(kitTimer);++kitTicket;cancelAnimationFrame(kitFrame);
  if(kitSource){kitSource.stop();kitSource.disconnect();kitSource=null}
  qa('#beatMeter i').forEach(x=>x.classList.remove('now'));
  set('auditionDrums','开始练习')
}
async function startDrums(){
  stopDrums();const ticket=kitTicket,k=kitOptions();
  set('auditionDrums','停止练习');
  try{
    if(!kitContext){
      kitContext=new (window.AudioContext||window.webkitAudioContext)();
      kitOutput=kitContext.createGain();kitOutput.connect(kitContext.destination)
    }
    await kitContext.resume();
    const blob=await request('drums?style='+k.style+'&bpm='+k.bpm,undefined,true);
    const buf=await kitContext.decodeAudioData(await blob.arrayBuffer());
    if(ticket!==kitTicket)return;
    kitSource=kitContext.createBufferSource();kitSource.loop=true;kitSource.buffer=buf;
    kitOutput.gain.value=kitOptions().volume;kitSource.connect(kitOutput);
    kitStart=kitContext.currentTime;kitSource.start(kitStart);
    const lamps=qa('#beatMeter i');
    function blink(){
      const beat=Math.floor((kitContext.currentTime-kitStart)*k.bpm/60)%(k.style==='waltz'?3:4);
      lamps.forEach((lamp,i)=>lamp.classList.toggle('now',i===beat));
      kitFrame=requestAnimationFrame(blink)
    }
    blink()
  }catch(e){if(ticket===kitTicket){stopDrums();set('drumHint',e.message)}}
}
function adjustKit(){
  syncKit();clearTimeout(kitTimer);
  if($('auditionDrums').textContent==='停止练习')kitTimer=setTimeout(startDrums,180)
}
event('auditionDrums',()=>$('auditionDrums').textContent==='停止练习'?stopDrums():startDrums());
for(const id of ['openDrums','kitSetup'])event(id,()=>{player.pause();syncKit();$('kit').showModal()});
$('kit').onclose=()=>{stopDrums();syncKit()};
$('policy').onchange=gearHint;
$('pattern').onchange=adjustKit;
$('speedDial').oninput=()=>{$('bpm').value=val('speedDial');adjustKit()};
$('bpm').onchange=()=>{$('speedDial').value=$('bpm').value=kitOptions().bpm;adjustKit()};
$('withKit').onchange=syncKit;
$('liveKit').onchange=()=>{$('withKit').checked=$('liveKit').checked;syncKit()};
$('kitVol').oninput=()=>{
  set('kitLevel',val('kitVol')+'%');
  if(kitOutput)kitOutput.gain.setTargetAtTime(kitOptions().volume,kitContext.currentTime,.015)
};
$('drumGain').oninput=()=>{
  $('kitVol').value=val('drumGain');$('kitVol').oninput();
  request('drum-gain',{volume:kitOptions().volume}).catch(e=>notify(e.message,true))
};
event('tapTempo',()=>{
  const at=performance.now();
  if(at-taps.at(-1)>1650)taps=[];
  taps=[...taps.slice(-5),at];
  if(taps.length>=2){
    const spans=taps.slice(1).map((v,i)=>v-taps[i]).sort((a,b)=>a-b);
    $('bpm').value=Math.round(60000/spans[Math.floor(spans.length/2)]);$('bpm').onchange()
  }
});
// Local personal library. A page reload reflects the server-side selection.
let selectedBook=null,bookTimer,bookBusy=false,bookPage=0;
function bookStatus(book){
  if(!book)return;
  const rig=book.rig;
  set('bookLabel',rig?rig.player+' · '+rig.guitar:'个人音乐库');
  $('openBook').title=rig?rig.player+' · '+rig.guitar+(rig.learning?' · 正在学习':' · 暂停学习'):'个人音乐库';
  if(current)current.book=book
}
function releaseClip(e){
  e.pause();if(e.src)URL.revokeObjectURL(e.src);e.removeAttribute('src');e.load()
}
async function playClip(e,path,dialog){
  player.pause();releaseClip(e);
  const id=String(Number(e.dataset.ticket||0)+1);e.dataset.ticket=id;
  const blob=await request(path,undefined,true);
  if(!dialog.open||e.dataset.ticket!==id)return;
  e.hidden=false;e.src=URL.createObjectURL(blob);await e.play()
}
event('replay',async()=>{
  $('replayDialog').showModal();
  try{await playClip($('replayAudio'),'replay',$('replayDialog'))}
  catch(e){$('replayDialog').close();notify(e.message,true)}
});
$('replayDialog').onclose=()=>releaseClip($('replayAudio'));
const rigAudio=$('rigAudio'),rigDialog=$('rigDialog');
event('rigCompare',async()=>{
  player.pause();stopDrums();$('rigSwitch').hidden=rigAudio.hidden=true;
  set('rigDetail','正在用同一句原声准备对照…');rigDialog.showModal();
  const rounds=current.personal_tone.rounds;
  try{
    await playClip(rigAudio,'audio?track=rig-test&rev='+current.revision,rigDialog);
    if(!rigDialog.open)return;
    $('rigSwitch').hidden=false;
    set('rigDetail','按顺序播放原声、只听本轮、加上此前 '+rounds+' 段原琴。')
  }catch(e){if(rigDialog.open)set('rigDetail',e.message)}
});
rigDialog.onclose=()=>releaseClip(rigAudio);
for(const b of qa('[data-rigpos]'))b.onclick=()=>{
  if(Number.isFinite(rigAudio.duration)){rigAudio.currentTime=Number(b.dataset.rigpos)*rigAudio.duration/3;rigAudio.play().catch(()=>{})}
};
rigAudio.ontimeupdate=()=>{
  for(const b of qa('[data-rigpos]'))pressed(b,Math.floor(3*rigAudio.currentTime/rigAudio.duration)===Number(b.dataset.rigpos))
};
function bookInfo(text,error=false){
  set('bookInfo',text);$('bookInfo').classList.toggle('error',error)
}
async function refreshLibrary(){
  clearTimeout(bookTimer);
  const b=await request('library?page='+bookPage);
  if(!$('songbook').open)return;
  selectedBook=b;bookStatus(b);
  const rig=b.rig,stats=b.stats;
  $('rig').replaceChildren(new Option('访客 · 不读取或写入习惯','0'));
  for(const r of b.rigs)$('rig').add(new Option(r.player+' · '+r.guitar+'　'+r.total+' 段',r.id));
  $('musicians').replaceChildren(...[...new Set(b.rigs.map(r=>r.player))].map(x=>new Option(x,x)));
  $('rig').value=rig?.id||0;$('rigPane').hidden=!rig;
  bookInfo(b.pending?'还有 '+b.pending+' 段正在分析…':b.note);
  if(b.pending)bookTimer=setTimeout(()=>refreshLibrary().catch(e=>bookInfo(e.message,true)),650);
  if(!rig)return;
  const pages=Math.max(1,Math.ceil(b.rigs.find(r=>r.id===rig.id).total/50));
  if(bookPage>=pages){bookPage=pages-1;return refreshLibrary()}
  $('bookPages').hidden=pages===1;$('bookPrev').disabled=!bookPage;$('bookNext').disabled=bookPage>=pages-1;
  set('bookPage',(bookPage+1)+' / '+pages);
  $('matchRig').checked=!!rig.matching;
  $('learn').checked=!!rig.learning;$('keepAudio').checked=!!rig.keep;$('learnImports').checked=!!rig.imports;
  $('keepAudio').disabled=$('learnImports').disabled=!rig.learning;
  const summary=['乐手习惯 · '+stats.phrases+' 段'];
  if(stats.bpm)summary.push('常用速度 '+stats.bpm+' BPM');
  if(stats.gate!=null)summary.push('持音占比 '+stats.gate+'%');
  summary.push('音色参考 · '+stats.matched+' 段'+(stats.family?' '+instruments[stats.family]:''));
  const c=stats.comparison||{rounds:0,touches:0,positions:0};
  summary.push('原琴对照 · '+c.rounds+' 段 / '+c.touches+' 次起音');
  if(c.positions&&stats.family==='electric')summary.push('采到 '+c.positions+' 个弦位');
  set('toneProgress',!rig.matching?'已关闭历史校正。开启后可使用已有对照。':
    c.rounds<2?'还需 '+(2-c.rounds)+' 段有效演奏才会开始逐轮校正。每段至少弹三个清楚的音，同一段只算一次。':
    '校正会参考最近的有效对照。接句后可点「听音色对照」比较同一乐句。');
  set('learnedStats',summary.join('　'));
  set('bookSpace','全库原声 '+(b.used/1048576).toFixed(1)+' / '+Math.round(b.limit/1048576)+' MB。满后仅存特征，不覆盖旧录音。');
  const list=$('bookItems');list.replaceChildren();
  if(!b.items.length)list.textContent='还没有录音。开始现场合奏或开启导入学习。';
  for(const item of b.items){
    const entry=document.createElement('div'),body=document.createElement('div'),name=document.createElement('b'),detail=document.createElement('small');
    name.textContent=item.title+' · '+item.seconds+' 秒';
    detail.textContent=item.stamp.slice(5,16)+' · '+(item.reason||(item.paired?'已对照原琴':'已记录习惯'))+(item.playable?'':' · 仅特征');
    body.append(name,detail);entry.append(body);
    const button=(text,fn)=>{
      const el=document.createElement('button');el.textContent=text;el.onclick=fn;entry.append(el)
    };
    if(item.playable){
      if(item.compare)button('补做对照',()=>{bookInfo('正在用这段原声补做对照…');editBook('compare',{item:item.id})});
      button('原声',()=>playClip($('libraryAudio'),'original?rig='+rig.id+'&item='+item.id,$('songbook')).catch(e=>bookInfo(e.message,true)));
      button('再接句',()=>{
        $('songbook').close();run('聆听库中原声',()=>request('revisit',{...options(),rig:rig.id,item:item.id}))
      })
    }
    button('移除',()=>confirmAction('移除这次演奏？','删除这段库内原声和特征，并重新计算习惯。已导出的文件会保留。',()=>editBook('erase',{item:item.id})));
    list.append(entry)
  }
}
async function editBook(action,data={}){
  if(bookBusy)return;
  bookBusy=true;
  try{
    const switching=['create','select','delete'].includes(action);
    releaseClip($('libraryAudio'));$('libraryAudio').hidden=true;
    const r=await request('book',{rig:selectedBook?.rig?.id,...data,action});
    accept(r,switching);
    if(switching){
      bookPage=0;
      $('newRig').open=false;$('continue').checked=false;$('instrument').value='';
      $('musician').value=r.book.rig?.player||'';tabSet('library');await poll(true)
    }
    await refreshLibrary()
  }catch(e){bookInfo(e.message,true)}
  finally{bookBusy=false}
}
function switchRig(action,data){
  const proceed=()=>editBook(action,data);
  if(current.history?.some(t=>!t.exported&&!t.source)||live.recorded&&!live.saved_session||current.locked){
    $('rig').value=selectedBook?.rig?.id||0;
    confirmAction('切换演奏资料？','切换会清空本场接句、临时录音和音色锁定。个人库与已导出的文件会保留。',proceed)
  }else proceed()
}
for(const [id,offset] of [['bookNext',1],['bookPrev',-1]])event(id,()=>{
  bookPage+=offset;refreshLibrary().catch(e=>bookInfo(e.message,true))
});
event('openBook',async()=>{
  bookPage=0;
  player.pause();$('songbook').showModal();
  try{
    await refreshLibrary();
    $('newRig').open=!selectedBook.rigs.length;$('musician').value=selectedBook.rig?.player||''
  }catch(e){bookInfo(e.message,true)}
});
$('songbook').onclose=()=>{releaseClip($('libraryAudio'));$('libraryAudio').hidden=true;clearTimeout(bookTimer)};
$('rig').onchange=()=>switchRig('select',{rig:Number(val('rig'))});
$('createRig').onsubmit=e=>{e.preventDefault();switchRig('create',{player:val('musician'),guitar:val('instrument')})};
for(const id of ['learn','keepAudio','learnImports','matchRig'])$(id).onchange=()=>editBook('settings',{
  learning:$('learn').checked,keep:$('keepAudio').checked,imports:$('learnImports').checked,matching:$('matchRig').checked
});
event('resetTone',()=>confirmAction('重置这把琴的音色？','将从后续演奏重新积累音色。录音和演奏习惯会保留。',()=>editBook('forget')));
event('deleteRig',()=>confirmAction('删除当前吉他分组？','删除该组全部库内原声和学习记录，并清空本场临时录音。其他分组和已导出文件会保留。',()=>editBook('delete')));
syncKit();
boot();
