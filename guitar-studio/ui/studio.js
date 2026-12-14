"use strict";
const $=id=>document.getElementById(id);
const $$=s=>Array.from(document.querySelectorAll(s));
const auth=document.querySelector('meta[name=guitar-session]').content;
const audio=new Audio();
audio.preload="auto";
const $track=$('track'), wave=$('wave'), ctx=wave.getContext('2d');
const ui={result:null,mode:"answer",pane:"file",side:"answer",busy:false,live:false,playing:false,selected:0,
          id:0,peaks:null,blob:null,loading:false,duration:0,cache:new Map(),online:true};
const modes={answer:"呼应",space:"留白",develop:"展开"};
const labels={pick:"拨弦",strum:"扫弦",damped:"短促闷音",double:"双音","moving-pair":"双音弯音","moving-chord":"和弦内弯音",
              "slide-like":"疑似滑音","bend-like":"连续弯音","vibrato-like":"音高起伏"};
const tip="声音在本机处理。按空格播放，点击波形或指法可以定位。";
const time=t=>String(Math.floor((t||0)/60))+":"+String(Math.floor((t||0)%60)).padStart(2,"0");
function say(text,kind=""){$("caption").textContent=text;$("caption").className="caption "+kind;}
async function api(path,opts,blob=false){
  const config={headers:{"X-Guitar-Session":auth},cache:"no-store"};
  if(opts!==undefined){
    config.method="POST";
    config.body=opts instanceof File?opts:JSON.stringify(opts);
    config.headers["Content-Type"]=opts instanceof File?"application/octet-stream":"application/json";
  }
  const res=await fetch("/api/"+path,config);
  if(blob && res.ok)return await res.blob();
  let data;
  try{data=await res.json();}catch{throw new Error("本机服务暂时无法响应，请重新打开工作室。");}
  if(!res.ok)throw new Error(data.error||"无法完成操作。");
  return data;
}
function displayError(e){say(e.message||"吉他工作室连接中断，请重新启动。","alert");}
function lock(v){
  ui.busy=v;
  for(const node of $$("#examples button,#method button,#drop,#vary,#modes button"))node.disabled=v||ui.live;
  $("save").disabled=v||!ui.result||!!ui.result.saved;
  $("start").disabled=v||(!ui.live&&(!$("input").value||!$("output").value));
  for(const el of $$("#livePane select,#livePane input,#refresh"))el.disabled=v||(ui.live&&el.id!=="gain");
  $("vary").textContent=v?"正在接句…":"换一句";
  $("play").disabled=ui.live||v||!ui.blob;
  $track.disabled=v||ui.live;
  $("restart").disabled=ui.live||v;
  $("loop").disabled=ui.live||v;
}
function active(items,key,value){
  for(const b of items){const yes=b.dataset[key]===value;b.classList.toggle("active",yes);b.setAttribute("aria-pressed",String(yes));}
}
function setMode(mode){
  ui.mode=mode;
  for(const b of $$("#modes button")){const yes=b.dataset.mode===mode;b.classList.toggle("selected",yes);b.setAttribute("aria-pressed",String(yes));}
}
function renderExamples(items){
  const area=$("examples");
  for(const [i,item] of items.entries()){
    const b=document.createElement("button");b.className="demo";b.dataset.id=item.id;
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");svg.setAttribute("viewBox","0 0 30 32");
    for(let j=0;j<6;j++){
      const h=6+Math.round(20*Math.abs(Math.sin((i+1)*.42+j*.71)));
      const p=document.createElementNS(svg.namespaceURI,"path");p.setAttribute("d","M"+(3+4.6*j)+" "+(16-h/2)+"v"+h);
      p.setAttribute("stroke","currentColor");p.setAttribute("stroke-width","2");p.setAttribute("stroke-linecap","round");svg.appendChild(p);
    }
    const s=document.createElement("span"),t=document.createElement("strong"),d=document.createElement("small");
    t.textContent=item.title;d.textContent=item.type+(item.legacy?" · 有上版":"");
    s.append(t,d);b.append(svg,s);b.onclick=()=>selectSample(item.id);area.appendChild(b);
  }
}
function showGesture(index,follow=false){
  const r=ui.result;if(!r)return;
  const notes=r[ui.side];
  index=Math.max(0,Math.min(notes.length-1,index));
  ui.selected=index;
  const e=notes[index];
  if(!e)return;
  const detail=[e.start.toFixed(2)+" 秒",e.name,labels[e.action]||"触弦"];
  if(e.direction)detail.push((e.direction==="down"?"下扫":"上扫")+(ui.side==="call"&&e.direction_confidence<.65?" ?":""));
  if(e.strings.length===1)detail.push(e.strings[0].string+" 弦 "+e.strings[0].fret+" 品");
  const moving=e.strings.filter(s=>s.path?.length).map(s=>{
    const d=s.path.map(p=>p[1]-s.path[0][1]);
    const v=d.reduce((a,b)=>Math.abs(b)>Math.abs(a)?b:a,0);
    return Math.abs(v)>=.25?s.string+" 弦 "+(v>0?"+":"")+v.toFixed(1):null;
  }).filter(Boolean);
  if(moving.length)detail.push(moving.join(" / ")+" 半音");
  $("gesture").textContent=detail.join("  ·  ");
  Array.from($("fret").children).forEach((b,i)=>{
    b.classList.toggle("selected",index===i);
    if(index===i&&follow){
      const box=$("fretWrap");
      if(b.offsetLeft-box.scrollLeft+b.offsetWidth>box.clientWidth||b.offsetLeft<box.scrollLeft)
         box.scrollLeft=b.offsetLeft-box.clientWidth*.45;
    }
  });
}
function pitchLine(points,scale){
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 62 15");
  svg.setAttribute("class","pitch-line");svg.setAttribute("aria-hidden","true");
  const path=document.createElementNS(svg.namespaceURI,"path");
  const total=Math.max(.01,points[points.length-1][0]-points[0][0]);
  const data=points.map(([time,v],j)=>(j?"L":"M")+(1+60*(time-points[0][0])/total).toFixed(1)+
      " "+(7.5-6.1*(v-points[0][1])/scale).toFixed(1));
  path.setAttribute("d",data.join(" "));path.setAttribute("stroke-width","1.5");
  path.setAttribute("fill","none");path.setAttribute("stroke-linejoin","round");
  svg.appendChild(path);return svg;
}
function drawTab(side,index=0){
  if(!ui.result)return;
  $("fretWrap").scrollLeft=0;
  ui.side=side;
  active($$("#which button"),"side",side);
  $("map").classList.toggle("original",side==="call");
  const fret=$("fret");fret.replaceChildren();
  ui.result[side].forEach((e,i)=>{
    const col=document.createElement("button");col.className="hit";
    const curves=e.strings.filter(s=>s.path?.length);
    const scale=Math.max(.5,...curves.flatMap(s=>s.path.map(p=>Math.abs(p[1]-s.path[0][1]))));
    col.classList.toggle("contour",curves.length>0);
    if(e.name.length>=7)col.style.minWidth=Math.max(curves.length?115:76,e.name.length*8+28)+"px";
    const head=document.createElement("em");head.textContent=e.name;
    const dir=document.createElement("b");
    dir.textContent=e.direction?e.direction==="up"?"↑":"↓":e.action!=="pick"?"∿":"";
    head.append(dir);col.append(head);
    for(let n=1;n<=6;n++){
      const cell=document.createElement("div");
      const found=e.strings.find(v=>v.string===n);
      if(found){const dot=document.createElement("span");dot.textContent=found.fret;cell.append(dot);
        if(found.path?.length)cell.append(pitchLine(found.path,scale));
      }
      col.append(cell);
    }
    col.title=e.name+"  "+e.start.toFixed(2)+" s";
    col.setAttribute("aria-label","第 "+(i+1)+" 次，"+e.name);
    col.onclick=async()=>{
      if(ui.live||ui.busy)return;
      try{
        const track=side==="call"?"input":"reply";
        if($track.value!=="dialogue"&&$track.value!==track){$track.value=track;await loadAudio();}
        audio.currentTime=e.start+(side==="answer"&&$track.value==="dialogue"?ui.result.reply_at:0);
        showGesture(i);plot();
      }catch(e){displayError(e);}
    };
    fret.appendChild(col);
  });
  showGesture(index,true);
}
function follow(){
  const r=ui.result;if(!r||$track.value==="legacy")return;
  const t=audio.currentTime;
  const part=$track.value==="reply"||($track.value==="dialogue"&&t>=r.reply_at)?"answer":"call";
  const at=t-(part==="answer"&&$track.value==="dialogue"?r.reply_at:0);
  const index=Math.max(0,r[part].findLastIndex(g=>g.start<=at+.012));
  if(part!==ui.side)drawTab(part,index);
  if(index!==ui.selected)showGesture(index,true);
}
function makePeaks(array){
  // Server supplies canonical interleaved PCM16. This keeps visualization
  // independent of autoplay permissions and audio device configuration.
  const v=new DataView(array);let pos=12,rate=0,channels=1,n=0;
  while(pos+8<=v.byteLength){
    const id=v.getUint32(pos);const size=v.getUint32(pos+4,true);pos+=8;
    if(id===0x666d7420){channels=v.getUint16(pos+2,true);rate=v.getUint32(pos+4,true);}
    if(id===0x64617461){n=size/2;break;}
    pos+=size+(size%2);
  }
  if(!rate||!n)throw new Error("无法读取音轨。");
  const raw=new Int16Array(array,pos,n);
  const peaks=new Float32Array(2304);let hi=1;
  for(let i=0;i<raw.length;i++){
    const j=Math.floor(i*peaks.length/raw.length);
    peaks[j]=Math.max(peaks[j],Math.abs(raw[i]));hi=Math.max(hi,peaks[j]);
  }
  for(let i=0;i<peaks.length;i++)peaks[i]=Math.pow(peaks[i]/hi,.78);
  return {peaks,duration:n/channels/rate};
}
function plot(){
  const w=wave.clientWidth,h=wave.clientHeight,dpr=window.devicePixelRatio||1;
  if(w<=0||h<=0)return;
  if(wave.width!==Math.round(w*dpr)||wave.height!==Math.round(h*dpr)){
    wave.width=Math.round(w*dpr);wave.height=Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const end=ui.duration||1,mid=(h-17)/2,track=$track.value;
  const playhead=audio.currentTime/end*w;
  const tick=[.25,.5,1,2,4,5,10,15,20].find(v=>w*v/end>49)||30;
  ctx.font="10px Consolas, monospace";ctx.textAlign="left";ctx.textBaseline="bottom";
  for(let t=0;t<end;t+=tick){
    const x=w*t/end;
    ctx.fillStyle="#2b322e";ctx.fillRect(x,10,1,h-31);
    const label=t%1===0?time(t):t.toFixed(2).replace(/0$/,"")+"s";
    ctx.fillStyle="#8c9990";if(x+ctx.measureText(label).width+1<w)ctx.fillText(label,x+1,h-2);
  }
  ctx.fillStyle="#48504a";ctx.fillRect(0,mid,w,1);
  if(!ui.peaks||!ui.result)return;
  const aEnd=ui.result.input_seconds, bStart=ui.result.reply_at;
  if(track==="dialogue"){
    const x=aEnd*w/end,z=bStart*w/end;
    ctx.fillStyle="rgba(151,169,156,.05)";ctx.fillRect(x,9,z-x,h-35);
  }
  const spacing=w>600?3.25:2.55;
  for(let x=0;x<w;x+=spacing){
    const t=end*x/w;
    if(track==="dialogue"&&t>=aEnd&&t<bStart)continue;
    const a=Math.floor(x/w*ui.peaks.length),b=Math.ceil((x+spacing)/w*ui.peaks.length);
    let value=0;
    for(let k=a;k<Math.min(b,ui.peaks.length);k++)value=Math.max(value,ui.peaks[k]);
    const height=Math.max(1.,value*(h-39));
    ctx.fillStyle=track==="legacy"?"#c2b6d4":track==="input"||(track==="dialogue"&&t<aEnd)?"#efb06d":"#94d5bc";
    ctx.globalAlpha=x<playhead?.48:.94;ctx.fillRect(x,mid-height/2,spacing-1,height);
  }
  ctx.globalAlpha=1;ctx.fillStyle="#fff8e8";ctx.fillRect(playhead,4,1.3,h-23);
  ctx.beginPath();ctx.moveTo(playhead-4,4);ctx.lineTo(playhead+4,4);ctx.lineTo(playhead,10);ctx.fill();
  $("elapsed").textContent=time(audio.currentTime);
  wave.setAttribute("aria-valuenow",Math.round(100*audio.currentTime/end));
}
function showTitle(){
  const r=ui.result;
  const type=r.source?"示例录音":r.name==="现场吉他"?"现场录音":"我的录音";
  $("source").textContent=type+"  /  "+modes[r.mode]+"  ·  第 "+(r.seed+1)+" 版";
  $("name").textContent=r.name;
  $("tempo").textContent="≈ "+Math.round(r.estimated_bpm)+" BPM";
  $("shape").textContent=r.estimated_key;
  $("aCount").textContent=r.call.length+" 次触弦";
  $("bCount").textContent=r.answer.length+" 次触弦";
  $("legacy").hidden=!r.legacy;
  $("legacy").disabled=!r.legacy;
  $("save").textContent=r.saved?"已保存":"保存这一轮";
  $("save").title=r.saved||"保存在吉他工作室的 takes 目录";
  $$("#examples button").forEach(el=>el.classList.toggle("current",el.dataset.id===r.source));
}
async function loadAudio(){
  const r=ui.result;if(!r)return;
  const k=$track.value, id=++ui.id;
  audio.pause();$("play").disabled=true;
  const cacheKey=r.revision+"_"+k;
  if(!ui.cache.has(cacheKey)){
    const blob=await api("audio?rev="+r.revision+"&track="+k,undefined,true);
    const peaks=makePeaks(await blob.arrayBuffer());
    if(id!==ui.id)return;
    ui.cache.set(cacheKey,{blob,...peaks});
  }
  const item=ui.cache.get(cacheKey);
  if(id!==ui.id)return;
  if(ui.blob)URL.revokeObjectURL(ui.blob);
  ui.blob=URL.createObjectURL(item.blob);audio.src=ui.blob;
  ui.peaks=item.peaks;ui.duration=item.duration;
  $("total").textContent=time(ui.duration);$("elapsed").textContent="0:00";
  document.querySelector("#waveLegend .call").hidden=!["dialogue","input"].includes(k);
  const reply=document.querySelector("#waveLegend .reply");
  reply.hidden=k==="input";reply.style.color=k==="legacy"?"#c2b6d4":"";
  reply.childNodes[1].nodeValue=k==="legacy"?"上版回应 ":"回应 ";
  $("bCount").textContent=k==="legacy"?"上版 AMT 吉他接句":r.answer.length+" 次触弦";
  $("map").hidden=k==="legacy";
  drawTab(k==="input"?"call":"answer");
  $("play").disabled=ui.live||ui.busy;
  plot();
}
async function applyResult(r){
  if(!r||!r.loaded)return;
  ui.result=r;ui.cache.clear();showTitle();setMode(r.mode);
  $track.value="dialogue";await loadAudio();lock(ui.busy);
}
async function change(fn){
  if(ui.busy||ui.live)return;
  audio.pause();lock(true);say("正在辨认触弦并接句…");
  try{await applyResult(await fn());const warning=ui.result?.warning;say(warning||tip,warning?"alert":"");}
  catch(e){if(ui.result)setMode(ui.result.mode);displayError(e);}
  finally{lock(false);}
}
function selectSample(id){return change(()=>api("sample",{id,seed:0,mode:ui.mode}));}
function upload(file){
  if(!file||ui.live||ui.busy)return;
  if(file.size>48*1024*1024){say("录音文件过大，请截取 45 秒内的短句。","alert");return;}
  setPane("file");change(()=>api("upload?name="+encodeURIComponent(file.name)+"&mode="+ui.mode,file));
}
async function play(){
  if(!ui.blob||ui.live||ui.busy)return;
  if(!audio.paused){audio.pause();return;}
  try{if(audio.ended)audio.currentTime=0;await audio.play();}
  catch(e){say("播放失败，请检查系统输出设备。","alert");}
}
function updatePlay(){
  const playing=!audio.paused;
  $("play").setAttribute("aria-label",playing?"暂停":"播放");
  $("playIcon").setAttribute("href",playing?"#sym-pause":"#sym-play");
  if(!playing){cancelAnimationFrame(ui.animation);plot();}
}
function animate(){plot();follow();if(!audio.paused)ui.animation=requestAnimationFrame(animate);}
function seek(x){
  if(!ui.blob||ui.live)return;
  audio.currentTime=Math.min(ui.duration,Math.max(0,x));plot();follow();
}
audio.onpause=updatePlay;
audio.onplay=()=>{updatePlay();cancelAnimationFrame(ui.animation);animate();};
audio.onloadedmetadata=plot;
audio.onended=()=>{updatePlay();plot();};
$("play").onclick=play;
$("restart").onclick=()=>seek(0);
$("loop").onclick=()=>{audio.loop=!audio.loop;$("loop").setAttribute("aria-pressed",String(audio.loop));};
$track.onchange=()=>loadAudio().catch(displayError);
$("file").onchange=e=>{upload(e.target.files[0]);e.target.value="";};
$("drop").onclick=()=>$("file").click();
$("vary").onclick=()=>change(()=>api("vary",{seed:ui.result.seed+1,mode:ui.mode,rev:ui.result.revision}));
$("save").onclick=async()=>{
  try{
    const r=await api("save",{rev:ui.result.revision});ui.result.saved=r.folder;
    $("save").title=r.folder;
    $("save").textContent="已保存";$("save").disabled=true;say("已保存到 "+r.folder,"success");
  }catch(e){displayError(e);}
};
$("help").onclick=()=>$("guide").showModal();
$("close").onclick=()=>$("guide").close();
document.addEventListener("dragover",e=>{e.preventDefault();$("drop").classList.add("over");});
document.addEventListener("dragleave",e=>{if(!e.relatedTarget)$("drop").classList.remove("over");});
document.addEventListener("drop",e=>{e.preventDefault();$("drop").classList.remove("over");upload(e.dataTransfer.files[0]);});
document.addEventListener("keydown",e=>{
  if($("guide").open)return;
  if(e.key==="Escape"&&ui.live){stopLive();return;}
  if(["SELECT","INPUT"].includes(e.target.tagName))return;
  if(e.code==="Space"&&!e.repeat){e.preventDefault();play();}
});
wave.addEventListener("click",e=>seek(ui.duration*e.offsetX/wave.clientWidth));
wave.addEventListener("keydown",e=>{
  if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();seek(audio.currentTime+(e.key==="ArrowRight"?.2:-.2));}
});
new ResizeObserver(plot).observe(wave);
for(const b of $$("#which button"))b.onclick=()=>drawTab(b.dataset.side);
for(const b of $$("#modes button"))b.onclick=()=>{
  if(ui.busy||ui.live||ui.mode===b.dataset.mode)return;
  setMode(b.dataset.mode);
  if(ui.pane==="file"&&ui.result)change(()=>api("vary",{seed:0,mode:ui.mode,rev:ui.result.revision}));
};
for(const b of $$("#method button"))b.onclick=()=>setPane(b.dataset.pane);
function setPane(name){
  if(ui.live)return;
  ui.pane=name;active($$("#method button"),"pane",name);
  $("filePane").hidden=name==="live";$("fileActions").hidden=name==="live";$("livePane").hidden=name!=="live";
  if(name==="live"){audio.pause();refreshDevices();}
  else if(ui.result)setMode(ui.result.mode);
}
async function refreshDevices(){
  if(ui.busy||ui.live)return;
  try{
    const info=await api("devices",{});
    ui.devices=info.devices;
    const select=(el,list)=>{
      const prev=el.value;el.replaceChildren();
      for(const item of list)el.add(new Option(item.host.replace("Windows ","")+" · "+item.name,item.index));
      if([...el.options].some(v=>v.value===prev))el.value=prev;
      if(!list.length)el.add(new Option("未找到设备",""));
    };
    select($("input"),ui.devices.filter(i=>i.kind==="input"));
    const refreshOut=()=>{
      const src=ui.devices.find(i=>i.kind==="input"&&String(i.index)===$("input").value);
      select($("output"),ui.devices.filter(i=>i.kind==="output"&&src&&src.host===i.host&&src.rates.some(a=>i.rates.includes(a))));
      $("channel").options[1].disabled=!(src&&src.channels>1);
      if($("channel").options[1].disabled)$("channel").value="0";
      $("deviceInfo").textContent=src?"请戴耳机并调低音量。开始后才会采集输入，回应期间暂停听琴。":"找不到输入设备。连接声卡后请刷新。";
      lock(false);
    };
    $("input").onchange=refreshOut;refreshOut();
  }catch(e){displayError(e);}
}
$("refresh").onclick=refreshDevices;
$("gate").oninput=()=>{$("gateValue").textContent=$("gate").value+" dB";};
let nextGain=0;
$("gain").oninput=()=>{
  $("gainValue").textContent=$("gain").value+"%";
  if(ui.live){
    clearTimeout(nextGain);
    nextGain=setTimeout(()=>{if(ui.live)api("gain",{gain:Number($("gain").value)/100}).catch(displayError);},40);
  }
};
let pollTimer=0;
function liveState(yes){
  clearTimeout(pollTimer);pollTimer=setTimeout(poll,yes?50:200);
  ui.live=yes;$("livebox").hidden=!yes;$("endPhrase").hidden=!yes;
  $("start").classList.toggle("stop",yes);$("start").textContent=yes?"停止听琴":"开始听琴";
  lock(false);
}
async function stopLive(){
  try{await api("stop",{});liveState(false);say("已停止音频输入。");}
  catch(e){displayError(e);}
}
$("start").onclick=async()=>{
  if(ui.live)return stopLive();
  if(ui.busy)return;
  audio.pause();lock(true);
  try{
    await api("start",{input:Number($("input").value),output:Number($("output").value),channel:Number($("channel").value),
                       mode:ui.mode,gate:Number($("gate").value),pause:Number($("pause").value),gain:Number($("gain").value)/100});
    liveState(true);say("音频输入已开启。按 Esc 随时停止。","success");
    $("wavebox").scrollIntoView({block:"nearest"});
  }catch(e){lock(false);displayError(e);}
};
$("endPhrase").onclick=()=>api("finish",{}).catch(displayError);
async function poll(){
  try{
    const s=await api("status");
    $("local").textContent=ui.live?"现场已开启":"本机运行";$("local").classList.remove("off");
    if(s.state!=="idle"&&!ui.live){setPane("live");liveState(true);}
    if(ui.live){
      if(s.state==="idle"){liveState(false);say("音频输入已停止。");}
      $("livecaption").textContent=({listening:"等待拨弦",playing:"正在听琴",thinking:"正在接句",responding:"正在回应",settling:"准备下一轮",error:"音频已暂停"})[s.state]||"";
      $("endPhrase").disabled=s.state!=="playing";
      $("level").textContent=Math.round(s.level)+" dB  ·  "+s.sr/1000+" kHz";
      const meter=$("meter").firstElementChild;
      meter.style.width=Math.max(0,Math.min(100,(s.level+66)*100/66))+"%";
      meter.style.background=s.level>-4?"#ef917b":"#8fd1b0";
      $("marks").textContent=s.marks.map(m=>m.direction==="下"?"↓":m.direction==="上"?"↑":"•").join(" ");
      if(s.message)say(s.message,"alert");
      else if(s.clipped)say("输入有削波，请降低声卡输入增益。","alert");
      else if(s.takes)say("已接 "+s.takes+" 轮 · 上轮生成 "+Math.round(s.timing.total||0)+" 毫秒 · 音频缓冲警告 "+s.warnings+" 次 · 丢块 "+s.dropped+" 次");
    }
    if(!ui.busy&&s.revision&&s.revision!==ui.result?.revision)await applyResult(await api("result"));
  }catch(e){$("local").textContent="连接中断";$("local").classList.add("off");if(ui.live)displayError(e);}
  clearTimeout(pollTimer);pollTimer=setTimeout(poll,ui.live?80:3600);
}
window.addEventListener("pagehide",()=>{
  if(ui.live)fetch("/api/stop",{method:"POST",headers:{"X-Guitar-Session":auth},keepalive:true}).catch(()=>{});
  if(ui.blob)URL.revokeObjectURL(ui.blob);
});
(async()=>{
  try{
    lock(true);const boot=await api("init");renderExamples(boot.examples);
    lock(false);
    if(boot.result.loaded)await applyResult(boot.result);
    else if(boot.examples.length&&boot.live.state==="idle")await selectSample(boot.examples[0].id);
    if(boot.live.state!=="idle"){setPane("live");liveState(true);}
  }catch(e){lock(false);displayError(e);}
  poll();
})();
