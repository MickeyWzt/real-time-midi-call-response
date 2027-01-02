import {createSetup,setupLanguage,takeIntent} from './model-setup.mjs';
import {startMetrics,modelEvents} from './metrics.mjs';
import {Recorder} from './recorder.mjs';
import {createLibrary} from './library.js';
import { PianoEngine } from "../../../integrations/motif-dialogue-web/browser/src/audio/PianoEngine";
import { BrowserModel } from "../../../integrations/motif-dialogue-web/browser/src/model/BrowserModel";
import { canChooseFolder } from "../../../integrations/motif-dialogue-web/browser/src/model/localFiles";
import { modelBytes } from "../../../integrations/motif-dialogue-web/browser/src/model/modelCache";
import { parseMidiMessage } from "../../../integrations/motif-dialogue-web/browser/src/input/midiMessages";
import { LiveSession } from "../../../live-ui/session";

const instrument = new PianoEngine("./piano/grand");
const model = new BrowserModel(false);
let muted = false, oct = 3, running = false, demoing = false, click = false, sustain = false;
let beat = 0, last = 0, tapTime = 0, msg, device, base = 48;
let demoQueue = [], demoCall = [], demoStart = 0, demoEnd = 0;
let modelTask,setup;
// Only a player pressing a key can start a measured call. Demo, loop and
// replay use the same engine but never arm the next response.
let playerCall=false,awaitingReply=false;


let notes=[[0,2,6],[0,5,6],[0,9,6],[7,12,1],[8,14,3],[11,12,1],[12,9,3.7],[16,7,4],[16,11,4],[16,14,4],[21,16,1.7],[23,17,1],[24,19,5],[30,17,1.7],[32,16,6],[32,12,6],[32,7,6],[39,14,1],[40,12,3.8],[44,9,2],[46,7,1.5],[48,4,7],[48,9,7],[48,12,7],[56,16,3.8],[60,14,2],[62,12,1.6],[64,9,4.9],[64,5,4.9],[70,12,1.7],[72,14,3],[75,16,1],[76,17,4],[80,19,3.6],[84,17,1.7],[86,16,1.7],[88,14,4],[88,11,4],[94,12,1.8],[96,16,3],[99,19,1],[100,21,2],[102,19,1.7],[104,16,5],[104,12,5],[110,14,1.65],[112,12,6],[112,9,6],[120,7,2],[122,5,2],[124,4,4]]
const $=s=>document.getElementById(s),ctx=$('roll').getContext('2d'),blue='#365ce9',red='#ed6753',now=()=>performance.now(),held=new Map,voices=new Set

const example=()=>notes.map(([t,p,d])=>({t:t/4,p:p+48,d:d/4,ai:t>=64}))
let events=example(),preview=true
function toast(s){$('toast').textContent=s;clearTimeout(msg);msg=setTimeout(()=>$('toast').textContent='',1800)}

const keys='awsedftgyhujkolp;',labels=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
function keyboard(){let whites='',blacks='',n=0;for(let i=0;i<48;i++){let p=oct*12+i,b=labels[i%12].length>1,s=(keys[i-12]||'').toUpperCase()||(i%12===0?'C'+(p/12-1):'');let h='<div data-p="'+p+'" class="'+(b?'black':'')+'" style="left:'+(n*100/28-1.07)+'%">'+s+'</div>';if(b)blacks+=h;else{whites+=h;n++}}$('piano').innerHTML=whites+blacks}
function update(s){$('state').textContent=s;$('state').style.color=s==='Replying'?red:s==='Listening'?blue:'var(--ink)';$('main').classList.toggle('active',running);$('main').setAttribute('aria-label',$('main').title=running?'Stop':'Start')}

function light(){let m=new Map;for(let v of voices)if(!v.tick)m.set(v.p,v.ai?'reply':'hit');for(let k of $('piano').children)k.classList.toggle('hit',m.get(+k.dataset.p)==='hit'),k.classList.toggle('reply',m.get(+k.dataset.p)==='reply')}


function boot() {
  instrument.unlock().catch(() => toast("Allow audio playback to play the piano"));
}
function volume() {
  $("value").textContent = $("vol").value;
  $("dial").style.setProperty("--pos", ($("vol").value * 2.8) + "deg");
  instrument.setLevels(muted ? 0 : $("vol").value / 100, $("level").value / 100);
}

const session = new LiveSession({
  prime: (notes, variant) => model.prime(notes, variant),
  async generate(...args) {
    awaitingReply=playerCall&&metrics.event('attempt');
    playerCall=false;
    await ensureModel();
    return model.generate(...args);
  }
}, {
  play: note => {
    const e = { p: note.midi, t: beat, d: note.duration * tempo() / 60, ai: true };
    events.push(e);
    const firstReply=awaitingReply&&!session.looping;
    awaitingReply=false;
    return sound(e, note.velocity, firstReply);
  },
  status: label => update(model.snapshot().phase === "loading" ? "Loading" : label),
  failure: error => {
    if(awaitingReply)metrics.event('error');
    awaitingReply=false;
    update("AI paused");
    toast(error);
    $("panel").hidden = false;
  },
  changed: syncTransport
});

function syncTransport() {
  $("loop").classList.toggle("on", session.looping);
  $("loop").setAttribute("aria-pressed", String(session.looping));
  $("replay").disabled = !session.canReplay || held.size > 0 || demoing;
  $("quick").disabled = $("model").disabled = !session.canSelect || held.size > 0 || demoing;
}
function available() {
  return model.storage === "file" || model.storage === "launcher" || model.snapshot().bytes === modelBytes;
}
function modelState() {
  trackModel(model.snapshot());
  setup?.render();
  const { phase, bytes, message } = model.snapshot();
  const busy = ["checking", "downloading", "loading"].includes(phase);
  const source = model.storage;
  const percent = Math.floor(100 * bytes / modelBytes);
  const where = { launcher: "Local launcher", file: "Local file", permission: "Allow access", cache: "Browser cache" }[source];
  const labels = {
    checking: "Checking this device…", downloading: "Downloading · " + percent + "%",
    loading: "Loading AMT Small…", ready: where + " · Ready", error: message,
    idle: available() ? where + " · Found" : bytes ? "Paused · " + percent + "%" : "Choose your AMT Small folder or file, or download once."
  };
  $("storage").textContent = labels[phase];
  $("folder").hidden = !canChooseFolder() || available();
  $("folder").textContent = source === "permission" ? "Allow access" : "Find folder";
  $("pick").hidden = available();
  $("folder").disabled = $("pick").disabled = busy;
  $("activate").hidden = phase === "ready" || source === "permission";
  $("activate").disabled = phase === "checking" || phase === "loading";
  $("activate").textContent = phase === "downloading" ? "Pause" : available() ? "Load model" :
    bytes ? "Resume download" : "Download 512 MB";
  $("forget").hidden = !["file", "permission"].includes(source) || busy;
  if (running && !demoing && !session.busy) {
    if (phase === "ready") update("Listening");
    if (phase === "loading") update("Loading");
    if (phase === "downloading") update(percent + "%");
  }
}
function ensureModel() {
  if (modelTask) return modelTask;
  modelTask = model.activate().finally(() => { modelTask = undefined; });
  return modelTask;
}
function loadModel() {
  ensureModel().catch(error => {
    if (error.name === "AbortError") return;
    if (!setup?.isOpen()) $("panel").hidden = false;
    if (running) update("AI paused");
    toast(model.snapshot().message || error.message);
  });
}
function modelReady() {
  if (available()) {
    if (model.snapshot().phase !== "ready") loadModel();
    return true;
  }
  return false;
}
const recorder = new Recorder(()=>({
  bpm:Math.round(tempo()),variant:session.variant,timbre:instrument.timbre,
  level:Number($("level").value), delay:Number($("delay").value)
}),take=>library.captured(take));
function sound(e, velocity, firstReply=false) {
  const finish = recorder.start(e.p,velocity,e.ai);
  const key = Symbol();
  const voice = {
    p: e.p, ai: e.ai,
    release(pedal = 0) {
      finish?.(instrument.timbre === "piano" ? pedal : 0);
      instrument.noteOff(key, instrument.timbre === "piano" ? pedal : 0);
      voices.delete(voice);
      light();
    },
    cancel() {
      finish?.(0,true);
      instrument.cancel(key);
      voices.delete(voice);
      light();
    }
  };
  voices.add(voice);
  const attack=instrument.noteOn(e.p, velocity, key, e.ai);
  if(firstReply)attack.then(()=>{
    if(voices.has(voice)&&instrument.ready&&!muted&&Number($('vol').value)>0&&Number($('level').value)>0)
      metrics.event('reply');
  },()=>metrics.event('error'));
  attack.catch(() => toast("Audio unavailable"));
  light();
  return voice;
}
// Keep both hands on the roll, even when a bass note and the upper voice
// are farther apart than the original three-octave preview.
function visibleRows(left) {
  let lo = Infinity, hi = -Infinity;
  for (const e of events) {
    if (e.t + e.d < left) continue;
    lo = Math.min(lo, e.p);
    hi = Math.max(hi, e.p);
  }
  if (lo < base || (hi > base + 35 && lo >= base + 12)) {
    base = Math.max(0, Math.floor(lo / 12) * 12 - 6);
  }
  return Math.max(24, 12 * Math.ceil((hi - base) / 12));
}
function start(demo = false) {
  stop();
  boot();
  recorder.arm();
  running = true;
  preview = false;
  demoing = demo;
  historyNotes = [];
  marks = [];
  show("");
  events = [];
  base = demo ? 48 : oct * 12 + 6;
  beat = 0;
  last = now();
  const ai = modelReady();
  if (demo) {
    // Only the blue call is scripted. The selected model generates the reply.
    demoStart = last / 1000;
    const seconds = 60 / tempo();
    demoCall = example().filter(e => !e.ai).map(e => ({
      midi: e.p, velocity: e.t % 4 === 0 ? 80 : 94,
      start: demoStart + e.t * seconds, end: demoStart + (e.t + e.d) * seconds
    }));
    demoQueue = [...demoCall];
    demoEnd = Math.max(...demoCall.map(n => n.end));
  }
  update(demo ? "Demo" : !ai ? "Piano only" : model.snapshot().phase === "ready" ? "Listening" : "Loading");
  syncTransport();
  draw();
}
function stop() {
  playerCall=awaitingReply=false;
  running = demoing = false;
  demoQueue = demoCall = [];
  session.stop();
  recorder.stop();
  held.clear();
  instrument.panic();
  voices.clear();
  setSustain(false);
  update("Ready");
  syncTransport();
  light();
}
function press(id, p, velocity = 92) {
  if (held.has(id)) return;
  if (!running || demoing) start();
  const e = { p, t: beat, d: .12, ai: false };
  metrics.event('play');
  if (available()) {
    if(!session.looping)playerCall=true;
    session.down(id, p, velocity);
  }
  else if (model.snapshot().phase !== "downloading") update("Piano only");
  events.push(e);
  recognize(e);
  held.set(id, {e, voice: sound(e, velocity)});
  syncTransport();
}
function release(id) {
  const k = held.get(id);
  if (!k) return;
  k.e.d = Math.max(.12, beat - k.e.t);
  k.voice.release();
  held.delete(id);
  session.up(id);
  syncTransport();
}
function advanceDemo(seconds) {
  while (demoQueue.length && demoQueue[0].start <= seconds) {
    const note = demoQueue.shift();
    const e = { p: note.midi, t: beat, d: (note.end - note.start) * tempo() / 60, ai: false };
    const voice = sound(e, note.velocity);
    voice.until = note.end;
    events.push(e);
  }
  for (const voice of voices) if (voice.until <= seconds) voice.release();
  if (seconds < demoEnd) return;
  demoing = false;
  for (const [i, name] of ["Dm7","G7","Cmaj7","Am7"].entries()) marks.push({name, u: i * 4});
  if (modelReady()) session.submit(demoCall);
  else {
    update("Piano only");
    $("panel").hidden = false;
    toast("Load AMT Small to hear the reply");
  }
  syncTransport();
}
function frame() {
  if (running) {
    if (recorder.full()) {
      stop();
      toast("Take limit reached · Save this take before playing again");
      requestAnimationFrame(frame);
      return;
    }
    const n = now(), b = beat;
    beat += (n - last) * tempo() / 60000;
    last = n;
    if (click && Math.floor(b) !== Math.floor(beat)) instrument.click(beat % 4 < 1);
    for (const {e} of held.values()) e.d = Math.max(.12, beat - e.t);
    if (demoing) advanceDemo(n / 1000);
    events = events.filter(e => e.t + e.d > beat - 40);
    draw();
  }
  requestAnimationFrame(frame);
}


function tempo(){return Math.max(40,Math.min(220,+$('bpm').value||112))}
let historyNotes=[],marks=[]
function show(name,note=false){$('kind').textContent=note?'Note':'Chord';$('name').textContent=name||'—'}
function chord(ps){
let a=[...new Set(ps.map(p=>p%12))];
for(let [suffix,ints] of [['maj7',[0,4,7,11]],['m7',[0,3,7,10]],['7',[0,4,7,10]],['m7♭5',[0,3,6,10]],['dim7',[0,3,6,9]],['6',[0,4,7,9]],['m6',[0,3,7,9]],['add9',[0,2,4,7]],['m',[0,3,7]],['',[0,4,7]],['dim',[0,3,6]],['aug',[0,4,8]],['sus4',[0,5,7]],['sus2',[0,2,7]]])
if(a.length===ints.length)for(let n of a)if(ints.every(i=>a.includes((n+i)%12)))return labels[n]+suffix;return ''}
function recognize(e){
let t=now(),down=[...held.values()].map(k=>k.e.p).concat(e.p).sort((a,b)=>a-b)
historyNotes=historyNotes.filter(k=>t-k.t<1650);historyNotes.push({p:e.p,t})
let name=chord(down),ns=historyNotes.map(k=>k.p)
if(!name&&down.length<3)for(let n of [4,3])if(ns.length>=n&&(name=chord(ns.slice(-n))))break
show(name||labels[e.p%12]+(Math.floor(e.p/12)-1),!name)
if(name){let u=Math.floor(e.t/4)*4;marks=marks.filter(m=>m.u!==u&&m.u>=u-40);marks.push({name,u})}}
function theme(d){document.body.classList.toggle('dark',d);$('theme').setAttribute('aria-pressed',d);try{localStorage.mdDark=d?'1':'0'}catch{}}
try{theme(localStorage.mdDark!=='0')}catch{}
$('theme').onclick=()=>{theme(!document.body.classList.contains('dark'));draw()}
function draw(){let c=$('roll'),w=c.clientWidth,h=c.clientHeight,r=devicePixelRatio||1;if(c.width!==Math.round(w*r)||c.height!==Math.round(h*r)){c.width=Math.round(w*r);c.height=Math.round(h*r)}ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);let bars=w<680?4:8,span=bars*4,t=preview?(bars===4?10.4:26.36):beat,left=Math.max(0,Math.floor(t/4)-bars+1)*4,x=34,dx=(w-x-2)/span,top=55,bottom=h-28,rows=visibleRows(left),dy=(bottom-top)/rows
function box(x,y,w,h,color,rad=0){ctx.fillStyle=color;ctx.beginPath();ctx.roundRect(x,y,w,h,rad);ctx.fill()}
function text(x,y,str,color,font){ctx.fillStyle=color;ctx.font=font;ctx.textAlign='center';ctx.fillText(str,x,y)}
let dark=document.body.classList.contains('dark'),ink=dark?'#eef1f8':'#191b20',mut=dark?'#a0a8b4':'#747985',line=dark?'#242528':'#f1f2f5',major=dark?'#393b40':'#dfe2e7';
for(let i=0;i<bars;i++){let u=left+i*4,X=x+i*dx*4,active=t>=u&&t<u+4;
if(active)box(X,top,dx*4,bottom-top,dark?'#202124':'#f7f7f8')
let name=(preview||demoing)?['Dm7','G7','Cmaj7','Am7'][i%4]:marks.findLast(m=>m.u===u)?.name||'';if(active&&(preview||demoing))show(name);
text(X+dx*2,33,name,active?ink:mut,'500 '+(w<680?'15':'19')+'px Helvetica Neue,Arial,sans-serif');text(X+9,top-8,String(u/4+1).padStart(2,'0'),mut,'10px monospace')}
for(let j=0;j<=rows;j++){let y=bottom-j*dy;box(x,y,w-x,1,(base+j)%12?line:major);if(!((base+j)%12))text(13,y+4,'C'+((base+j)/12-1),mut,'12px monospace')}
for(let i=0;i<=span;i++){let X=x+i*dx;box(X,top,1,bottom-top,i%4?line:major);if(i<span)box(X+dx/2-2,h-10,4,4,Math.floor(t-left)===i?red:i%4?'#dddde4':'#989aa4',2)}
ctx.save();ctx.beginPath();ctx.rect(x,top-6,w-x,bottom-top+12);ctx.clip();for(let e of events)box(x+(e.t-left)*dx+1,bottom-(e.p-base)*dy-4,Math.max(6,e.d*dx-2),Math.min(10,dy*.85),e.ai?(dark?'#ff836f':red):(dark?'#719aff':blue),Math.min(3,dy*.3));ctx.restore()
let X=x+(t-left)*dx;box(X,top,1.4,bottom-top,ink);text(X,top+3,'▼',ink,'11px sans-serif')}

$("main").onclick = () => running ? stop() : start();
$("demo").onclick = () => start(true);
$("loop").onclick = () => {
  if (!session.canLoop) return toast("Wait for a complete reply first");
  session.toggleLoop();
};
function selectModel(variant) {
  session.select(variant);
  $("quick").value = $("model").value = variant;
  if (running) update(model.snapshot().phase === "ready" ? "Listening" : "Piano only");
}
$("quick").replaceChildren(...Array.from($("model").options, option => option.cloneNode(true)));
selectModel(session.variant);
$("model").onchange = () => selectModel($("model").value);
$("quick").onchange = () => {
  selectModel($("quick").value);
  if (session.canReplay) $("replay").click();
};
$("delay").onchange = () => session.delayMs = Number($("delay").value) || null;
$("replay").onclick = () => {
  boot();
  $("panel").hidden = true;
  playerCall=awaitingReply=false;
  session.replay();
};
$("timbre").onchange = () => instrument.timbre = $("timbre").value;
$("vol").oninput = $("level").oninput = volume;
$("mute").onclick = () => {
  muted = !muted;
  volume();
  $("mute").classList.toggle("on", muted);
};
$("gear").onclick = () => $("panel").hidden = !$("panel").hidden;
$("clear").onclick = () => {
  stop();
  events = [];
  marks = [];
  show("");
  preview = false;
  beat = 0;
  draw();
  $("panel").hidden = true;
};
$("met").onclick = () => {
  click = !click;
  $("met").classList.toggle("on", click);
  if (click && !running) start();
};
$("folder").onclick = async () => {
  boot();
  await model.connectFile();
  if (model.storage === "file") loadModel();
};
$("pick").onclick = () => $("weights").click();
$("weights").onchange = event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    model.useFile(file);
    loadModel();
  } catch (error) {
    $("storage").textContent = error.message;
  }
};
$("forget").onclick = () => {
  stop();
  model.release();
  model.disconnectFile();
};
$("activate").onclick = () => {
  if (model.snapshot().phase === "downloading") {
    model.release();
    if (running) update("Piano only");
    return;
  }
  boot();
  loadModel();
};


$('tap').onclick=()=>{let t=now();if(tapTime&&t-tapTime>270&&t-tapTime<1500)$('bpm').value=Math.round(60000/(t-tapTime));tapTime=t}
$('bpm').onchange=()=>$('bpm').value=tempo()
$('expand').onclick=()=>{document.body.classList.toggle('focus');resizeSplit()}
$('fold').onclick=()=>{$('piano').hidden=!$('piano').hidden;$('fold').lastElementChild.style.transform=$('piano').hidden?'rotate(180deg)':'';resizeSplit()}
for(let [k,d] of [['minus',-1],['plus',1]])$(k).onclick=()=>{oct=Math.max(1,Math.min(6,oct+d));$('oct').textContent=oct;keyboard();light()}

function setSustain(down) {
  recorder.pedal(down);
  sustain = down;
  instrument.setSustain(down);
  $("sus").classList.toggle("on", down);
  $("sus").textContent = down ? "Sustain ■" : "Sustain □";
}
$("sus").onclick = () => {
  if (!running) start();
  setSustain(!sustain);
};
$("piano").onpointerdown = event => {
  if (!event.target.dataset.p) return;
  event.preventDefault();
  $("piano").setPointerCapture(event.pointerId);
  press(event.pointerId, +event.target.dataset.p);
};
window.onpointerup = window.onpointercancel = event => release(event.pointerId);
window.onkeydown = event => {
  if (setup?.isOpen() || library.isOpen() || event.target.closest("dialog") || event.target.matches("input,textarea,[contenteditable=true]")) return;
  if (event.key === "Escape") {
    stop();
    $("panel").hidden = true;
    return;
  }
  if (event.target.matches("input[type=number]") || event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
  const i = keys.indexOf(event.key.toLowerCase());
  if (i >= 0) {
    event.preventDefault();
    press(event.code, (oct + 1) * 12 + i);
  }
};
window.onkeyup = event => release(event.code);
function onMidi({data}) {
  const note = parseMidiMessage(data);
  if (!note) return;
  // Allow the release of keys and pedals held when a dialog opened.
  if ((setup?.isOpen() || library.isOpen()) &&
      (note.type === "note-on" || (note.type === "sustain" && note.down))) return;
  if (note.type === "sustain") {
    if (note.down && !running) start();
    return setSustain(note.down);
  }
  const id = "m" + note.channel + "-" + note.midi;
  if (note.type === "note-off") return release(id);
  if (held.has(id)) release(id);
  press(id, note.midi, note.velocity);
}
function detachMidi() {
  if (device) device.onmidimessage = device.onstatechange = null;
  device = undefined;
  stop();
}
$("source").onchange = async () => {
  detachMidi();
  if (!$("source").selectedIndex) return;
  try {
    boot();
    const midi = await navigator.requestMIDIAccess();
    if (!$("source").selectedIndex) return;
    device = [...midi.inputs.values()].find(port => port.state !== "disconnected");
    if (!device) throw Error();
    device.onmidimessage = onMidi;
    device.onstatechange = () => {
      if (device?.state !== "disconnected") return;
      detachMidi();
      $("source").selectedIndex = 0;
      toast("MIDI disconnected · Keyboard active");
    };
    toast(device.name || "MIDI connected");
  } catch {
    $("source").selectedIndex = 0;
    toast("MIDI unavailable · Keyboard active");
  }
};
window.onblur = () => {
  for (const id of held.keys()) release(id);
};
document.onvisibilitychange = () => { if (document.hidden) stop(); };


const divider=$('divider'), piano=$('piano'),roll=$('roll')
let ratio=0,drag=null
try{ratio=Number(localStorage.getItem('mdSplit'))||0}catch{}
function resizeSplit(px){
 if(!piano.offsetHeight)return draw()
 const total=piano.offsetHeight+roll.offsetHeight,min=72,max=Math.max(min,total-150)
 if(px!==undefined)ratio=Math.max(min,Math.min(max,px))/total
 piano.style.height=ratio?Math.round(Math.max(min,Math.min(max,total*ratio)))+'px':''
 for(const [k,v] of Object.entries({min,max,now:piano.offsetHeight}))divider.setAttribute('aria-value'+k,v)
 divider.setAttribute('aria-valuetext',piano.offsetHeight+' pixels')
 draw()
}
function saveSplit(){try{localStorage.setItem('mdSplit',String(ratio))}catch{}}
function resetSplit(){ratio=0;resizeSplit();saveSplit()}
divider.onpointerdown=e=>{
 if(e.button!==0||drag)return
 divider.setPointerCapture(e.pointerId)
 drag={id:e.pointerId,y:e.clientY,h:piano.offsetHeight}
 document.body.classList.add('sizing')
}
divider.onpointermove=e=>{if(drag?.id===e.pointerId)resizeSplit(drag.h+drag.y-e.clientY)}
divider.onlostpointercapture=e=>{if(drag?.id===e.pointerId){drag=null;document.body.classList.remove('sizing');saveSplit()}}
divider.ondblclick=resetSplit
divider.onkeydown=e=>{
 if(e.key==='Enter')return resetSplit()
 const step=e.shiftKey?32:8
 const h={ArrowUp:piano.offsetHeight+step,ArrowDown:piano.offsetHeight-step,Home:0,End:Infinity}[e.key]
 if(h!==undefined){e.preventDefault();resizeSplit(h);saveSplit()}
}
window.onresize=()=>resizeSplit()

const library=createLibrary({
  stop:()=>{stop(); $("panel").hidden=true;}, toast,
  instrument, volume, muted:()=>muted,
  settings(t){
    selectModel(t.variant); $("bpm").value=t.bpm;
    $("timbre").value=instrument.timbre=t.timbre;
    $("delay").value=t.delay;session.delayMs=t.delay||null;
    $("level").value=t.level;volume();
  },
  display(take){
    events=take.notes.map(n=>({t:n.t*take.bpm/60000,p:n.p,d:n.d*take.bpm/60000,ai:n.ai}));
    marks=[];preview=false;base=Math.min(48,Math.max(0,Math.min(...take.notes.map(n=>n.p))-2));
    beat=0; show("");draw();
  }
});
const metrics=startMetrics({studio:true,lang:setupLanguage(navigator.language),resize:()=>requestAnimationFrame(()=>resizeSplit())});
const trackModel=modelEvents(metrics.event,modelBytes);
// Finish account or library flows first, including a return from Google.
let setupIntent;
try { setupIntent=takeIntent(sessionStorage); } catch {}
setup=createSetup({
  metrics,trigger:$('ai-setup'),
  inspect(){
    const {phase,bytes,message}=model.snapshot();
    return {phase,bytes,error:message,size:modelBytes,available:available(),permission:model.storage==='permission'};
  },
  activate:()=>$('activate').onclick(),
  connect:()=>$('folder').onclick(),
  openFile(file){
    boot();
    model.useFile(file);
    loadModel();
  },
  finish:()=>{boot();$('panel').hidden=true;}
});
function offerSetup(){
  if(library.isOpen()||setup.isOpen()||running||held.size||model.snapshot().phase==='checking')return;
  if(!available()&&setupIntent)setup.show(setupIntent);
  else setup.offer();
  setupIntent=null;
}
$('library').addEventListener('close',offerSetup);
model.subscribe(modelState);
modelState();
model.inspect().then(() => {
  if (running && available()) loadModel();
  else offerSetup();
});
instrument.preload().then(ok => {
  if (!ok) toast("Some samples unavailable · Using backup sounds");
}).catch(() => toast("Piano will load on first use"));
volume();
syncTransport();
keyboard();
resizeSplit();
document.fonts.ready.then(draw);
frame();
