(()=>{const el=id=>document.getElementById(id),audio=el('audio'),go=el('go'),lang=el('lang'),seek=el('seek');
function language(v){document.documentElement.lang=v;lang.textContent=v==='en'?'中文':'English'}
lang.addEventListener('click',()=>language(document.documentElement.lang==='en'?'zh-CN':'en'));
if(new URLSearchParams(location.search).get('lang')==='zh')language('zh-CN');
const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
function update(){const t=audio.currentTime||0,d=Number.isFinite(audio.duration)&&audio.duration>0?audio.duration:171.429;el('now').textContent=clock(t);seek.max=d;seek.value=t;seek.setAttribute('aria-valuetext',clock(t));el('elapsed').setAttribute('width',Math.min(900,900*t/d));go.classList.toggle('playing',!audio.paused);go.setAttribute('aria-pressed',String(!audio.paused))}
const ui=[go,seek.parentNode,el('now').parentNode];
function fallback(){audio.controls=true;ui.forEach(n=>n.hidden=true)}
function play(){audio.play().catch(fallback)}
if(audio.canPlayType('audio/mpeg')&& !audio.error){audio.controls=false;ui.forEach(n=>n.hidden=false)}
go.addEventListener('click',()=>audio.paused?play():audio.pause());
seek.addEventListener('input',()=>{audio.currentTime=Number(seek.value);update()});
for(const k of ['play','pause','timeupdate','loadedmetadata','ended','seeked'])audio.addEventListener(k,update);
audio.addEventListener('error',fallback);update()})();
