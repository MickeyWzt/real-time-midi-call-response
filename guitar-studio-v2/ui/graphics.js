'use strict';
// Draw the sample-clock waveform and six-string map entirely on the client.
const mint='#8ad8bb', amber='#f9b67a';
const mono='Consolas, "SFMono-Regular", monospace';
const pitchNames=['C','C♯','D','E♭','E','F','F♯','G','A♭','A','B♭','B'];
const plainNumber=x=>String(x).padStart(2,'0');
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
function stamp(t,digits=1){
  t=Math.max(0,t||0);
  const n=Math.floor(t*10**digits)/10**digits;
  return Math.floor(n/60)+':'+(n%60).toFixed(digits).padStart(digits?digits+3:2,'0');
}
function pen(canvas){
  const w=canvas.clientWidth,h=canvas.clientHeight,scale=window.devicePixelRatio||1;
  if(!w||!h) return [];
  canvas.width=Math.ceil(w*scale); canvas.height=Math.ceil(h*scale);
  const g=canvas.getContext('2d');
  g.scale(scale,scale);
  return [g,w,h];
}
function stroke(g,x,y,x2,y2,color,size=1){
  g.strokeStyle=color;g.lineWidth=size;g.beginPath();g.moveTo(x,y);g.lineTo(x2,y2);g.stroke();
}
function dot(g,x,y,r,color){
  g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();
}
function timeline(r,track) {
  if(!r?.loaded)return {length:0,lanes:[]};
  const old=track==='prior'||track==='legacy';
  const single=['input','reply','legacy'].includes(track);
  const offset=single?0:old?r.legacy_at:r.reply_at;
  const call={start:0,span:r.input_seconds,peaks:r.peaks.input,color:mint,side:'call'};
  const answer={start:offset,span:old?r.legacy_seconds:r.reply_seconds,peaks:old?r.peaks.legacy:r.peaks.reply,
              color:old?'#e4ad87':amber,side:old?'old':'answer'};
  const lanes=track==='input'?[call]:single?[answer]:[call,answer];
  return {lanes,length:lanes.at(-1).start+lanes.at(-1).span};
}
function plot(canvas,tl){
  const [g,w,h]=pen(canvas);
  if(!g)return;
  const seconds=Math.max(tl.length||8,.05);
  const step=[.05,.1,.2,.25,.5,1,2,3,4,5,10,15,20,30,60,120,240].find(d=>d*w/seconds>62)||300;
  const center=Math.round(h*.55)+.5;
  g.font='11px '+mono;g.textAlign='left';g.textBaseline='middle';
  for(let t=0;t<seconds;t+=step/4){
    const x=Math.round(t/seconds*w)+.5;
    const full=Math.abs(t/step-Math.round(t/step))<.001;
    if(full){
      stroke(g,x,23,x,h,'#252c29');
      if(x<w-31){g.fillStyle='#849189';g.fillText(stamp(t,step<1?2:0),x+5,12)}
    }else stroke(g,x,20,x,24,'#343b37');
  }
  stroke(g,0,center,w,center,'#38413c');
  if(!tl.lanes.length)return;
  const top=Math.max(.000001,...tl.lanes.flatMap(l=>l.peaks));
  for(const lane of tl.lanes){
    const a=w*lane.start/seconds,span=w*lane.span/seconds;
    const n=lane.peaks.length;
    if(!span||!n)continue;
    const step=span>175?2.6:1.6, bars=Math.max(1,Math.floor(span/step));
    const unit=span/bars;
    g.fillStyle=lane.color;
    for(let j=0;j<bars;j++){
      let peak=0;
      for(let k=Math.floor(j*n/bars);k<Math.ceil((j+1)*n/bars);k++)peak=Math.max(peak,lane.peaks[k]||0);
      const amp=Math.max(.48,(h-40)*.47*(peak/top)**.74);
      g.fillRect(a+j*unit+.35,center-amp,Math.max(.7,unit-.78),2*amp);
    }
    if(lane.start>0){
      g.setLineDash([3,4]);stroke(g,a,24,a,h,amber+'90');g.setLineDash([]);
      g.fillStyle=amber;g.fillRect(a-2.5,19,5,4)
    }
  }
}
function pathValue(path,time){
  if(!path?.length)return 0;
  if(time<=path[0][0])return path[0][1];
  for(let i=1;i<path.length;i++){
    const [t,d]=path[i],[a,b]=path[i-1];
    if(time<=t)return b+(d-b)*(time-a)/Math.max(.00001,t-a);
  }
  return path.at(-1)[1];
}
function drawFret(canvas,touch,side,elapsed,previous=[]){
  const [g,w,h]=pen(canvas);if(!g)return;
  const color=side==='answer'?amber:mint;
  const labels=['E','B','G','D','A','E'];
  const threads=touch?.strings||[],positive=threads.map(x=>x.fret).filter(n=>n>0);
  const max=Math.max(...positive,0),min=Math.min(...positive,22);
  const visible=Math.max(max-min+1,w>680?15:w>420?12:8);
  const from=max<=visible?1:Math.min(min,Math.max(1,Math.min(23-visible,max-visible+2)));
  const nut=w<420?49:57,edge=w-18;
  const pitch=(edge-nut)/visible;
  const y0=19,dy=(h-53)/5,y1=y0+5*dy;
  const center=f=>f===0?nut-16:nut+pitch*(f-from+.5);
  g.textAlign='center';g.textBaseline='middle';g.font='11px '+mono;
  for(let k=0;k<=visible;k++){
    const x=Math.round(nut+pitch*k)+.5,number=k+from;
    stroke(g,x,y0-6,x,y1+6,k===0&&from===1?'#aeb3ab':'#49504b',k===0&&from===1?3:1);
    if(k===visible)break;
    const px=center(number);
    if([3,5,7,9,15,17,19,21].includes(number))dot(g,px,y0+dy*2.5,3.4,'#3f4841');
    if(number===12||number===24){
      dot(g,px,y0+dy*1.5,3.4,'#4a514e');dot(g,px,y0+dy*3.5,3.4,'#4a514e');
    }
    g.fillStyle='#869088';g.fillText(String(number),px,h-13);
  }
  for(let i=0;i<6;i++){
    const y=y0+i*dy;
    stroke(g,nut-5,y,edge+4,y,'#68706a',.76+i*.23);
    g.fillStyle='#a7aea9';g.fillText(labels[i],16,y)
  }
  const visibleRadius=Math.min(12,dy*.49,pitch*.43);
  function place(note,tm,ghost=false){
    if(note.fret!==0&&(note.fret<from||note.fret>=from+visible))return;
    const x=center(note.fret),y=y0+(note.string-1)*dy;
    const age=tm==null?null:tm-note.offset_ms/1000;
    if(ghost&&age!==null&&(age<0||tm>note.ring_s))return;
    g.globalAlpha=ghost?.3:age!==null&&age<-.001?.25:age!==null&&tm>note.ring_s?.43:1.;
    const d=pathValue(note.path,Math.max(0,tm||0));
    const bend=clamp(d*dy*.32,-dy*.58,dy*.58);
    if(Math.abs(bend)>2)stroke(g,x,y,x,y-bend,color,3);
    dot(g,x,y-bend,visibleRadius+1.5,'#101312');
    dot(g,x,y-bend,visibleRadius,color);
    g.font='600 '+(visibleRadius>=10?12:10)+'px '+mono;
    g.fillStyle='#13251c';g.fillText(pitchNames[note.pitch%12],x,y-bend+.4);
    g.globalAlpha=1
  }
  const taken=new Set(threads.map(t=>t.string));
  if(elapsed!=null)for(const old of previous){
    for(const note of old.strings)if(!taken.has(note.string)){
      place(note,elapsed+touch.start-old.start,true);taken.add(note.string)
    }
  }
  for(const note of threads)place(note,elapsed);
  canvas.setAttribute('aria-label',threads.map(t=>t.string+' 弦 '+t.fret+' 品').join('，')||'六弦指板');
}
