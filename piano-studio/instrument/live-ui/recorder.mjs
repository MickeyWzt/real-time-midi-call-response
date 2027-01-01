// Measure actual note lifetimes, independent of the scrolling display and its tempo.
export class Recorder {
  constructor(settings, onDraft, clock = () => performance.now()) {
    this.settings=settings; this.onDraft=onDraft; this.clock=clock;
    this.pending=new Set(); this.recording=false; this.armed=false;
  }
  arm() {this.armed=true; this.down=false;}
  time(){return Math.max(0,Math.round(this.clock()-this.origin));}
  full(){
    return this.recording&&(this.time()>=1800000||this.take.notes.length>=20000||this.take.pedals.length>=3999);
  }
  start(p,v,ai) {
    if(!this.armed||this.full())return;
    if(!this.recording){
      this.origin=this.clock();
      this.take={...this.settings(),notes:[],pedals:this.down?[{t:0,down:true}]:[]};
      this.recording=true;
    }
    const n={p,v:Math.min(127,Math.max(1,Math.round(v))),ai:!!ai,t:this.time(),d:1};
    this.take.notes.push(n);this.pending.add(n);
    return (tail=0,cancel=false)=>{
      if(!this.recording)return;
      const d=Math.max(1,this.time()-n.t+Math.round(tail));
      if(this.pending.delete(n))n.d=d;
      else if(cancel)n.d=Math.min(n.d,d);
    };
  }
  pedal(down){
    if(!this.armed||this.full()||down===this.down)return;
    this.down=down;
    if(this.recording)this.take.pedals.push({t:this.time(),down});
  }
  stop(){
    this.armed=false;
    if(!this.recording)return;
    const end=Math.min(1800000,this.time());
    for(const n of this.pending)n.d=Math.max(1,end-n.t);
    for(const n of this.take.notes)n.d=Math.max(1,Math.min(end-n.t,n.d));
    if(this.down)this.take.pedals.push({t:end,down:false});
    this.pending.clear();this.recording=false;
    this.onDraft({...this.take,...this.settings()});
    this.take=null;
  }
}
