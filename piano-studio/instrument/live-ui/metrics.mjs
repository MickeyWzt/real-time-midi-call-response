// The only two fields allowed to leave the page are a random browser ID and
// one fixed event name. No session cookie, URL path, notes or account data.
const preference='md-analytics-v1', visitorKey='md-visitor-v1';
const uuid=/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i;
const events=new Set(['visit','studio','play','download','complete','ready','attempt','reply','error']);

export function reporter(studio, browser=window) {
  let enabled=false, day=-1;
  const sent=new Set();
  function decision(){
    try {
      const {navigator,localStorage}=browser;
      if(navigator.doNotTrack==='1'||navigator.globalPrivacyControl===true)return 'no';
      return localStorage.getItem(preference);
    } catch {return 'no'}
  }
  function event(name){
    if(!enabled||!events.has(name))return false;
    const today=Math.floor(Date.now()/86400000);
    if(day!==today){sent.clear();day=today}
    if(sent.has(name))return true;
    try {
      if(decision()!=='yes')return false;
      const store=browser.localStorage;
      let visitor=store.getItem(visitorKey);
      if(!uuid.test(visitor)){
        visitor=browser.crypto.randomUUID();
        store.setItem(visitorKey,visitor);
      }
      // A tab may stay open across midnight. Start each new active UTC day
      // with a visit, even if the first action that day is a piano key.
      for(const event of studio?['visit','studio',name]:['visit',name]){
        if(sent.has(event))continue;
        sent.add(event);
        browser.fetch('/api/metrics',{
          method:'POST',mode:'same-origin',credentials:'omit',referrerPolicy:'origin',
          redirect:'error',keepalive:true,headers:{'Content-Type':'application/json'},
          body:JSON.stringify({visitor,event})
        }).catch(()=>{});
      }
      return true;
    } catch {return false}
  }
  function refresh(){
    const value=decision();
    enabled=value==='yes';
    if(enabled)event('visit');
    else sent.clear();
    return value;
  }
  return {event,refresh};
}

// Don't classify a full-cache validation as a download. Resuming a partial
// transfer counts as starting one. Pausing does not count as a failure.
export function modelEvents(event, size){
  let previous, downloading=false;
  return ({phase,bytes})=>{
    if(phase==='downloading'&&previous!=='downloading'){
      downloading=bytes<size&&event('download');
    }
    if(downloading && bytes===size && (phase==='downloading'||phase==='idle')){
      event('complete');
      downloading=false;
    }
    if(phase==='ready'&&previous!=='ready')event('ready');
    if(phase==='error'&&['downloading','loading','ready'].includes(previous))event('error');
    if(phase!=='downloading')downloading=false;
    previous=phase;
  };
}

// One inline control moves into the setup dialog when it is open. It never
// overlays a key, takes focus on arrival or asks again after a decision.
export function startMetrics({studio=false,lang,resize}){
  const host=document.querySelector('[data-md-analytics]');
  if(!host)return {event:()=>false};
  const {event,refresh}=reporter(studio);
  const row=document.createElement('div');
  row.id='md-analytics-choice';
  row.innerHTML='<span><span></span> <a href="/privacy#analytics" target="_blank" rel="noopener"></a></span>'+
    '<div><button type="button"></button><button type="button"></button></div>';
  const [allow,decline]=row.querySelectorAll('button');
  const home=studio?document.querySelector('header'):host.querySelector('header');
  let parent=home;
  function place(dialog,language){
    const mount=dialog||home;
    if(language!==row.lang){
      row.lang=language;
      const zh=language==='zh';
      row.querySelector('span span').textContent=zh?'允许使用随机浏览器编号统计访问和使用情况？不收集乐音。':'Share usage statistics with a random browser ID? No music is sent.';
      row.querySelector('a').textContent=zh?'详情':'Details';
      allow.textContent=zh?'允许':'Allow';
      decline.textContent=zh?'拒绝':'Decline';
    }
    if(parent===mount&&row.isConnected)return;
    parent=mount;
    if(dialog)dialog.append(row);
    else home.after(row);
    resize?.();
  }
  function update(){
    const value=refresh();
    const hidden=value==='yes'||value==='no';
    if(row.hidden!==hidden){row.hidden=hidden;resize?.()}
  }
  function decide(value){
    try {
      localStorage.setItem(preference,value);
      if(value==='no')localStorage.removeItem(visitorKey);
    } catch {row.hidden=true;return}
    update();
  }
  allow.onclick=()=>decide('yes');
  decline.onclick=()=>decide('no');
  window.addEventListener('storage',e=>{
    if(e.key===preference||e.key===null)update();
  });
  window.addEventListener('pageshow',e=>{if(e.persisted)update()});
  update();
  place(null,lang);
  return {event,place};
}
