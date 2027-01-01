import {encodeMidi} from '../../lib/midi.mjs';

const $=id=>document.getElementById(id);
const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const clock=ms=>Math.floor(Math.ceil(ms/1000)/60)+':'+String(Math.ceil(ms/1000)%60).padStart(2,'0');
const variants={peer:'Custom',crd:'CRD · V9',original:'Original',jazz:'Jazz'};
const cacheKey='music-dialogue-draft-v1';
const pad=n=>String(n).padStart(2,'0');
function titleNow(){
  const d=new Date();
  return 'Piano · '+d.toLocaleDateString('en',{month:'short',day:'numeric'})+' · '+pad(d.getHours())+'.'+pad(d.getMinutes());
}
function download(bytes,title) {
  const url=URL.createObjectURL(new Blob([bytes],{type:'audio/midi'}));
  const a=document.createElement('a');a.href=url;a.download=title.replace(/[^\p{L}\p{N} ._-]/gu,'_')+'.mid';
  document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function details(take){
  let duration=0,ai=0;
  for(const n of take.notes){duration=Math.max(duration,n.t+n.d);if(n.ai)ai++}
  for(const p of take.pedals)duration=Math.max(duration,p.t);
  return {duration,ai,human:take.notes.length-ai,...take};
}
function summary(t){
  return '<div class="md-meta">'+clock(t.duration)+' &nbsp; · &nbsp; '+t.bpm+' BPM &nbsp; · &nbsp; '+variants[t.variant]+'</div>'+
   '<div class="md-legend"><span>You &nbsp;'+t.human+'</span><span>AI &nbsp;'+t.ai+'</span></div>';
}
const privacy='<a href="/privacy" target="_blank" rel="noopener">Privacy &amp; data</a>';
const button=(action,label,cls='')=>'<button type="button" class="'+cls+'" data-action="'+action+'">'+label+'</button>';
const actions=(...content)=>'<div class="md-actions">'+content.join('')+'</div>';
const input=(name,value,max)=>'<label class="md-field">'+name+'<input id="md-name" maxlength="'+max+'" required autocomplete="off" value="'+escape(value)+'"></label>';
const submit=label=>'<button class="primary" type="submit">'+label+'</button>';

const names={google:'Google',wechat:'WeChat',phone:'Phone'};
const icons={
  google:'<path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.76h3.57c2.09-1.92 3.27-4.75 3.27-8.09Z"/><path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.76c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84A11 11 0 0 0 12 23Z"/><path fill="#FBBC05" d="M5.84 14.09A6.6 6.6 0 0 1 5.49 12c0-.73.13-1.43.35-2.09V7.07H2.18A10.9 10.9 0 0 0 1 12c0 1.78.43 3.46 1.18 4.93l3.66-2.84Z"/><path fill="#EA4335" d="M12 5.36c1.62 0 3.06.56 4.2 1.64l3.15-3.15C17.45 2.08 14.97 1 12 1a11 11 0 0 0-9.82 6.07l3.66 2.84c.87-2.62 3.3-4.55 6.16-4.55Z"/>',
  wechat:'<g fill="#07c160" fill-rule="evenodd"><path d="M8.72 2C4.42 2 1 4.91 1 8.49c0 2.02 1.09 3.82 2.81 5L3 16l2.94-1.47a9.2 9.2 0 0 0 2.69.46C8.43 11 11.9 7.82 16.39 7.8 16 4.5 12.7 2 8.72 2ZM5.2 6.45a1.06 1.06 0 1 1 2.12 0 1.06 1.06 0 1 1-2.12 0Zm5 0a1.06 1.06 0 1 1 2.12 0 1.06 1.06 0 1 1-2.12 0Z"/><path d="M16.42 9c3.63 0 6.58 2.46 6.58 5.51 0 1.72-.94 3.27-2.43 4.29l.66 2.2-2.51-1.32a7.78 7.78 0 0 1-2.3.34c-3.64 0-6.58-2.46-6.58-5.51S12.78 9 16.42 9Zm-3.1 3.83a.93.93 0 1 0 1.86 0 .93.93 0 1 0-1.86 0Zm4.3 0a.93.93 0 1 0 1.86 0 .93.93 0 1 0-1.86 0Z"/></g>',
  phone:'<g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><rect x="5.7" y="1.8" width="12.6" height="20.4" rx="2.6"/><path d="M11 18.8h2"/></g>'
};

// Load the anti-abuse challenge only after someone chooses SMS.
let turnstileLoad;
function loadTurnstile(){
  if(window.turnstile)return Promise.resolve(window.turnstile);
  if(!turnstileLoad)turnstileLoad=new Promise((resolve,reject)=>{
    const script=document.createElement('script');
    script.src='https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';
    script.async=true;
    const failed=()=>{clearTimeout(timeout);script.remove();turnstileLoad=null;reject(Error('Verification could not load.'))};
    const timeout=setTimeout(failed,15000);
    script.onload=()=>{clearTimeout(timeout);if(window.turnstile)resolve(window.turnstile);else failed()};
    script.onerror=failed;
    document.head.append(script);
  });
  return turnstileLoad;
}

export function createLibrary(player){
  const modal=$('library'),body=$('library-content'),error=$('lib-error');
  let me=null,draft=null,active=null,intent='library',stopPlaying=null,formHandler=null;
  let busy=false,removeChallenge=null,sessionRequest=0;
  function cache(){
    try {
      if(draft)sessionStorage.setItem(cacheKey,JSON.stringify(draft));else sessionStorage.removeItem(cacheKey);
      return true;
    }catch{return false}
  }
  function captured(take){
    draft={id:crypto.randomUUID(),take,title:titleNow(),owner:me?.scope||null};
    $('save-take').classList.add('unsaved');
    if(!cache())player.toast('Draft in memory only. Download MIDI before leaving.');
  }
  function forget(){
    draft=null;cache();$('save-take').classList.remove('unsaved');
  }
  async function api(path,method='GET',value){
    const headers={};
    if(me?.scope)headers['X-MD-Account']=me.scope;
    if(value!==undefined)headers['Content-Type']='application/json';
    const res=await fetch('/api/'+path,{method,headers,body:JSON.stringify(value),cache:'no-store',credentials:'same-origin',redirect:'error',signal:AbortSignal.timeout(20000)});
    if(res.ok&&path.endsWith('/midi'))return res.arrayBuffer();
    const data=await res.json();
    if(!res.ok)throw Object.assign(Error(data.error||'Please try again.'),{status:res.status});
    return data;
  }
  function fail(e){
    error.textContent=e.name==='TimeoutError'||e.name==='TypeError'?'Could not reach the library. Check your connection and try again.':e.message;
    error.hidden=false;
  }
  async function run(fn){
    if(busy)return;
    busy=true;error.hidden=true;modal.setAttribute('aria-busy','true');
    try{await fn()}catch(e){fail(e)}
    finally{busy=false;modal.removeAttribute('aria-busy')}
  }
  function show(title,html,handler){
    removeChallenge?.();
    stopPlaying?.();formHandler=handler;error.hidden=true;
    $('library-heading').textContent=title;
    body.innerHTML=handler?'<form>'+html+'</form>':html;
    if(!modal.open)modal.showModal();
    modal.scrollTop=0;
    if($('md-name'))$('md-name').focus();
  }
  function close(){
    removeChallenge?.();
    if(modal.open)modal.close();
    stopPlaying?.();active=null;
    body.innerHTML='';formHandler=null;
  }
  modal.addEventListener('cancel',e=>{e.preventDefault();if(!busy)close()});
  $('close-library').onclick=()=>{if(!busy)close()};
  modal.addEventListener('click',e=>{
    if(e.target!==modal||busy)return;
    const r=modal.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)close();
  });
  function refreshHeader(){
    const label=me?.profile?.alias||(me?.signedIn?'Join':'Sign in');
    $('account').firstElementChild.textContent=label;
    $('account').title=me?.profile?'Account · '+label:'Sign in or register';
    $('account').setAttribute('aria-label',$('account').title);
  }
  async function session(){
    const request=++sessionRequest;
    const fresh=await api('session');
    if(request!==sessionRequest)return;
    // An expired session has no scope. Only a confirmed account switch discards the take.
    if(draft?.owner&&fresh.scope&&draft.owner!==fresh.scope)forget();
    me=fresh;refreshHeader();
  }
  function canUseDraft(){
    return draft&&(!draft.owner||draft.owner===me?.scope);
  }
  function local(){
    return canUseDraft()?button('local','Download MIDI'):'';
  }
  function signOut(){
    return me.signOut?'<a href="'+escape(me.signOut)+'" target="_top" data-out>Sign out</a>':button('logout','Sign out');
  }
  function providers(link){
    const rows=Object.keys(names).filter(key=>me.providers?.includes(key)&&!me.linked?.includes(key)).map(key=>{
      const label=key==='phone'?(link?'Link phone number':'Continue with phone'):(link?'Link ':'Continue with ')+names[key];
      return button(key,'<svg aria-hidden="true" viewBox="0 0 24 24">'+icons[key]+'</svg><span>'+label+'</span>','md-provider');
    });
    return rows.length?'<div class="md-methods">'+rows.join('')+'</div>':'';
  }
  function connections(){
    if(me.signIn)return '';
    const linked=Object.keys(names).filter(key=>me.linked?.includes(key)).map(key=>names[key]);
    const options=providers(true);
    return '<div class="md-divider"></div><h3>Sign-in methods</h3>'+
      (linked.length?'<p class="md-linked">Connected · '+linked.join(' · ')+'</p>':'')+
      (options?'<p class="md-small">Link another way to open this library. Only use accounts you own. Separate libraries stay separate.</p>'+options:'');
  }
  function rememberIntent(){
    try{
      if(draft&&!cache())throw Error();
      sessionStorage.setItem('md-intent',intent);
    }catch{
      if(draft)throw Error('This browser cannot keep the draft during sign-in. '+(canUseDraft()?'Download your take first.':'Enable tab storage and try again.'));
    }
  }
  async function start(provider){
    rememberIntent();
    const {url}=await api('auth/start','POST',{provider,link:!!me.profile});
    const destination=new URL(url);
    const origin=provider==='google'?'https://accounts.google.com':'https://open.weixin.qq.com';
    if(destination.origin!==origin)throw Error('Could not open '+names[provider]+'. Try again.');
    window.top.location.href=destination.href;
  }
  function challenge(){
    const box=$('md-challenge'),send=body.querySelector('[type="submit"]'),status=$('md-challenge-status');
    let widget,token='';
    send.disabled=true;
    removeChallenge=()=>{
      removeChallenge=null;token='';
      if(widget!==undefined)window.turnstile.remove(widget);
    };
    const failed=()=>{
      if(!box.isConnected||!modal.open)return;
      token='';send.disabled=true;
      status.hidden=false;
      status.textContent='The security check could not load. Check your connection, then go back and try again.';
    };
    loadTurnstile().then(service=>{
      if(!box.isConnected||!modal.open)return;
      status.hidden=true;
      widget=service.render(box,{
        sitekey:me.turnstileKey,action:'sms',size:box.clientWidth<300?'compact':'flexible',
        theme:document.body.classList.contains('dark')?'dark':'light','response-field':false,
        callback:value=>{if(box.isConnected&&modal.open){token=value;send.disabled=false;status.hidden=true}},
        'expired-callback':()=>{token='';send.disabled=true},
        'error-callback':failed
      });
    }).catch(failed);
    return ()=>{
      if(!token)throw Error('Complete the security check to send a code.');
      const result=token;token='';send.disabled=true;
      return result;
    };
  }
  function phoneForm(value=''){
    const link=!!me.profile;
    show(link?'Link your phone':'Sign in with phone',
      '<label class="md-field">Mobile number<input id="md-phone" type="tel" autocomplete="tel" inputmode="tel" dir="ltr" maxlength="32" required placeholder="+1 415 555 0123" aria-describedby="md-phone-tip" value="'+escape(value)+'">'+
      '<small id="md-phone-tip">Include + and your country code, such as +86, +44 or +1.</small></label>'+
      '<label class="md-accept md-consent"><input type="checkbox" required><span>I agree to receive one SMS code from Music Dialogue. Standard message and data rates may apply. <a href="/privacy" target="_blank" rel="noopener">Privacy &amp; SMS terms</a></span></label>'+
      '<div id="md-challenge-status" class="md-small" role="status">Loading security check…</div><div id="md-challenge"></div>'+
      actions(submit('Send code'),button('backToAuth','Back')),async()=>{
        const phone=$('md-phone').value.normalize('NFKC').trim().replace(/[\s().-]/g,'').replace(/^00/,'+');
        if(!/^\+[1-9]\d{4,14}$/.test(phone)){
          $('md-phone').focus();
          throw Error('Include the country code and number, for example +44 7700 900123.');
        }
        const turnstile=takeToken();
        try{await api('auth/send','POST',{phone,link,turnstile,consent:true})}
        catch(e){phoneForm(phone);throw e}
        verifyForm(phone,link);
      });
    const takeToken=challenge();
    $('md-phone').focus();
  }
  function verifyForm(phone,link){
    show('Check your phone',
      '<p>Enter the SMS code sent to <bdi>'+escape(phone)+'</bdi>.</p>'+
      '<label class="md-field">Verification code<input id="md-code" type="text" autocomplete="one-time-code" inputmode="numeric" dir="ltr" required maxlength="12"></label>'+
      actions(submit(link?'Verify and link':'Verify code'),button('otherNumber','Edit number or resend')),async()=>{
        const code=$('md-code').value.normalize('NFKC').replace(/\s/g,'');
        if(!/^\d{4,10}$/.test(code))throw Error('Enter the 4 to 10 digits from your text message.');
        await api('auth/verify','POST',{phone,code,link});
        await open(intent);
      });
    body.querySelector('[data-action="otherNumber"]').onclick=e=>{
      e.stopPropagation();if(!busy)phoneForm(phone);
    };
    $('md-code').focus();
  }
  function auth(){
    const locked=draft&&!canUseDraft();
    const msg=locked?'Your session expired. Sign in with the same account in this tab to recover your take before recording another one.':
      intent==='save'&&draft?'Your take stays in this tab while you sign in. Confirm its name before uploading.':'Keep a private library and open your performances on any device.';
    if(!me.signedIn){
      if(!me.signIn){
        const options=providers(false);
        if(!options)return show('Play as a guest','<p>Account sign-in is unavailable right now. '+(locked?msg:'You can still play and download MIDI on this device.')+'</p>'+
          actions(button('close','Return to piano','primary'),local(),button('retry','Try again'))+'<p class="md-small">'+privacy+'</p>');
        return show('Sign in or register','<p>'+msg+'</p>'+options+
          (canUseDraft()?actions(local()):'')+'<p class="md-small">New here? Choose a display name after signing in. You can also play and export MIDI as a guest. '+privacy+'</p>');
      }
      return show('Sign in or register','<p>'+msg+'</p><p>Use your ChatGPT account. On your first visit, choose a name for Music Dialogue.</p>'+
        actions('<a id="md-login" class="primary" target="_top" href="'+escape(me.signIn)+'">Continue with ChatGPT</a>',local())+
        '<p class="md-small">You can also play and export MIDI as a guest. '+privacy+'</p>');
    }
    const identity=me.email||names[me.provider]||'a verified account';
    const stored=me.signIn?'site ID':'sign-in identifier';
    show('Create your account','<p>Signed in with '+escape(identity)+'</p>'+input('Display name','',32)+
      '<label class="md-accept"><input type="checkbox" required><span>I agree to store my '+stored+' and display name for this library. Only takes I save are uploaded. '+privacy+'</span></label>'+
      actions(submit('Create account'),signOut()),async()=>{
        await api('account','POST',{alias:$('md-name').value.trim(),accept:true});
        await session();await route();
      });
  }
  function profile(){
    show('Your account',(me.email?'<p>'+escape(me.email)+'</p>':'')+input('Display name',me.profile.alias,32)+
      actions(submit('Save changes'),button('library','My library'),signOut())+connections()+
      '<div class="md-divider"></div>'+actions(privacy,button('removeAccount','Delete account','danger'))+
      '<p class="md-small">Signing out clears the unsaved take in this tab. Download or save it first.</p>',async()=>{
        await api('account','PATCH',{alias:$('md-name').value.trim()});
        await session();close();player.toast('Account updated');
      });
  }
  async function route(){
    if(!me?.profile)return auth();
    if(intent==='save'&&draft)return save();
    if(intent==='account')return profile();
    return list();
  }
  async function open(what){
    player.stop();intent=what;
    if(what==='save'&&!draft){
      return show('Save a take','<p>Play a few notes on the piano, your computer keyboard or a MIDI controller. Choose Save to finish the take.</p><p class="md-small">The opening piano roll is a preview. Your first note starts a fresh take.</p>'+actions(button('close','Start playing','primary'),button('library','My library')));
    }
    show('Music Dialogue','<p>Opening your library…</p>');
    try{await session()}catch(e){
      show('Library unavailable','<p>Your performance stays on this device.</p>'+actions(local(),button('retry','Try again')));throw e;
    }
    return route();
  }
  function save(){
    if(!canUseDraft())return list();
    const t=details(draft.take);
    show('Save to my library',summary(t)+input('Title',draft.title,80)+
      '<p>Only you can open this take. Both MIDI parts, pedal events and studio settings will sync to your account.</p>'+
      actions(submit('Save privately'),local())+'<p class="md-small">No audio or model files are uploaded. '+privacy+'</p>',async()=>{
        const title=$('md-name').value.trim();
        draft.title=title;draft.owner=me.scope;cache();
        try{
          await api('works','POST',{title,id:draft.id,take:draft.take});
        }catch(e){
          if(e.status!==401)throw e;
          me=null;refreshHeader();
          return open('save');
        }
        forget();
        await list(true);
      });
  }
  async function list(saved=false){
    intent='library';active=null;
    let result;
    try{result=await api('works')}catch(e){
      // A failed read must never invite another write or act on a cleared draft.
      show(saved?'Take saved':'Library unavailable',
        (saved?'<p class="md-success" role="status">Saved to your private library.</p><p>Could not refresh your library.</p>':'')+
        actions(button('library','Retry library','primary'),button('close','Return to piano')));
      if(!saved)throw e;
      return;
    }
    const {works,limit}=result;
    show('My library','<div class="md-line"><span>'+escape(me.profile.alias)+' · '+works.length+' / '+limit+' private takes</span>'+button('account','Account')+'</div>'+
      (saved?'<p class="md-success" role="status">Saved to your private library.</p>':'')+
      (canUseDraft()?'<div class="md-draft"><div>Unsaved take <small> · This tab</small></div>'+button('save','Save','primary')+'</div>':'')+
      (!works.length?'<div class="md-empty"><strong>Your first take starts at the keys.</strong><p>Play the piano, then choose Save. Both parts will appear here together.</p>'+button('close','Open the piano','primary')+'</div>':
      '<div class="md-list">'+works.map(w=>'<div class="md-line md-item">'+
      '<button data-work="'+w.id+'"><span class="md-title">'+(w.starred?'★ &nbsp;':'')+escape(w.title)+'</span><small>'+new Date(w.created).toLocaleDateString()+' · '+clock(w.duration)+' · '+variants[w.variant]+' · '+w.bpm+' BPM</small></button>'+
      '<button class="md-star" aria-label="'+(w.starred?'Unfavorite':'Favorite')+'" aria-pressed="'+!!w.starred+'" data-star="'+w.id+'">'+(w.starred?'★':'☆')+'</button></div>').join('')+'</div>'));
  }
  function detail(){
    const w=active;
    show(w.title,summary(w)+'<div class="md-roll"><canvas id="md-preview" aria-label="Recorded MIDI timeline"></canvas><i id="md-cursor"></i></div>'+
      actions(button('play','Play','primary'),button('download','Download MIDI'),button('restore','Open in studio'))+
      '<div class="md-divider"></div>'+actions(button('library','My library'),button('rename','Rename'),button('remove','Delete','danger')));
    const canvas=$('md-preview'),ctx=canvas.getContext('2d'),ns=w.take.notes;
    canvas.width=1056;canvas.height=212;
    const pitches=ns.map(n=>n.p),low=Math.min(...pitches)-2,high=Math.max(...pitches)+2;
    for(const n of ns){
      ctx.fillStyle=n.ai?'#ef7560':'#6386f5';
      ctx.fillRect(1056*n.t/w.duration,202-194*(n.p-low)/(high-low),Math.max(4,1056*n.d/w.duration),7);
    }
  }
  function playback(){
    if(stopPlaying)return stopPlaying();
    const w=active,{instrument}=player;
    const old=instrument.timbre,trigger=body.querySelector('[data-action="play"]');
    const cursor=$('md-cursor');
    const queue=[];
    for(const n of w.take.notes){
      const key=Symbol();
      queue.push({t:n.t,fn:()=>instrument.noteOn(n.p,n.v,key,n.ai).catch(()=>stopPlaying?.())},
        {t:n.t+n.d,fn:()=>instrument.noteOff(key)});
    }
    for(const p of w.take.pedals)queue.push({t:p.t,fn:()=>instrument.setSustain(p.down)});
    queue.sort((a,b)=>a.t-b.t);
    instrument.timbre=w.take.timbre;instrument.setLevels(player.muted()?0:Number($('vol').value)/100,w.take.level/100);
    let i=0,timer;
    trigger.textContent='Stop';
    const finish=stopPlaying=()=>{
      clearTimeout(timer);instrument.panic();instrument.timbre=old;player.volume();
      trigger.textContent='Play';cursor.style.left='0%';stopPlaying=null;
    };
    instrument.unlock().then(()=>{
      if(stopPlaying!==finish)return;
      const start=performance.now();
      const tick=()=>{
        const t=performance.now()-start;
        while(i<queue.length&&queue[i].t<=t)queue[i++].fn();
        cursor.style.left=Math.min(100,100*t/w.duration)+'%';
        if(t>w.duration+240)return finish();
        timer=setTimeout(tick,Math.min(24,Math.max(1,(queue[i]?.t??t+24)-t)));
      };
      tick();
    }).catch(e=>{if(stopPlaying===finish){finish();fail(e)}});
  }
  function confirmDelete(account){
    stopPlaying?.();
    const question=account?'Delete your Music Dialogue account?':'Delete this take?';
    const warning=account?'Your profile and every saved performance will be permanently removed from this library. '+(me.signIn?'Your ChatGPT account is unaffected.':'Linked services keep their own accounts.'):'“'+escape(active.title)+'” will disappear from your library on every device.';
    show(question,'<p>'+warning+'</p>'+actions(button(account?'account':'detail','Cancel'),button(account?'destroyAccount':'destroy',account?'Delete my account':'Delete take','danger')));
  }
  const commands={
    close,account:()=>open('account'),library:()=>open('library'),save:()=>open('save'),retry:()=>open(intent),
    google:()=>start('google'),wechat:()=>start('wechat'),phone:()=>phoneForm(),backToAuth:route,
    logout:async()=>{await api('auth/logout','POST',{});forget();location.replace('/')},
    local:()=>{if(canUseDraft())download(encodeMidi(draft.take),draft.title)},
    play:playback,detail,
    restore:()=>{
      stopPlaying?.();player.settings(active.take);player.display(active.take);
      close();player.toast('Take opened · Play to start a new take');
    },
    download:async()=>download(await api('works/'+active.id+'/midi'),active.title),
    rename:()=>show('Rename take',input('Title',active.title,80)+actions(submit('Rename'),button('detail','Cancel')),async()=>{
      const title=$('md-name').value.trim();
      await api('works/'+active.id,'PATCH',{title});active.title=title;detail();
    }),
    remove:()=>confirmDelete(false),removeAccount:()=>confirmDelete(true),
    destroy:async()=>{await api('works/'+active.id,'DELETE',{confirm:true});await list()},
    destroyAccount:async()=>{await api('account','DELETE',{confirm:'DELETE'});forget();location.replace(me.signOut||'/')}
  };
  body.onsubmit=e=>{e.preventDefault();if(formHandler)run(formHandler)};
  body.onclick=e=>{
    const b=e.target.closest('button,a');if(!b)return;
    if(busy){e.preventDefault();return}
    if(b.id==='md-login'){
      try{rememberIntent()}catch(err){e.preventDefault();fail(err)}
    }
    if(b.hasAttribute('data-out'))forget();
    if(b.dataset.action)run(commands[b.dataset.action]);
    if(b.dataset.work)run(async()=>{active=await api('works/'+b.dataset.work);detail()});
    if(b.dataset.star)run(async()=>{await api('works/'+b.dataset.star,'PATCH',{starred:b.getAttribute('aria-pressed')!=='true'});await list()});
  };
  $('save-take').onclick=()=>run(()=>open('save'));
  $('open-library').onclick=()=>run(()=>open('library'));
  $('account').onclick=()=>run(()=>open('account'));
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stopPlaying?.()});
  window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
  try{
    const loaded=JSON.parse(sessionStorage.getItem(cacheKey));
    if(loaded?.take?.notes?.length){
      encodeMidi(loaded.take);draft=loaded;$('save-take').classList.add('unsaved');
    }
  }catch{forget()}
  const params=new URLSearchParams(location.search);
  let target=params.get('open');
  if(params.has('resume')){
    try{target=sessionStorage.getItem('md-intent')||'library';sessionStorage.removeItem('md-intent')}catch{target='library'}
  }
  if(target){
    history.replaceState(null,'','/studio');
    queueMicrotask(()=>run(async()=>{
      await open(['save','account','library'].includes(target)?target:'library');
      if(params.has('resume')&&params.has('authError')){
        const messages={
          expired:'The sign-in request expired. Please start again.',
          linked:'That sign-in method is already connected to another library. The libraries remain separate.',
          cancelled:'Sign-in was cancelled. You can try again or return to the piano.'
        };
        const reason=params.get('authError');
        fail(Error(Object.hasOwn(messages,reason)?messages[reason]:'Sign-in could not be completed. Please try again.'));
      }
    }));
  }else session().catch(()=>{});
  return {captured,isOpen:()=>modal.open};
}
