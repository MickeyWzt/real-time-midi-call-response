// One prompt per browser and site. Acknowledgement is separate from model
// availability. Never trust a preference as proof that the weights are present.
const seenKey='md-amt-intro-v1', intentKey='md-amt-next-v1', langKey='md-amt-lang';
function read(key) { try { return localStorage.getItem(key) } catch { return null } }
function save(key,value) { try { localStorage.setItem(key,value) } catch {} }
export function shouldOffer({phase,available,seen}) {
  return !seen && !available && (phase==='idle'||phase==='error');
}
export function takeIntent(storage,now=Date.now()) {
  try {
    const raw=storage.getItem(intentKey);
    storage.removeItem(intentKey);
    const item=JSON.parse(raw);
    if(item && ['download','file'].includes(item.action) && Number.isFinite(item.time)
      && now>=item.time && now-item.time<60000) return item.action;
  } catch {}
  return null;
}
export function wasSeen(){return read(seenKey)==='yes'}
export function setupLanguage(locale){
  const saved=read(langKey);
  return saved==='en'||saved==='zh' ? saved : /^zh\b/i.test(locale)?'zh':'en';
}

const copy={
  en:{
    title:'Download the model for AI replies',message:'AI replies require AMT Small (512 MB). Download it once in this browser or open your local copy. Without it, you’ll only hear your own playing.',
    download:'Download 512 MB',later:'Play piano only',skip:'Not now',file:'Open a local model',existing:'I already have the model',
    fileTitle:'Open your AMT Small file',fileText:'Select pytorch_model.bin from your device. It stays on this device and won’t be uploaded.',
    choose:'Choose file',other:'Download instead · 512 MB',close:'Close',change:'中文',
    progress:'Downloading AMT Small',pause:'Pause',resume:'Resume download',background:'Continue in background',
    wait:'Keep this tab open. You can play the piano while the download finishes.',loading:'Loading the model…',
    ready:'AI replies are ready',play:'Play at least two notes, then release all the keys. The AI will answer after a short pause.',
    start:'Start playing',permission:'Reconnect AMT Small',permissionText:'Allow this browser to read your saved model file to hear AI replies. No new download is needed.',
    grant:'Allow access',failed:'Model setup paused',retry:'Try again',error:'Check your connection and available browser storage, then try again or open a local model.',
    wrong:'Choose the original 512 MB AMT Small file (pytorch_model.bin).',setup:'Enable AI',load:'Load model',busy:'Checking the file…',
    note:'Runs on your device',resumeText:'Finish downloading AMT Small to hear AI replies. Your saved progress is still here.',
  },
  zh:{
    title:'下载模型，开启 AI 回应',message:'要听到 AI 回应，必须先下载 AMT Small 模型（约 512 MB）。已有模型可以直接打开。没有模型时，只能听到自己的演奏。',
    download:'立即下载 · 512 MB',later:'仅弹钢琴',skip:'暂时跳过',file:'打开本地模型',existing:'我已有模型文件',
    fileTitle:'打开本地模型',fileText:'选择设备上的 AMT Small 文件 pytorch_model.bin。文件只在本机读取，不会上传。',
    choose:'选择模型文件',other:'改为下载 · 512 MB',close:'关闭',change:'English',
    progress:'正在下载 AMT Small',pause:'暂停下载',resume:'继续下载',background:'在后台继续',
    wait:'请保持此页面打开。下载期间可以先弹钢琴，完成后即可使用 AI 回应。',loading:'正在加载模型…',
    ready:'AI 已就绪',play:'连续弹至少两个音，然后松开所有琴键。稍作停顿，就能听到 AI 回应。',
    start:'开始演奏',permission:'重新连接 AMT Small',permissionText:'允许浏览器读取已保存的模型文件，就能使用 AI 回应，无需重新下载。',
    grant:'允许读取',failed:'模型尚未就绪',retry:'重试',error:'请检查网络连接和浏览器存储空间，然后重试，或打开本地模型。',
    wrong:'请选择原版 AMT Small 模型文件 pytorch_model.bin（约 512 MB）。',setup:'开启 AI',load:'加载模型',busy:'正在检查文件…',
    note:'模型在本机运行',resumeText:'已保留下载进度。完成 AMT Small 模型下载后，才能听到 AI 回应。',
  }
};

const icon='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>';

// Both the homepage and deep links use this dialog. Only the Studio owns
// model activation, the audio engine, file selection and the download.
export function createSetup({home=false,metrics,inspect,activate,connect,openFile,finish,trigger}){
  let lang=setupLanguage(navigator.language), fileMode=false, invalid=false, dismissed=false;
  const dialog=document.createElement('dialog');
  dialog.id='md-setup';
  dialog.setAttribute('aria-labelledby','md-setup-title');
  dialog.setAttribute('aria-describedby','md-setup-message');
  dialog.innerHTML=`
    <div class="md-setup-top"><span><img src="/favicon.svg" alt="" width="29" height="29">Music Dialogue</span>
      <button type="button" data-id="lang"></button><button type="button" data-id="close">×</button>
    </div>
    <div class="md-setup-art" aria-hidden="true">
      <svg viewBox="0 0 400 68" preserveAspectRatio="none">
        <path stroke="#719aff" d="M6 46h41M6 60h41M19 32h43M52 40h26M72 18h48M86 47h34M86 60h34M125 10h21M151 21h32M151 34h32M151 53h32"/>
        <path stroke="#ff836f" d="M218 24h27M218 38h40M218 58h40M250 11h18M273 18h28M273 46h28M273 58h28M306 32h20M331 22h24M360 34h34M360 46h34M360 59h34"/>
      </svg><i></i>
    </div>
    <h2 id="md-setup-title"></h2>
    <p id="md-setup-message" role="status"></p>
    <div data-id="meter"><progress max="100"></progress><span></span></div>
    <p data-id="error" role="alert" hidden></p>
    <button data-id="primary" type="button" autofocus></button>
    <button data-id="file" type="button"></button>
    <button data-id="later" type="button"></button>
    <input data-id="input" type="file" hidden>
  `;
  document.body.append(dialog);
  const el=id=>dialog.querySelector('[data-id="'+id+'"]');
  const primary=el('primary'), file=el('file'), later=el('later'), meter=el('meter');
  const title=dialog.querySelector('h2'), message=dialog.querySelector('#md-setup-message');
  const label=(element,text)=>{if(element.textContent!==text)element.textContent=text};
  function render(){
    const t=copy[lang];
    const {phase,bytes,size,available,permission,error}=inspect();
    const percent=Math.min(100,Math.floor(100*bytes/size));
    const fetching=phase==='downloading', busy=phase==='loading'||phase==='checking', ready=phase==='ready';
    const failed=phase==='error', partial=!!bytes&&!available;
    if(trigger){
      trigger.hidden=ready || (available&&!failed&&!busy&&!fetching) || phase==='checking';
      label(trigger,fetching?'AI · '+percent+'%':busy?'AI …':t.setup);
      trigger.title=t.title;
    }
    if(!dialog.open)return;
    dialog.lang=lang;
    metrics?.place?.(dialog,lang);
    el('close').setAttribute('aria-label',t.close);
    label(el('lang'),t.change);
    let heading=t.title,body=t.message,action=t.download;
    if(ready){heading=t.ready;body=t.play;action=t.start}
    else if(fetching){heading=t.progress;body=t.wait;action=t.pause}
    else if(busy){heading=phase==='checking'?t.busy:t.loading;body=t.note;action=heading}
    else if(permission){heading=t.permission;body=t.permissionText;action=t.grant}
    else if(fileMode){heading=t.fileTitle;body=t.fileText;action=t.choose}
    else if(failed){heading=t.failed;body=lang==='zh'&&error?error:t.error;action=partial?t.resume:t.retry}
    else if(partial){heading=t.resume;body=t.resumeText;action=t.resume}
    else if(available){heading=t.load;body=t.note;action=t.load}
    label(title,heading);label(message,body);
    meter.hidden=!fetching&&!partial||busy||fileMode||permission;
    if(!meter.hidden){
      meter.querySelector('progress').value=percent;
      meter.querySelector('progress').setAttribute('aria-label',t.progress);
      label(meter.querySelector('span'),percent+'%');
    }
    el('error').hidden=!invalid;
    if(invalid)label(el('error'),t.wrong);
    primary.disabled=busy;
    if(primary.textContent!==action){
      primary.innerHTML=action===t.download?icon:'';
      primary.append(document.createTextNode(action));
    }
    file.hidden=busy||fetching||ready;
    label(file,fileMode?t.other:home?t.existing:t.file);
    later.hidden=ready;
    label(later,busy||fetching?t.background:home?t.skip:t.later);
  }
  function close(){
    dismissed=true;
    const {phase}=inspect();
    save(seenKey,'yes');
    dialog.close();
    if(phase==='ready')finish?.();
  }
  function show(mode){
    fileMode=mode==='file'&&!inspect().permission;
    invalid=false;
    if(!dialog.open)dialog.showModal();
    render();
    if(mode==='download'&&!inspect().permission&&!inspect().available)activate();
  }
  function enter(action){
    // A short-lived, tab-local click transfers an explicit choice. A public
    // URL, refresh, or untrusted query parameter cannot start a download.
    try{sessionStorage.setItem(intentKey,JSON.stringify({action,time:Date.now()}))}catch{}
    dialog.close();
    location.assign('/studio');
  }
  dialog.addEventListener('close',()=>metrics?.place?.(null,lang));
  dialog.addEventListener('cancel',event=>{event.preventDefault();close()});
  el('close').onclick=later.onclick=close;
  el('lang').onclick=()=>{lang=lang==='zh'?'en':'zh';save(langKey,lang);render()};
  el('input').onchange=event=>{
    const selected=event.target.files[0];
    event.target.value='';
    if(!selected)return;
    invalid=selected.size!==inspect().size;
    if(invalid){render();return}
    fileMode=false;openFile(selected);
  };
  file.onclick=()=>{
    if(home)return enter('file');
    if(!fileMode)return el('input').click();
    fileMode=false;invalid=false;activate();
  };
  primary.onclick=()=>{
    if(home)return enter('download');
    if(inspect().phase==='ready')return close();
    if(fileMode)return el('input').click();
    invalid=false;
    if(inspect().permission)return connect();
    activate();
  };
  if(trigger)trigger.onclick=()=>show();
  return {
    show,render,isOpen:()=>dialog.open,
    offer(){
      if(!dismissed && !dialog.open && shouldOffer({...inspect(),seen:wasSeen()}))show();
    }
  };
}
