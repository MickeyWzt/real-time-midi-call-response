const box=document.querySelector('#analytics-options');
if(box) {
  const yes=box.querySelector('#analytics-yes'), no=box.querySelector('#analytics-no');
  const status=box.querySelector('#analytics-status');
  const blocked=navigator.doNotTrack==='1'||navigator.globalPrivacyControl===true;
  const key='md-analytics-v1';
  function update(choice){
    try {
      if(choice==='yes'&&!blocked)localStorage.setItem(key,'yes');
      if(choice==='no'){
        localStorage.setItem(key,'no');
        localStorage.removeItem('md-visitor-v1');
      }
      const value=localStorage.getItem(key);
      yes.disabled=blocked;
      yes.setAttribute('aria-pressed',String(!blocked&&value==='yes'));
      no.setAttribute('aria-pressed',String(blocked||value==='no'));
      status.textContent=blocked?'Your browser privacy signal turns off optional statistics.':
        value==='yes'?'Optional statistics are on.':'Optional statistics are off.';
    } catch {
      status.textContent='Optional statistics are off. Browser storage is unavailable.';
      yes.disabled=no.disabled=true;
    }
    box.hidden=false;
  }
  yes.onclick=()=>update('yes');
  no.onclick=()=>update('no');
  window.addEventListener('storage',()=>update());
  window.addEventListener('pageshow',()=>update());
  update();
}
