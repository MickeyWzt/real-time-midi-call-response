import {cachedBytes,modelBytes} from '../../../integrations/motif-dialogue-web/browser/src/model/modelCache';
import {rememberedFile} from '../../../integrations/motif-dialogue-web/browser/src/model/localFiles';
import {createSetup,setupLanguage,wasSeen} from './model-setup.mjs';
import {startMetrics} from './metrics.mjs';

const metrics=startMetrics({lang:setupLanguage(navigator.language)});

async function prompt(){
  if(wasSeen() || document.getElementById('md-setup'))return;
  const [handle,bytes]=await Promise.all([rememberedFile(),cachedBytes().catch(()=>0)]);
  if(handle||bytes===modelBytes||!document.querySelector('.shell .intro'))return;
  const setup=createSetup({home:true,metrics,inspect:()=>({phase:'idle',bytes,size:modelBytes,available:false})});
  setup.offer();
  // Returning via the back button should never trigger another transfer.
  window.addEventListener('pageshow',e=>{if(e.persisted&&!wasSeen())location.reload()});
}
prompt();
