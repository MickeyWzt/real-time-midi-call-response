const CACHE='md-piano-local-c01a9790dafa-4a23';
const STATIC=["./", "./index.html", "./privacy.html", "./library.css", "./favicon.svg", "./live.js?v=c01a9790dafa", "../live-ui/assets/amt-variants-BKojMD5_.onnx", "../live-ui/assets/inference.worker-BS6MrVMn.js", "../live-ui/assets/ort-wasm-simd-threaded-_SXXjhZY.wasm", "../live-ui/assets/ort-wasm-simd-threaded-xRxoZKkW.mjs", "../live-ui/piano/grand/credits.txt", "../live-ui/piano/grand/v13.bin", "../live-ui/piano/grand/v4.bin", "../live-ui/piano/grand/v9.bin"].map(p=>new URL(p,self.location.href).href);
const names=new Set(STATIC);
self.addEventListener('install',event=>event.waitUntil((async()=>{
 const cache=await caches.open(CACHE);
 const items=STATIC.slice();
 async function next(){
  while(items.length){
   const key=items.shift();
   if(key.endsWith('/')||key.endsWith('.html')){try{const r=await fetch(key,{cache:'no-cache'});if(r.ok&&r.headers.get('content-type')?.includes('text/html'))await cache.put(key,r)}catch{}continue;}
   try{await cache.add(new Request(key,{mode:"cors",credentials:"omit"}));}catch{}
  }
 }
 await Promise.all([next(),next()]); await self.skipWaiting();
})()));
self.addEventListener('activate',event=>event.waitUntil((async()=>{
 for(const key of await caches.keys()) if(key.startsWith('md-piano-local-') && key!==CACHE) await caches.delete(key);
 await self.clients.claim();
})()));
self.addEventListener('fetch',event=>{
 const request=event.request,u=new URL(request.url);
 if(request.method!=='GET'||request.headers.has('Range'))return;
 if(request.mode==='navigate')u.search='';
 const key=u.href;
 if(!names.has(key))return;
 event.respondWith((async()=>{
  const cache=await caches.open(CACHE);
  if(request.mode==='navigate'){
    const limit=new AbortController();
    const cancel=setTimeout(()=>limit.abort(),4500);
    try{
      const latest=await fetch(request,{signal:limit.signal,cache:'no-cache'});
      if(latest.ok && !latest.redirected && latest.headers.get('content-type')?.includes('text/html')){
        await cache.put(key,latest.clone()).catch(()=>{});
        return latest;
      }
    }catch{}finally{clearTimeout(cancel)}
  }
  const cached=await cache.match(key);
  if(cached)return cached;
  const res=await fetch(request);
  if(res.ok && !res.redirected)await cache.put(key,res.clone()).catch(()=>{});
  return res;
 })());
});
