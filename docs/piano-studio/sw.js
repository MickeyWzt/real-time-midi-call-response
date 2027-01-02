const CACHE='md-piano-local-a29ed70f481aaa';
const STATIC=["./", "./index.html", "./privacy.html", "./library.css", "./favicon.svg", "./live.js?v=972ccbc8425c", "../live-ui/assets/amt-variants-BKojMD5_.onnx", "../live-ui/assets/inference.worker-BS6MrVMn.js", "../live-ui/assets/ort-wasm-simd-threaded-_SXXjhZY.wasm", "../live-ui/assets/ort-wasm-simd-threaded-xRxoZKkW.mjs", "../live-ui/piano/grand/credits.txt", "../live-ui/piano/grand/v13.bin", "../live-ui/piano/grand/v4.bin", "../live-ui/piano/grand/v9.bin"].map(p=>new URL(p,self.location.href).href);
const names=new Set(STATIC);
self.addEventListener('install',event=>event.waitUntil((async()=>{
 const cache=await caches.open(CACHE);
 const items=STATIC.slice();
 async function next(){
  while(items.length){
   const key=items.shift();
   try{await cache.add(key);}catch{}
  }
 }
 await Promise.all([next(),next()]);
})()));
self.addEventListener('activate',event=>event.waitUntil((async()=>{
 for(const key of await caches.keys()) if(key.startsWith('md-piano-local-') && key!==CACHE) await caches.delete(key);
 await self.clients.claim();
})()));
self.addEventListener('fetch',event=>{
 const request=event.request,u=new URL(request.url);
 if(request.method!=='GET'||u.origin!==location.origin||request.headers.has('Range'))return;
 if(request.mode==='navigate')u.search='';
 const key=u.href;
 if(!names.has(key))return;
 event.respondWith((async()=>{
  const cache=await caches.open(CACHE);
  const cached=await cache.match(key);
  if(cached)return cached;
  const res=await fetch(request);
  if(res.ok && !res.redirected)await cache.put(key,res.clone()).catch(()=>{});
  return res;
 })());
});
