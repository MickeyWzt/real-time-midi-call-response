import manifest from "./manifest.json";
import type { LocalWeights } from "./localFiles";

export const modelBytes = manifest.size;
const cacheName = `mfp-paper-amt-${manifest.revision}-v1`;
const chunkBytes = (i: number) => Math.min(manifest.chunkSize, manifest.size - i * manifest.chunkSize);
const cacheKey = (i: number) => new URL(`/__amt_cache__/${manifest.revision}/${i}`, location.origin).href;

async function openCache() {
  if (!globalThis.caches) throw new Error("此浏览器无法保存模型，请使用支持网站存储的浏览器。");
  return caches.open(cacheName);
}

async function validPart(cache: Cache, i: number) {
  const response = await cache.match(cacheKey(i));
  if (response?.headers.get("x-amt-sha256") === manifest.chunks[i] &&
      Number(response.headers.get("content-length")) === chunkBytes(i)) return response;
  return undefined;
}

export async function cachedBytes() {
  const cache = await openCache();
  const responses = await Promise.all(manifest.chunks.map((_, i) => validPart(cache, i)));
  return responses.reduce((sum, part, i) => sum + (part ? chunkBytes(i) : 0), 0);
}

async function checksum(data: ArrayBuffer) {
  const hash = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
}

async function fetchPart(i: number, signal: AbortSignal, useMirror: boolean) {
  const start = i * manifest.chunkSize;
  const end = start + chunkBytes(i) - 1;
  const mirror = `/api/model/chunks/${i}?v=${manifest.revision}`;
  const upstream = `https://huggingface.co/stanford-crfm/music-small-800k/resolve/${manifest.revision}/pytorch_model.bin?part=${i}`;
  for (const url of useMirror ? [mirror, upstream] : [upstream]) {
    signal.throwIfAborted();
    try {
      const direct = url === upstream;
      const response = await fetch(url, {signal, credentials: direct ? "omit" : "same-origin",
        headers: direct ? {Range: `bytes=${start}-${end}`} : undefined});
      // Never accept an HTML sign-in page or a whole 512 MB file in place of a range.
      if (!response.ok || (direct && response.status !== 206) ||
          Number(response.headers.get("content-length") ?? chunkBytes(i)) !== chunkBytes(i) ||
          response.headers.get("content-type")?.includes("text/html")) {
        await response.body?.cancel();
        throw new Error("模型分片响应无效");
      }
      const bytes = await response.arrayBuffer();
      if (bytes.byteLength !== chunkBytes(i) || await checksum(bytes) !== manifest.chunks[i]) {
        throw new Error("模型分片校验失败");
      }
      return bytes;
    } catch (error) {
      signal.throwIfAborted();
      if (url === upstream) throw error;
    }
  }
  throw new Error("模型下载失败");
}
export async function downloadWeights(onBytes: (bytes: number) => void, signal: AbortSignal, useMirror = true) {
  const simdProbe = new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,8,1,6,0,65,0,253,15,11]);
  if (typeof Worker === "undefined" || !globalThis.WebAssembly?.validate(simdProbe) || !globalThis.crypto?.subtle) {
    throw new Error("此浏览器缺少本地推理支持，请更新浏览器后再试。");
  }
  const run = async () => {
    const cache = await openCache();
    const missing: number[] = [];
    let saved = 0;
    const parts = await Promise.all(manifest.chunks.map((_, i) => validPart(cache, i)));
    parts.forEach((response, i) => { if (response) saved += chunkBytes(i); else missing.push(i); });
    onBytes(saved);
    if (!missing.length) return;
    const storage = await navigator.storage?.estimate?.().catch(() => undefined);
    if (storage?.quota !== undefined && storage.usage !== undefined && storage.quota - storage.usage < manifest.size - saved) {
      throw new Error("浏览器空间不足，请释放空间后继续下载。");
    }
    // Two bounded requests keep the keyboard responsive and resume at verified chunk boundaries.
    const group = new AbortController();
    const cancel = () => group.abort();
    signal.addEventListener("abort", cancel, {once:true});
    const saveNext = async () => {
      while (missing.length) {
        signal.throwIfAborted();
        group.signal.throwIfAborted();
        const i = missing.shift()!;
        const data = await fetchPart(i, group.signal, useMirror);
        group.signal.throwIfAborted();
        await cache.put(cacheKey(i), new Response(data, {headers:{
          "content-type":"application/octet-stream", "content-length":String(data.byteLength), "x-amt-sha256":manifest.chunks[i],
        }}));
        saved += data.byteLength;
        onBytes(saved);
      }
    };
    const tasks = [saveNext(), saveNext()];
    try { await Promise.all(tasks); }
    finally { group.abort(); await Promise.allSettled(tasks); signal.removeEventListener("abort", cancel); }
  };
  if (navigator.locks) await navigator.locks.request(cacheName, {signal}, run);
  else await run();
}

// Runs inside the inference Worker. No model buffer is allocated on the UI thread.
export async function readWeights(source?: LocalWeights): Promise<Uint8Array> {
  if (source) {
    if (source === "launcher" && location.hostname !== "127.0.0.1") throw new Error("本机入口地址无效。");
    if (source !== "launcher" && source.size !== manifest.size) throw new Error("本机模型大小不符。");
    const weights = new Uint8Array(manifest.size);
    for (let i = 0; i < manifest.chunks.length; i++) {
      const start = i * manifest.chunkSize;
      const length = chunkBytes(i);
      let bytes: ArrayBuffer;
      if (source === "launcher") {
        const response = await fetch(`/api/local-weights/${i}`, {cache:"no-store", redirect:"error", mode:"same-origin"});
        if (!response.ok) throw new Error("请重新启动本机钢琴。");
        bytes = await response.arrayBuffer();
      } else {
        bytes = await source.slice(start, start + length).arrayBuffer();
      }
      if (bytes.byteLength !== length || await checksum(bytes) !== manifest.chunks[i]) {
        throw new Error("本机模型校验失败，请检查模型版本。");
      }
      weights.set(new Uint8Array(bytes), start);
    }
    return weights;
  }
  const cache = await openCache();
  const weights = new Uint8Array(manifest.size);
  for (let i = 0; i < manifest.chunks.length; i++) {
    const part = await validPart(cache, i);
    if (!part) throw new Error("模型缓存不完整，请继续下载。");
    const bytes = await part.arrayBuffer();
    if (bytes.byteLength !== chunkBytes(i) || await checksum(bytes) !== manifest.chunks[i]) {
      await cache.delete(cacheKey(i));
      throw new Error("本地模型校验失败，请重新开启 AI 以补齐分片。");
    }
    weights.set(new Uint8Array(bytes), i * manifest.chunkSize);
  }
  return weights;
}
