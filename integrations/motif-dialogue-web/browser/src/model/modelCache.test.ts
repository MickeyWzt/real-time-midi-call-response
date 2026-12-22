// @vitest-environment node
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cachedBytes, downloadWeights, readWeights } from "./modelCache";

vi.mock("./manifest.json", () => ({default: {
  revision: "fixture", size: 6, chunkSize: 2, chunks: [
    "a12871fee210fb8619291eaea194581cbd2531e4b23759d225f6806923f63222",
    "0ce3940bebf2b22a5d2108ecf0c368a0541c7e3c45703f8540921b4eafc82947",
    "c42522128b49193de8cd45d8f7589cd7e085e65f138640d57d4482e5f7189623",
  ],
}}));

const parts = [new Uint8Array([1,2]), new Uint8Array([3,4]), new Uint8Array([5,6])];
let cache: Map<string, Response>;
beforeEach(() => {
  cache = new Map();
  vi.stubGlobal("location", new URL("https://piano.test"));
  vi.stubGlobal("Worker", class {});
  vi.stubGlobal("navigator", {});
  vi.stubGlobal("caches", {open: async () => ({
    match: async (url: string) => cache.get(url)?.clone(),
    put: async (url: string, value: Response) => cache.set(url, value),
    delete: async (url: string) => cache.delete(url),
  })});
});
afterEach(() => vi.unstubAllGlobals());

function download() {
  return downloadWeights(() => {}, new AbortController().signal);
}

it("reads a local file without fetching or caching another copy and checks every part", async () => {
  const fetcher = vi.fn();
  vi.stubGlobal("fetch", fetcher);
  const file = (...bytes: number[]) => new File([new Uint8Array(bytes)], "pytorch_model.bin");
  expect(await readWeights(file(1,2,3,4,5,6))).toEqual(new Uint8Array([1,2,3,4,5,6]));
  await expect(readWeights(file(1,2))).rejects.toThrow("大小不符");
  await expect(readWeights(file(1,2,3,4,5,0))).rejects.toThrow("校验失败");
  expect(fetcher).not.toHaveBeenCalled();
  expect(cache.size).toBe(0);
});

it("allows the local launcher only on loopback and never falls through to the download service", async () => {
  const fetcher = vi.fn(async (path: string) => new Response(parts[Number(path.split("/").pop())]));
  vi.stubGlobal("fetch", fetcher);
  await expect(readWeights("launcher")).rejects.toThrow("入口地址无效");
  expect(fetcher).not.toHaveBeenCalled();
  vi.stubGlobal("location", new URL("http://127.0.0.1:4195/"));
  expect(await readWeights("launcher")).toEqual(new Uint8Array([1,2,3,4,5,6]));
  expect(fetcher.mock.calls.map(([url]) => url)).toEqual(parts.map((_, i) => "/api/local-weights/" + i));
  fetcher.mockResolvedValueOnce(new Response(null, {status:410}));
  await expect(readWeights("launcher")).rejects.toThrow("重新启动");
  expect(fetcher).toHaveBeenCalledTimes(4);
  expect(cache.size).toBe(0);
});

it("checks the cache without network, resumes verified chunks, and reuses a complete model", async () => {
  const indices: number[] = [];
  let interrupted = true;
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const u = new URL(url, location.origin);
    const index = Number(u.searchParams.get("part") ?? u.pathname.split("/").pop());
    indices.push(index);
    if (interrupted && index === 2) throw Error("offline");
    return new Response(parts[index]);
  }));
  expect(await cachedBytes()).toBe(0);
  expect(indices).toEqual([]);
  await expect(download()).rejects.toThrow("offline");
  const finished = await cachedBytes();
  expect(finished).toBeGreaterThan(0);
  const alreadySaved = [...cache.keys()].map(key => Number(key.split("/").pop()));
  interrupted = false;
  indices.length = 0;
  await download();
  for (const index of alreadySaved) expect(indices).not.toContain(index);
  indices.length = 0;
  await download();
  expect(indices).toEqual([]);
  expect(await readWeights()).toEqual(new Uint8Array([1,2,3,4,5,6]));
});

it("uses only verified upstream ranges on static hosts without the chunk API", async () => {
  const fetcher = vi.fn(async (url: string) => {
    expect(url.startsWith("https://huggingface.co/")).toBe(true);
    const index = Number(new URL(url).searchParams.get("part"));
    return new Response(parts[index], {status:206});
  });
  vi.stubGlobal("fetch", fetcher);
  await downloadWeights(() => {}, new AbortController().signal, false);
  expect(fetcher).toHaveBeenCalledTimes(parts.length);
  expect(await readWeights()).toEqual(new Uint8Array([1,2,3,4,5,6]));
});

it("rejects wrong bytes and only fetches the pinned range from the public fallback", async () => {
  const directRange: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
    if (url.startsWith("/")) return new Response(new Uint8Array([0,0]));
    const index = Number(new URL(url).searchParams.get("part"));
    expect(init.credentials).toBe("omit");
    directRange.push(new Headers(init.headers).get("Range")!);
    return new Response(parts[index], {status: 206});
  }));
  await download();
  expect(directRange.sort()).toEqual(["bytes=0-1","bytes=2-3","bytes=4-5"]);
  const [key, response] = [...cache.entries()][1];
  cache.set(key, new Response(new Uint8Array([0,0]), {headers:response.headers}));
  await expect(readWeights()).rejects.toThrow("校验失败");
  expect(await cachedBytes()).toBe(4);
});
