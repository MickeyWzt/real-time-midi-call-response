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
