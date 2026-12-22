import manifest from "./manifest.json";

export type LocalWeights = File | "launcher";
export type SavedWeight = FileSystemFileHandle & {
  queryPermission(options: {mode: "read"}): Promise<PermissionState>;
  requestPermission(options: {mode: "read"}): Promise<PermissionState>;
};
type DirectoryPicker = (options: {id: string; mode: "read"}) => Promise<FileSystemDirectoryHandle>;
const picker = () => (window as Window & {showDirectoryPicker?: DirectoryPicker}).showDirectoryPicker;

export const canChooseFolder = () => typeof window !== "undefined" && typeof picker() === "function";
export const hasLauncher = () => typeof document !== "undefined" && location.hostname === "127.0.0.1" &&
  document.querySelector<HTMLMetaElement>('meta[name="mfp-local-weights"]')?.content === manifest.sha256;

// Look only under the directory granted by the user, and only for the
// published model. A grant to the project, cache, model or snapshot works.
const model = "models--" + manifest.modelId.replace("/", "--");
function candidates() {
  const paths = new Set<string>();
  for (const tail of ["blobs/" + manifest.sha256, "snapshots/" + manifest.revision + "/pytorch_model.bin"]) {
    const segments = ["hf_cache", "hub", model, ...tail.split("/")];
    for (let i = 0; i < segments.length; i++) paths.add(segments.slice(i).join("/"));
    paths.add("huggingface/" + segments.slice(1).join("/"));
    paths.add(".cache/huggingface/" + segments.slice(1).join("/"));
    paths.add("hf_cache/" + segments.slice(2).join("/"));
  }
  for (const folder of ["original", "models", "model_weights", "downloads"]) paths.add(folder + "/pytorch_model.bin");
  return [...paths];
}

export async function findWeights(root: FileSystemDirectoryHandle) {
  for (const path of candidates()) {
    const parts = path.split("/");
    const name = parts.pop()!;
    try {
      let dir = root;
      for (const part of parts) dir = await dir.getDirectoryHandle(part);
      const handle = await dir.getFileHandle(name) as SavedWeight;
      const file = await handle.getFile();
      if (file.size === manifest.size) return {file, handle};
    } catch (e) {
      if (!(e instanceof DOMException) || !["NotFoundError","TypeMismatchError","NotAllowedError","SecurityError"].includes(e.name)) throw e;
    }
  }
  throw new Error("没有找到匹配的底模。请选择 MFP 项目或模型缓存文件夹。");
}

export async function chooseFolder() {
  const show = picker();
  if (!show) throw new Error("浏览器不支持文件夹授权，请使用本机启动入口。");
  let root: FileSystemDirectoryHandle;
  try {
    root = await show.call(window, {id:"mfp-model", mode:"read"});
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new Error("无法读取目录。请在独立浏览器窗口中打开网站并授权。");
  }
  return findWeights(root);
}

// Persist only the matching read handle. Never store the directory, the
// user's paths or an additional 512 MB copy of the model.
async function savedFile(action: "read" | "write" | "forget", file?: SavedWeight): Promise<SavedWeight | undefined> {
  if (!globalThis.indexedDB) return;
  const db = await new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open("mfp-local-weights", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("handles");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  try {
    return await new Promise<SavedWeight | undefined>((resolve, reject) => {
      const tx = db.transaction("handles", action === "read" ? "readonly" : "readwrite");
      const handles = tx.objectStore("handles");
      const key = manifest.sha256;
      const req = action === "read" ? handles.get(key) :
        action === "forget" ? handles.delete(key) : handles.put(file, key);
      tx.oncomplete = () => resolve(action === "read" ? req.result as SavedWeight | undefined : undefined);
      tx.onabort = () => reject(tx.error);
    });
  } finally { db.close(); }
}
export const rememberedFile = () => savedFile("read").catch(() => undefined);
export const remember = (handle: SavedWeight) => savedFile("write", handle).catch(() => undefined);
export const forget = () => savedFile("forget").catch(() => undefined);
