import type { CapturedNote, ScheduledNote } from "../domain/types";
import type { EnhancedResponse } from "../api/responseClient";
import { cachedBytes, downloadWeights, modelBytes } from "./modelCache";
import { chooseFolder, hasLauncher, rememberedFile, remember, forget, type SavedWeight, type LocalWeights } from "./localFiles";
import type { GenerationChoice } from "./variants";
import type { EmitNote, GroupTiming } from "./phraseDecoder";

type Phase = "checking" | "idle" | "downloading" | "loading" | "ready" | "error";
interface ModelState { phase: Phase; bytes: number; message: string }
type Result = Pick<EnhancedResponse, "engine" | "engineStatus" | "fallbackReason">;
interface Reply {
  note: EmitNote;
  resolve: (result: Result) => void;
  reject: (error: Error) => void;
  detach: () => void;
}
type WorkerEvent = { type: "ready" } | { type:"error"; id?:number; message:string } |
  {type:"note"; id:number; note:ScheduledNote; groupEnd?:GroupTiming} | {type:"done"; id:number; engine:Result["engine"]};
const aborted = () => new DOMException("已取消", "AbortError");

export class BrowserModel {
  constructor(private readonly useMirror = true) {}

  private state: ModelState = {phase:"checking", bytes:0, message:""};
  private readonly listeners = new Set<() => void>();
  private transfer: { promise: Promise<void>; controller: AbortController } | null = null;
  private worker: Worker | null = null;
  private loading: Promise<void> | null = null;
  private rejectLoad: ((error: Error) => void) | null = null;
  private readonly replies = new Map<number, Reply>();
  private nextId = 0;
  private epoch = 0;
  private source: LocalWeights | undefined = hasLauncher() ? "launcher" : undefined;
  private handle?: SavedWeight;
  private inspection?: Promise<void>;
  private primeTimer?: number;

  get storage() {
    if (this.source === "launcher") return "launcher";
    if (this.source) return "file";
    if (this.handle) return "permission";
    return "cache";
  }

  snapshot = () => this.state;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };

  private update(phase: Phase, bytes = this.state.bytes, message = "") {
    this.state = {phase, bytes, message};
    for (const listener of this.listeners) listener();
  }

  inspect() {
    return this.inspection = this.checkSources();
  }

  private async checkSources() {
    const epoch = this.epoch;
    if (this.source) { this.update("idle"); return; }
    try {
      const saved = await rememberedFile();
      if (epoch !== this.epoch) return;
      if (saved) {
        const allowed = await saved.queryPermission({mode:"read"}).catch(() => "denied");
        if (epoch !== this.epoch) return;
        if (allowed === "granted") {
          const file = await saved.getFile().catch(() => undefined);
          if (epoch !== this.epoch) return;
          if (file?.size === modelBytes) {
            this.source = file;
            this.handle = saved;
            this.update("idle");
            return;
          }
        }
        this.handle = saved;
      }
      const bytes = await cachedBytes();
      if (epoch === this.epoch && !this.worker && !this.transfer) {
        if (bytes === modelBytes) this.handle = undefined;
        this.update("idle", bytes);
      }
    } catch (err) {
      if (epoch === this.epoch && !this.transfer) this.update("error", 0, this.message(err));
    }
  }

  // A single, explicitly selected file also works in browsers without directory access.
  // The worker applies the same per-chunk verification as for a remembered handle.
  useFile(file: File) {
    if (this.worker || this.transfer || this.source === "launcher") return;
    if (file.size !== modelBytes) throw new Error("Expected the 512,433,185-byte AMT Small file.");
    this.epoch++;
    this.handle = undefined;
    this.source = file;
    this.update("idle", 0);
  }

  async connectFile() {
    if (this.worker || this.transfer || this.source === "launcher") return;
    const epoch = ++this.epoch;
    this.update("checking");
    try {
      let selected: {file: File; handle: SavedWeight};
      if (this.handle && !this.source) {
        const handle = this.handle;
        if (await handle.requestPermission({mode:"read"}) !== "granted") throw new Error("没有获得读取权限。可重新选择目录。");
        selected = {file:await handle.getFile(),handle};
      } else selected = await chooseFolder();
      if (epoch !== this.epoch) return;
      if (selected.file.size !== modelBytes) throw new Error("底模文件已更改，请重新选择目录。");
      this.source = selected.file;
      this.handle = selected.handle;
      this.update("idle");
      await remember(selected.handle);
    } catch (e) {
      if (epoch !== this.epoch) return;
      if (e instanceof DOMException && e.name === "AbortError") this.update("idle");
      else {
        this.handle = undefined;
        this.update("error", this.state.bytes, e instanceof DOMException ? "上次的模型已不可用，请重新选择目录。" : this.message(e));
      }
    }
  }

  disconnectFile() {
    if (this.worker || this.source === "launcher") return;
    const epoch = ++this.epoch;
    this.source = undefined;
    this.handle = undefined;
    this.update("checking");
    void forget().then(() => { if (epoch === this.epoch) void this.inspect(); });
  }

  private message(error: unknown) {
    if (error instanceof Error && /[\u3400-\u9fff]/.test(error.message)) return error.message;
    if (error instanceof Error && error.name === "QuotaExceededError") return "空间不足，释放浏览器空间后可继续下载。";
    return "未能读取模型。请检查网络和浏览器存储后重试。";
  }

  download(): Promise<void> {
    if (this.worker || this.source) return Promise.resolve();
    if (this.transfer) return this.transfer.promise;
    const epoch = ++this.epoch;
    const controller = new AbortController();
    this.update("downloading");
    const promise = downloadWeights(bytes => {
      if (epoch === this.epoch) this.update("downloading", bytes);
    }, controller.signal, this.useMirror).then(() => {
      if (epoch === this.epoch) this.update("idle", modelBytes);
    }).catch(error => {
      if (epoch === this.epoch) this.update("error", this.state.bytes, this.message(error));
      throw error;
    }).finally(() => {
      if (this.transfer?.controller === controller) this.transfer = null;
    });
    this.transfer = {promise, controller};
    return promise;
  }

  async activate() {
    await this.inspection;
    if (this.state.phase === "ready") return;
    if (this.storage === "permission") {
      const msg = "请在设置中允许读取上次找到的模型。";
      this.update("error", this.state.bytes, msg);
      throw new Error(msg);
    }
    const download = this.download();
    const epoch = this.epoch;
    await download;
    if (epoch !== this.epoch) throw aborted();
    if (this.loading) return this.loading;
    this.update("loading");
    const loading = new Promise<void>((resolve, reject) => {
      this.rejectLoad = reject;
      const worker = new Worker(new URL("./inference.worker.ts", import.meta.url), {type:"module"});
      this.worker = worker;
      worker.onerror = () => this.fail(new Error("浏览器未能启动模型。请关闭占用内存的标签页后重试。"));
      worker.onmessage = ({data}: MessageEvent<WorkerEvent>) => {
        if (worker !== this.worker) return;
        if (data.type === "ready") { this.rejectLoad = null; this.update("ready"); resolve(); return; }
        if (data.type === "error" && data.id === undefined) { this.fail(new Error(data.message)); return; }
        const id = data.id;
        if (id === undefined) return;
        const reply = this.replies.get(id);
        if (!reply) return;
        if (data.type === "note") { reply.note(data.note,data.groupEnd); return; }
        this.replies.delete(id);
        reply.detach();
        if (data.type === "error") reply.reject(new Error(data.message));
        else reply.resolve({engine:data.engine, engineStatus:"ready",
          fallbackReason:data.engine === "motif_fallback" ? "empty_or_unusable_generation" : null});
      };
      const gpu = this.source === "launcher" &&
        document.querySelector<HTMLMetaElement>('meta[name="mfp-local-device"]')?.content === "cuda";
      worker.postMessage({type:"load", source:this.source, gpu});
    });
    this.loading = loading;
    try { await loading; }
    catch (error) {
      if (epoch === this.epoch && this.state.phase !== "error") this.fail(error instanceof Error ? error : new Error(String(error)));
      throw error;
    } finally { if (this.loading === loading) this.loading = null; }
  }

  prime(notes: CapturedNote[], variant: GenerationChoice["variant"]) {
    if (!this.worker || this.state.phase !== "ready" || this.replies.size) return;
    window.clearTimeout(this.primeTimer);
    // Keys in a chord often lift within a few milliseconds of one another.
    this.primeTimer = window.setTimeout(() => {
      if (!this.replies.size) this.worker?.postMessage({type:"prime", notes, variant});
    }, 14);
  }

  generate(notes: CapturedNote[], signal: AbortSignal, onNote: EmitNote, choice: GenerationChoice): Promise<Result> {
    window.clearTimeout(this.primeTimer);
    if (!this.worker || this.state.phase !== "ready") return Promise.reject(new Error("模型尚未就绪"));
    if (signal.aborted) return Promise.reject(aborted());
    const worker = this.worker, id = ++this.nextId;
    return new Promise((resolve,reject) => {
      const cancel = () => {
        this.replies.delete(id);
        worker.postMessage({type:"cancel",id});
        reject(aborted());
      };
      signal.addEventListener("abort",cancel,{once:true});
      this.replies.set(id,{resolve,reject,note:onNote,detach:() => signal.removeEventListener("abort",cancel)});
      worker.postMessage({type:"generate",id,notes,choice});
    });
  }

  private disposeWorker(error: Error) {
    window.clearTimeout(this.primeTimer);
    this.worker?.terminate();
    this.worker = null;
    this.rejectLoad?.(error);
    this.rejectLoad = null;
    this.loading = null;
    for (const reply of this.replies.values()) { reply.detach(); reply.reject(error); }
    this.replies.clear();
  }

  private fail(error: Error) {
    this.disposeWorker(error);
    this.update("error", this.state.bytes, this.message(error));
  }

  release() {
    this.epoch++;
    this.transfer?.controller.abort();
    this.transfer = null;
    this.disposeWorker(aborted());
    this.update("idle");
  }
}
