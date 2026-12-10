import type { CapturedNote, ScheduledNote } from "../domain/types";
import type { EnhancedResponse } from "../api/responseClient";
import { cachedBytes, downloadWeights, modelBytes } from "./modelCache";
import type { GenerationChoice } from "./variants";

type Phase = "checking" | "idle" | "downloading" | "loading" | "ready" | "error";
interface ModelState { phase: Phase; bytes: number; message: string }
type Result = Pick<EnhancedResponse, "engine" | "engineStatus" | "fallbackReason">;
interface Reply {
  note: (note: ScheduledNote) => void;
  resolve: (result: Result) => void;
  reject: (error: Error) => void;
  detach: () => void;
}
type WorkerEvent = { type: "ready" } | { type:"error"; id?:number; message:string } |
  {type:"note"; id:number; note:ScheduledNote} | {type:"done"; id:number; engine:Result["engine"]};
const aborted = () => new DOMException("已取消", "AbortError");

export class BrowserModel {
  private state: ModelState = {phase:"checking", bytes:0, message:""};
  private readonly listeners = new Set<() => void>();
  private transfer: { promise: Promise<void>; controller: AbortController } | null = null;
  private worker: Worker | null = null;
  private loading: Promise<void> | null = null;
  private rejectLoad: ((error: Error) => void) | null = null;
  private readonly replies = new Map<number, Reply>();
  private nextId = 0;
  private epoch = 0;

  snapshot = () => this.state;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };

  private update(phase: Phase, bytes = this.state.bytes, message = "") {
    this.state = {phase, bytes, message};
    for (const listener of this.listeners) listener();
  }

  async inspect() {
    const epoch = this.epoch;
    try {
      const bytes = await cachedBytes();
      if (epoch === this.epoch && !this.worker && !this.transfer) this.update("idle", bytes);
    } catch (err) {
      if (epoch === this.epoch && !this.transfer) this.update("error", 0, this.message(err));
    }
  }

  private message(error: unknown) {
    if (error instanceof Error && /[\u3400-\u9fff]/.test(error.message)) return error.message;
    if (error instanceof Error && error.name === "QuotaExceededError") return "空间不足，释放浏览器空间后可继续下载。";
    return "未能读取模型。请检查网络和浏览器存储后重试。";
  }

  download(): Promise<void> {
    if (this.worker) return Promise.resolve();
    if (this.transfer) return this.transfer.promise;
    const epoch = ++this.epoch;
    const controller = new AbortController();
    this.update("downloading");
    const promise = downloadWeights(bytes => {
      if (epoch === this.epoch) this.update("downloading", bytes);
    }, controller.signal).then(() => {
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
    if (this.state.phase === "ready") return;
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
        if (data.type === "note") { reply.note(data.note); return; }
        this.replies.delete(id);
        reply.detach();
        if (data.type === "error") reply.reject(new Error(data.message));
        else reply.resolve({engine:data.engine, engineStatus:"ready",
          fallbackReason:data.engine === "motif_fallback" ? "empty_or_unusable_generation" : null});
      };
      worker.postMessage({type:"load"});
    });
    this.loading = loading;
    try { await loading; }
    catch (error) {
      if (epoch === this.epoch && this.state.phase !== "error") this.fail(error instanceof Error ? error : new Error(String(error)));
      throw error;
    } finally { if (this.loading === loading) this.loading = null; }
  }

  generate(notes: CapturedNote[], signal: AbortSignal, onNote: (note: ScheduledNote) => void, choice: GenerationChoice): Promise<Result> {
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
