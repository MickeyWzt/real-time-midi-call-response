import { env, InferenceSession, Tensor } from "onnxruntime-web/wasm";
import wasmModuleUrl from "../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url";
import wasmBinaryUrl from "../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url";
import type { CapturedNote } from "../domain/types";
import { readWeights } from "./modelCache";
import type { LocalWeights } from "./localFiles";
import { generatePhrase } from "./phraseDecoder";
import { slotRows } from "./slotRows";
import graphUrl from "./amt-variants.onnx?url";
import { variants, seededRandom, type GenerationChoice } from "./variants";

const HEADS = 12;
const HEAD_SIZE = 64;
const CONTEXT = 1024;
const VOCABULARY = 55_028;
const PREFILL_BATCH = 32;
const cacheSlots = Array.from({length: 12}, (_, layer) => [`k_${layer}`, `v_${layer}`]).flat();

type Task = { type: "load"; source?: LocalWeights } | { type: "generate"; id: number; notes: CapturedNote[]; choice: GenerationChoice } | { type: "cancel"; id: number };

env.wasm.numThreads = 1;
env.wasm.proxy = false;
env.wasm.wasmPaths = {
  mjs: new URL(wasmModuleUrl, self.location.href).href,
  wasm: new URL(wasmBinaryUrl, self.location.href).href,
};

let session: Promise<InferenceSession> | undefined;
function loadSession(source?: LocalWeights) {
  if (!session) {
    session = (async () => {
      const weights = await readWeights(source);
      return InferenceSession.create(graphUrl, {
        executionProviders: ["wasm"],
        executionMode: "sequential",
        graphOptimizationLevel: "basic",
        enableMemPattern: false,
        extra: {session: {disable_prepacking: "1"}},
        externalData: [{path: "weights.bin", data: weights}],
      });
    })().catch(error => { session = undefined; throw error; });
  }
  return session;
}

// For each layer and head, a rejected sample or truncated history can retain
// only the positions belonging to the common prefix.
class PhrasePrediction {
  private prefix: number[] = [];
  private cache: Tensor[] = [];
  private nextLogits: Float32Array | undefined;
  private readonly empty = new Tensor("float32", new Float32Array(0), [HEADS, 0, HEAD_SIZE]);

  private readonly variant: Tensor;

  constructor(private readonly model: InferenceSession, private readonly signal: AbortSignal, index: number,
    private readonly role?: number) {
    this.variant = new Tensor("int32", Int32Array.of(index), []);
  }

  private rewind(length: number) {
    const previous = this.prefix.length;
    if (length === previous) return;
    this.nextLogits = undefined;
    for (let i = 0; i < this.cache.length; i++) {
      const tensor = this.cache[i];
      if (length > 0) {
        const source = tensor.data as Float32Array;
        const keep = length * HEAD_SIZE;
        const data = new Float32Array(HEADS * keep);
        for (let h = 0; h < HEADS; h++) {
          const first = h * previous * HEAD_SIZE;
          data.set(source.subarray(first, first + keep), h * keep);
        }
        this.cache[i] = new Tensor("float32", data, [HEADS, length, HEAD_SIZE]);
      }
      tensor.dispose();
    }
    if (!length) this.cache = [];
    this.prefix.length = length;
  }

  predict = async (tokens: number[]) => {
    if (!tokens.length || tokens.length > CONTEXT) throw new Error("输入乐句超出模型的上下文范围。");
    let shared = 0;
    while (shared < tokens.length && tokens[shared] === this.prefix[shared]) shared++;
    if (shared === tokens.length && shared === this.prefix.length && this.nextLogits) {
      return this.nextLogits.slice();
    }
    // Replaying the final prompt token also recovers logits for a shorter branch.
    this.rewind(Math.min(shared, tokens.length - 1));
    while (this.prefix.length < tokens.length) {
      // WASM kernels run synchronously. Yield between batches so cancel messages are delivered.
      const tasks = (self as {scheduler?: {yield?: () => Promise<void>}}).scheduler;
      await (tasks?.yield?.() ?? new Promise<void>(resolve => setTimeout(resolve, 0)));
      this.signal.throwIfAborted();
      const end = Math.min(tokens.length, this.prefix.length + PREFILL_BATCH);
      await this.advance(tokens.slice(this.prefix.length, end), end < tokens.length);
    }
    this.signal.throwIfAborted();
    return this.nextLogits!.slice();
  };

  private async advance(ids: number[], intermediate: boolean) {
    const past = this.prefix.length;
    const total = past + ids.length;
    const rows = slotRows(total, this.role, intermediate);
    const positions = Int32Array.from(ids, (_, i) => past + i);
    const mask = new Float32Array(ids.length * total);
    for (let row = 0; row < ids.length; row++) {
      mask.fill(-1e4, row * total + past + row + 1, (row + 1) * total);
    }
    const inputs: Record<string, Tensor> = {
      variant: this.variant,
      rows: new Tensor("int32", rows, [rows.length]),
      ids: new Tensor("int32", Int32Array.from(ids), [ids.length]),
      positions: new Tensor("int32", positions, [ids.length]),
      mask: new Tensor("float32", mask, [ids.length, total]),
    };
    cacheSlots.forEach((slot, i) => { inputs[`past_${slot}`] = this.cache[i] ?? this.empty; });

    let result: InferenceSession.ReturnType;
    try {
      result = await this.model.run(inputs);
    } finally {
      inputs.ids.dispose();
      inputs.positions.dispose();
      inputs.mask.dispose();
      inputs.rows.dispose();
    }
    const logits = result.logits.data;
    const nextCache = cacheSlots.map(slot => result[`present_${slot}`]);
    if (!(logits instanceof Float32Array) || logits.length !== rows.length || nextCache.some(t => !t)) {
      Object.values(result).forEach(t => t.dispose());
      throw new Error("模型输出与当前权重版本不匹配。");
    }
    this.cache.forEach(t => t.dispose());
    this.cache = nextCache;
    this.prefix.push(...ids);
    if (!intermediate) {
      const full = new Float32Array(VOCABULARY).fill(-Infinity);
      for (let i = 0; i < rows.length; i++) full[rows[i]] = logits[i];
      this.nextLogits = full;
    }
    result.logits.dispose();
  }

  dispose() {
    this.cache.forEach(t => t.dispose());
    this.empty.dispose();
    this.variant.dispose();
  }
}

const jobs = new Map<number, AbortController>();
let queue = Promise.resolve();

function failure(error: unknown, fallback: string) {
  return error instanceof Error && /[\u3400-\u9fff]/.test(error.message) ? error.message : fallback;
}

self.onmessage = ({data}: MessageEvent<Task>) => {
  if (data.type === "load") {
    void loadSession(data.source).then(
      () => self.postMessage({type: "ready"}),
      error => self.postMessage({type: "error", message: failure(error, "模型启动失败，请检查浏览器的可用内存和 WebAssembly 支持。")}),
    );
    return;
  }
  if (data.type === "cancel") { jobs.get(data.id)?.abort(); return; }

  const {id, notes, choice} = data;
  const controller = new AbortController();
  jobs.set(id, controller);
  queue = queue.then(async () => {
    let prediction: PhrasePrediction | undefined;
    try {
      controller.signal.throwIfAborted();
      const model = await loadSession();
      controller.signal.throwIfAborted();
      const variant = variants[choice.variant];
      prediction = new PhrasePrediction(model, controller.signal, variant.index, variant.role);
      const engine = await generatePhrase(notes, prediction.predict,
        note => { if (!controller.signal.aborted) self.postMessage({type: "note", id, note}); },
        () => controller.signal.aborted, seededRandom(choice.seed), variant.role);
      if (!controller.signal.aborted) self.postMessage({type: "done", id, engine});
    } catch (error) {
      if (!controller.signal.aborted) self.postMessage({type: "error", id, message: failure(error, "模型生成中断，请重新演奏一句。")});
    } finally {
      prediction?.dispose();
      jobs.delete(id);
    }
  });
};
