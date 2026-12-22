import { sampleRegionFor, splitLayer } from "./sampleMap";

interface Voice {
  release: (quick?: boolean) => void;
}
type VoiceKey = string | symbol;
export type Timbre = "piano" | "musicbox" | "epiano";

export class PianoEngine {
  timbre: Timbre = "piano";
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private replies: GainNode | null = null;
  private output: GainNode | null = null;
  private volume = 1;
  private replyLevel = 1;
  private compressor: DynamicsCompressorNode | null = null;
  private readonly buffers = new Map<number, Map<number, AudioBuffer>>();
  private readonly loading = new Map<number, Promise<void>>();
  private readonly active = new Map<VoiceKey, Voice>();
  private readonly pending = new Map<VoiceKey, { released: boolean }>();
  private readonly sustained = new Set<VoiceKey>();
  private readonly dampers = new Map<VoiceKey, number>();
  private sustainDown = false;

  constructor(private readonly samplePath = "/piano/grand") {}

  // Adjust levels without changing the velocity used to select a sample layer.
  setLevels(volume: number, replyLevel: number) {
    this.volume = volume;
    this.replyLevel = replyLevel;
    if (this.output && this.replies && this.context) {
      this.output.gain.setTargetAtTime(volume, this.context.currentTime, .008);
      this.replies.gain.setTargetAtTime(replyLevel, this.context.currentTime, .008);
    }
  }

  async preload() {
    const decoder = new OfflineAudioContext(2, 1, 48000);
    this.prepareSamples(decoder);
    await Promise.all(this.loading.values());
    return this.buffers.size === 3;
  }

  get ready() {
    return this.context?.state === "running";
  }

  click(accent: boolean) {
    const ctx = this.context;
    if (!ctx || !this.master || !this.ready) return;
    const tone = ctx.createOscillator();
    const gain = ctx.createGain();
    tone.frequency.value = accent ? 1760 : 1174.66;
    gain.gain.setValueAtTime(.11, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(.0001, ctx.currentTime + .065);
    tone.connect(gain).connect(this.master);
    tone.start();
    tone.stop(ctx.currentTime + .07);
  }

  async unlock() {
    if (!this.context) {
      this.context = new AudioContext({ latencyHint: "interactive" });
      this.master = this.context.createGain();
      this.replies = this.context.createGain();
      this.replies.gain.value = this.replyLevel;
      this.replies.connect(this.master);
      this.output = this.context.createGain();
      this.output.gain.value = this.volume;
      this.compressor = this.context.createDynamicsCompressor();
      this.master.gain.value = 0.72;
      this.compressor.threshold.value = -13;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 5;
      this.master.connect(this.compressor).connect(this.output).connect(this.context.destination);
    }
    if (this.context.state !== "running") await this.context.resume();
    if (this.timbre === "piano") this.prepareSamples();
  }

  async noteOn(midi: number, velocity: number, key: VoiceKey, reply = false) {
    const timbre = this.timbre;
    const attack = { released: false };
    this.pending.set(key, attack);
    try {
      if (!this.ready) await this.unlock();
      if (timbre === "piano" && this.buffers.size === 0 && this.loading.size) {
        // Give the first attack a chance to use the same piano as subsequent notes.
        const layer = sampleRegionFor(midi, velocity).layer;
        await Promise.race([this.loading.get(layer), new Promise(resolve => setTimeout(resolve, 150))]);
      }
    } finally {
      if (this.pending.get(key) === attack && !this.ready) this.pending.delete(key);
    }
    if (this.pending.get(key) !== attack) return;
    this.pending.delete(key);
    this.sustained.delete(key);
    this.releaseVoice(key, true);
    const region = sampleRegionFor(midi, velocity);
    const buffer = timbre === "piano" ? (this.buffers.get(region.layer)?.get(region.anchorMidi)
      ?? this.buffers.get(9)?.get(region.anchorMidi)) : undefined;
    const bus = reply ? this.replies! : this.master!;
    const voice = buffer
      ? this.createSampleVoice(midi, velocity, region.anchorMidi, buffer, bus)
      : this.createSynthVoice(midi, velocity, timbre, bus);
    this.active.set(key, voice);
    if (attack.released) this.noteOff(key);
    if (!buffer && timbre === "piano") this.prepareSamples();
  }

  noteOff(key: VoiceKey, holdMs = 0) {
    const pending = this.pending.get(key);
    if (pending) pending.released = true;
    if (this.sustainDown) {
      this.sustained.add(key);
      return;
    }
    if (holdMs > 0 && this.active.has(key)) {
      window.clearTimeout(this.dampers.get(key));
      this.dampers.set(key, window.setTimeout(() => this.noteOff(key), holdMs));
      return;
    }
    this.releaseVoice(key);
  }

  setSustain(down: boolean) {
    this.sustainDown = down;
    if (down) return;
    for (const key of this.sustained) this.releaseVoice(key);
    this.sustained.clear();
  }

  cancel(key: VoiceKey) {
    this.pending.delete(key);
    this.sustained.delete(key);
    this.releaseVoice(key, true);
  }

  panic() {
    this.sustainDown = false;
    this.pending.clear();
    this.sustained.clear();
    for (const key of this.active.keys()) this.releaseVoice(key, true);
  }

  private releaseVoice(key: VoiceKey, quick = false) {
    window.clearTimeout(this.dampers.get(key));
    this.dampers.delete(key);
    this.active.get(key)?.release(quick);
    this.active.delete(key);
  }

  private prepareSamples(decoder: BaseAudioContext = this.context!) {
    for (const layer of [9, 13, 4]) {
      if (this.buffers.has(layer) || this.loading.has(layer)) continue;
      const load = this.loadLayer(layer, decoder)
        .catch(error => console.warn(error))
        .finally(() => this.loading.delete(layer));
      this.loading.set(layer, load);
    }
  }

  private async loadLayer(layer: number, decoder: BaseAudioContext) {
    const response = await fetch(`${this.samplePath}/v${layer}.bin`);
    if (!response.ok) throw new Error("钢琴采样暂时不可用");
    const samples = splitLayer(await response.arrayBuffer());
    const decoded = new Map<number, AudioBuffer>();
    await Promise.all([...samples].map(async ([anchor, bytes]) => {
      decoded.set(anchor, await decoder.decodeAudioData(bytes));
    }));
    this.buffers.set(layer, decoded);
  }

  private createSampleVoice(midi: number, velocity: number, anchorMidi: number, buffer: AudioBuffer, bus: GainNode): Voice {
    const context = this.context!;
    const source = context.createBufferSource();
    const gain = context.createGain();
    source.buffer = buffer;
    source.playbackRate.value = 2 ** ((midi - anchorMidi) / 12);
    gain.gain.value = 0.07 + 0.97 * (velocity / 110) ** 1.65;
    source.connect(gain).connect(bus);
    source.start();
    return {
      release: (quick = false) => {
        const now = context.currentTime;
        gain.gain.cancelScheduledValues(now);
        gain.gain.setValueAtTime(Math.max(0.001, gain.gain.value), now);
        const tail = quick ? 0.025 : 0.55 + Math.max(0, 60 - midi) * .006;
        gain.gain.exponentialRampToValueAtTime(gain.gain.value * .001, now + tail);
        source.stop(now + tail + .06);
      },
    };
  }

  private createSynthVoice(midi: number, velocity: number, timbre: Timbre, bus: GainNode): Voice {
    const context = this.context!;
    const gain = context.createGain();
    const fundamental = 440 * 2 ** ((midi - 69) / 12);
    const now = context.currentTime;
    const filter = context.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(timbre === "musicbox" ? 9000 : Math.min(5200, fundamental * 7), now);
    filter.connect(gain);
    const partials = timbre === "musicbox" ? [[1, .80], [2, .16], [5.2, .09]]
      : timbre === "epiano" ? [[1, .9]] : [[1, .74], [2, .17], [3, .09]];
    const oscillators = partials.map(([ratio, amount]) => {
      const oscillator = context.createOscillator();
      const partial = context.createGain();
      oscillator.type = timbre === "piano" && ratio === 1 ? "triangle" : "sine";
      oscillator.frequency.value = fundamental * ratio;
      partial.gain.value = amount;
      if (timbre === "musicbox" && ratio > 1) partial.gain.exponentialRampToValueAtTime(.001, now + .35);
      oscillator.connect(partial).connect(filter);
      oscillator.start();
      return oscillator;
    });
    if (timbre === "epiano") {
      const modulator = context.createOscillator();
      const depth = context.createGain();
      modulator.frequency.value = fundamental * 2;
      depth.gain.setValueAtTime(fundamental * .6, now);
      depth.gain.exponentialRampToValueAtTime(1, now + .35);
      modulator.connect(depth).connect(oscillators[0].frequency);
      modulator.start(now);
      oscillators.push(modulator);
    }
    const peak = Math.min(0.62, 0.08 + (velocity / 127) * 0.54);
    gain.gain.setValueAtTime(0.001, now);
    const attackEnd = now + (timbre === "epiano" ? .018 : .008);
    const decayEnd = now + (timbre === "musicbox" ? 2.2 : 2.8);
    gain.gain.exponentialRampToValueAtTime(peak, attackEnd);
    gain.gain.exponentialRampToValueAtTime(.001, decayEnd);
    gain.connect(bus);
    return {
      release: (quick = false) => {
        const at = Math.max(context.currentTime, attackEnd);
        const decay = Math.min(1, (at - attackEnd) / (decayEnd - attackEnd));
        const level = peak * Math.pow(.001 / peak, decay);
        gain.gain.cancelScheduledValues(at);
        gain.gain.exponentialRampToValueAtTime(Math.max(.001, level), at);
        const tail = quick ? .025 : timbre === "musicbox" ? .65 : .26;
        gain.gain.exponentialRampToValueAtTime(.001, at + tail);
        oscillators.forEach((oscillator) => oscillator.stop(at + tail + .01));
      },
    };
  }
}
