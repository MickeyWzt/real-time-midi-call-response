import { sampleRegionFor } from "./sampleMap";

interface Voice {
  release: (quick?: boolean) => void;
}
type VoiceKey = string | symbol;
export type Timbre = "piano" | "musicbox" | "epiano";

export class PianoEngine {
  timbre: Timbre = "piano";
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private readonly buffers = new Map<string, AudioBuffer>();
  private readonly loading = new Map<string, Promise<AudioBuffer>>();
  private readonly active = new Map<VoiceKey, Voice>();
  private readonly pending = new Map<VoiceKey, { released: boolean }>();
  private readonly sustained = new Set<VoiceKey>();
  private sustainDown = false;

  get ready() {
    return this.context?.state === "running";
  }

  async unlock() {
    if (!this.context) {
      this.context = new AudioContext({ latencyHint: "interactive" });
      this.master = this.context.createGain();
      this.compressor = this.context.createDynamicsCompressor();
      this.master.gain.value = 0.72;
      this.compressor.threshold.value = -13;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 5;
      this.master.connect(this.compressor).connect(this.context.destination);
    }
    if (this.context.state !== "running") await this.context.resume();
  }

  async noteOn(midi: number, velocity: number, key: VoiceKey) {
    const timbre = this.timbre;
    const attack = { released: false };
    this.pending.set(key, attack);
    try {
      if (!this.ready) await this.unlock();
    } finally {
      if (this.pending.get(key) === attack && !this.ready) this.pending.delete(key);
    }
    if (this.pending.get(key) !== attack) return;
    this.pending.delete(key);
    this.sustained.delete(key);
    this.releaseVoice(key, true);
    const region = sampleRegionFor(midi, velocity);
    const buffer = timbre === "piano" ? this.buffers.get(region.url) : undefined;
    const voice = buffer
      ? this.createSampleVoice(midi, velocity, region.anchorMidi, buffer)
      : this.createSynthVoice(midi, velocity, timbre);
    this.active.set(key, voice);
    if (attack.released) this.noteOff(key);
    if (!buffer && timbre === "piano" && import.meta.env.VITE_AUTUMN_SAMPLES === "true") {
      void this.load(region.url).catch((error) => console.warn(error));
    }
  }

  noteOff(key: VoiceKey) {
    const pending = this.pending.get(key);
    if (pending) pending.released = true;
    if (this.sustainDown) {
      this.sustained.add(key);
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

  panic() {
    this.sustainDown = false;
    this.pending.clear();
    this.sustained.clear();
    for (const key of this.active.keys()) this.releaseVoice(key, true);
  }

  private releaseVoice(key: VoiceKey, quick = false) {
    this.active.get(key)?.release(quick);
    this.active.delete(key);
  }

  private async load(url: string) {
    if (this.buffers.has(url)) return this.buffers.get(url)!;
    const pending = this.loading.get(url);
    if (pending) return pending;
    const promise = fetch(url)
      .then((response) => {
        if (!response.ok) throw new Error(`Piano sample unavailable: ${url}`);
        return response.arrayBuffer();
      })
      .then((data) => this.context!.decodeAudioData(data))
      .then((buffer) => {
        this.buffers.set(url, buffer);
        this.loading.delete(url);
        return buffer;
      })
      .catch((error) => {
        this.loading.delete(url);
        throw error;
      });
    this.loading.set(url, promise);
    return promise;
  }

  private createSampleVoice(midi: number, velocity: number, anchorMidi: number, buffer: AudioBuffer): Voice {
    const context = this.context!;
    const source = context.createBufferSource();
    const gain = context.createGain();
    source.buffer = buffer;
    source.playbackRate.value = 2 ** ((midi - anchorMidi) / 12);
    gain.gain.value = Math.min(1, 0.18 + (velocity / 127) * 0.82);
    source.connect(gain).connect(this.master!);
    source.start();
    return {
      release: (quick = false) => {
        const now = context.currentTime;
        gain.gain.cancelScheduledValues(now);
        gain.gain.setValueAtTime(Math.max(0.001, gain.gain.value), now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + (quick ? 0.025 : 0.42));
        source.stop(now + (quick ? 0.04 : 0.48));
      },
    };
  }

  private createSynthVoice(midi: number, velocity: number, timbre: Timbre): Voice {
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
    gain.connect(this.master!);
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
