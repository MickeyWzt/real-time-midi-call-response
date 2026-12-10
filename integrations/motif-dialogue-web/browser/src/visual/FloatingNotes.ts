import { keyCenter, pitchColor } from "../domain/pianoLayout";

const SYMBOLS = ["♪", "♫", "♩", "♬"] as const;
const TILE = 48;
const FONT_SIZE = 38;
const FRAME_MS = 1000 / 60;

interface Flight {
  midi: number;
  born: number;
  speed: number;
  targetSpeed: number;
  swayAmp: number;
  swayFreq: number;
  swayPhase: number;
  symbol: number;
  size: number;
}

// Each glyph is painted once in the reference font and ink, at double resolution.
function makeGlyphSheet() {
  const sheet = document.createElement("canvas");
  sheet.width = SYMBOLS.length * TILE * 2;
  sheet.height = 12 * TILE * 2;
  const ctx = sheet.getContext("2d")!;
  ctx.scale(2, 2);
  ctx.font = `400 ${FONT_SIZE}px "Inter", "Apple Symbols", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let pitch = 0; pitch < 12; pitch++) {
    ctx.fillStyle = pitchColor(pitch);
    SYMBOLS.forEach((symbol, i) => ctx.fillText(symbol, (i + 0.5) * TILE, (pitch + 0.5) * TILE));
  }
  return sheet;
}

export class FloatingNotes {
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly sheet: HTMLCanvasElement | null;
  private readonly flights: Flight[] = [];
  private readonly motion = matchMedia("(prefers-reduced-motion: reduce)");
  private frame: number | null = null;
  private width = 0;
  private height = 0;
  private dpr = 1;
  private leftEdge = 0;
  private whiteCount = 1;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d");
    this.sheet = this.ctx && makeGlyphSheet();
  }

  get pitches() { return this.flights.map(note => note.midi); }

  setRange(leftEdge: number, whiteCount: number) {
    this.leftEdge = leftEdge;
    this.whiteCount = whiteCount;
  }

  resize(width: number, height: number) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (width === this.width && height === this.height && dpr === this.dpr) return;
    this.width = width;
    this.height = height;
    this.dpr = dpr;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
  }

  press(midi: number) {
    if (!this.ctx) return;
    this.flights.push({
      midi, born: performance.now(),
      speed: 3.6 + Math.random() * 0.8,
      targetSpeed: 1.25 + Math.random() * 0.35,
      swayAmp: 10 + Math.random() * 14,
      swayFreq: 0.025 + Math.random() * 0.015,
      swayPhase: Math.random() * Math.PI * 2,
      symbol: Math.floor(Math.random() * SYMBOLS.length),
      size: 32 + Math.random() * 6,
    });
    if (this.frame === null) this.frame = requestAnimationFrame(this.draw);
  }

  clear() {
    if (this.frame !== null) cancelAnimationFrame(this.frame);
    this.frame = null;
    this.flights.length = 0;
    this.ctx?.resetTransform();
    this.ctx?.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  private draw = (now: number) => {
    const ctx = this.ctx!;
    ctx.resetTransform();
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const reduced = this.motion.matches;
    for (let i = this.flights.length - 1; i >= 0; i--) {
      const n = this.flights[i];
      const elapsed = Math.max(0, now - n.born);
      const age = Math.max(1, elapsed / FRAME_MS);
      const origin = this.width * (keyCenter(n.midi) - this.leftEdge) / this.whiteCount;
      let x = origin, y = this.height - 22, scale = 1, tilt = 0, alpha;
      if (reduced) {
        alpha = 1 - elapsed / 720;
      } else {
        // Closed form of the reference's 60 Hz velocity and scale easing.
        // A dropped frame or a 144 Hz display advances by the same distance in real time.
        const lift = n.targetSpeed * age + (n.speed - n.targetSpeed) * 0.94 * (1 - 0.94 ** age) / 0.06;
        y = this.height - 6 - lift;
        const swayFactor = Math.min(1, age / 25);
        const phase = age * n.swayFreq + n.swayPhase;
        x += Math.sin(phase) * n.swayAmp * swayFactor;
        tilt = Math.cos(phase) * 0.14 * swayFactor;
        scale = 1 - 0.65 * 0.84 ** age;
        const progress = 1 - y / Math.max(1, this.height);
        alpha = age < 10 ? Math.min(1, age / 8) : 1 - Math.max(0, progress - 0.62) / 0.36;
      }
      if (alpha <= 0.01) {
        this.flights.splice(i, 1);
        continue;
      }
      const zoom = this.dpr * scale * n.size / FONT_SIZE;
      const a = Math.cos(tilt) * zoom;
      const b = Math.sin(tilt) * zoom;
      ctx.setTransform(a, b, -b, a, this.dpr * x, this.dpr * y);
      ctx.globalAlpha = alpha;
      ctx.drawImage(this.sheet!, n.symbol * TILE * 2, (n.midi % 12) * TILE * 2, TILE * 2, TILE * 2,
        -TILE / 2, -TILE / 2, TILE, TILE);
    }
    this.frame = this.flights.length ? requestAnimationFrame(this.draw) : null;
  };
}
