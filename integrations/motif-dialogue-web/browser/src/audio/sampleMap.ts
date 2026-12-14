// Alexander Holm, Salamander Grand Piano V3. See public/piano/grand/credits.txt.
export function sampleRegionFor(midi: number, velocity: number) {
  const anchorMidi = Math.min(108, Math.max(21, 3 * Math.round(midi / 3)));
  const layer = velocity < 55 ? 4 : velocity < 89 ? 9 : 13;
  return { anchorMidi, layer };
}

// Thirty little-endian byte counts, then thirty independent MP3 streams.
export function splitLayer(data: ArrayBuffer) {
  const header = new DataView(data, 0, 120);
  const samples = new Map<number, ArrayBuffer>();
  let at = 120;
  for (let i = 0; i < 30; i++) {
    const length = header.getUint32(4 * i, true);
    if (!length || at + length > data.byteLength) throw new Error("钢琴采样不完整");
    samples.set(21 + i * 3, data.slice(at, at + length));
    at += length;
  }
  if (at !== data.byteLength) throw new Error("钢琴采样长度不符");
  return samples;
}
