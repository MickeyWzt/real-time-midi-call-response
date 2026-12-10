const ANCHORS = [
  { midi: 48, name: "C3" }, { midi: 51, name: "Ds3" },
  { midi: 54, name: "Fs3" }, { midi: 57, name: "A3" },
  { midi: 60, name: "C4" }, { midi: 63, name: "Ds4" },
  { midi: 66, name: "Fs4" }, { midi: 69, name: "A4" },
  { midi: 72, name: "C5" }, { midi: 75, name: "Ds5" },
  { midi: 78, name: "Fs5" }, { midi: 81, name: "A5" },
] as const;

export interface SampleRegion {
  anchorMidi: number;
  url: string;
}

export function sampleRegionFor(midi: number, velocity: number): SampleRegion {
  let nearest: (typeof ANCHORS)[number] = ANCHORS[0];
  for (const anchor of ANCHORS) {
    if (Math.abs(anchor.midi - midi) < Math.abs(nearest.midi - midi)) nearest = anchor;
  }
  const layer = velocity >= 120 ? "v120-127" : velocity >= 96 ? "v96-119" : "v1-95";
  return {
    anchorMidi: nearest.midi,
    url: `/piano/autumn/${nearest.name}_${layer}.wav`,
  };
}
