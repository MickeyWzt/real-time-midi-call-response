export const variants = {
  original: { label: "原版", index: 0, role: undefined },
  jazz: { label: "爵士", index: 1, role: 0 },
  crd: { label: "CRD", index: 2, role: 1 },
} as const;

export type ModelVariant = keyof typeof variants;
export interface GenerationChoice { variant: ModelVariant; seed: number }

// Choose once from the captured duration, before generating any events. Both
// CRD checkpoints answer on the same role and use the same seeded decoder.
export function replyVariant(key: ModelVariant, notes: {start:number; end:number}[]) {
  if (key !== "crd" || !notes.length) return variants[key];
  const seconds = Math.max(...notes.map(n=>n.end))-Math.min(...notes.map(n=>n.start));
  return Math.round(100*seconds) >= 400 ? {...variants.crd,index:3 as const} : variants.crd;
}

// Mulberry32. Start each reply at its call's seed, including after a model switch.
export function seededRandom(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let n = Math.imul(seed ^ (seed >>> 15), seed | 1);
    n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
    return ((n ^ (n >>> 14)) >>> 0) / 4294967296;
  };
}
