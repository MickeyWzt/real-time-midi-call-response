const REST = 11_000 + 129 * 128;

function rows(first: number, limit: number) {
  const values = new Int32Array(limit - first + 1);
  for (let i = first; i < limit; i++) values[i - first] = i;
  values[limit - first] = REST;
  return values;
}

const time = rows(0, 10_000);
const duration = rows(10_000, 11_000);
const allInstruments = rows(11_000, REST);
const jazz = rows(11_000, 11_128);
const crd = rows(11_128, 11_256);
const prefill = Int32Array.of(REST);

export function slotRows(totalTokens: number, role?: number, intermediate = false) {
  if (intermediate) return prefill;
  switch ((totalTokens - 1) % 3) {
    case 0: return time;
    case 1: return duration;
    default: return role === 1 ? crd : role === 0 ? jazz : allInstruments;
  }
}
