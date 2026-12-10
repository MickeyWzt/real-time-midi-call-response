export type ParsedMidiMessage =
  | { type: "note-on"; channel: number; midi: number; velocity: number }
  | { type: "note-off"; channel: number; midi: number; velocity: number }
  | { type: "sustain"; channel: number; down: boolean; value: number };

export function parseMidiMessage(data: Uint8Array): ParsedMidiMessage | null {
  if (data.length < 3) return null;
  const [status, data1, data2] = data;
  const command = status & 0xf0;
  const channel = status & 0x0f;

  if (command === 0x90 && data2 > 0) {
    return { type: "note-on", channel, midi: data1, velocity: data2 };
  }
  if (command === 0x80 || (command === 0x90 && data2 === 0)) {
    return { type: "note-off", channel, midi: data1, velocity: data2 };
  }
  if (command === 0xb0 && data1 === 64) {
    return { type: "sustain", channel, down: data2 >= 64, value: data2 };
  }
  return null;
}
