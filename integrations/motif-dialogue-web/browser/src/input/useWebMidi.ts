import { useCallback, useEffect, useRef, useState } from "react";
import { parseMidiMessage } from "./midiMessages";

interface WebMidiHandlers {
  onNoteOn: (midi: number, velocity: number, input: string) => void;
  onNoteOff: (midi: number, input: string) => void;
  onSustain: (down: boolean) => void;
  onPanic: () => void;
}

export function useWebMidi(handlers: WebMidiHandlers) {
  const latest = useRef(handlers);
  latest.current = handlers;
  const access = useRef<MIDIAccess | null>(null);
  const [inputs, setInputs] = useState<MIDIInput[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [status, setStatus] = useState<"idle" | "requesting" | "connected" | "empty" | "denied" | "unsupported">("idle");

  const attach = useCallback((input: MIDIInput | undefined) => {
    for (const candidate of access.current?.inputs.values() ?? []) candidate.onmidimessage = null;
    if (!input) return;
    input.onmidimessage = (event) => {
      if (!event.data) return;
      const message = parseMidiMessage(event.data);
      if (!message) return;
      const source = `midi-${input.id}-${message.channel}`;
      if (message.type === "note-on") latest.current.onNoteOn(message.midi, message.velocity, source);
      else if (message.type === "note-off") latest.current.onNoteOff(message.midi, source);
      else latest.current.onSustain(message.down);
    };
  }, []);

  const refresh = useCallback(() => {
    const available = [...(access.current?.inputs.values() ?? [])].filter((input) => input.state === "connected");
    setInputs(available);
    setSelectedId((current) => {
      const next = available.some((input) => input.id === current) ? current : (available[0]?.id ?? "");
      attach(available.find((input) => input.id === next));
      return next;
    });
    setStatus(available.length > 0 ? "connected" : "empty");
  }, [attach]);

  const connect = useCallback(async () => {
    if (!navigator.requestMIDIAccess) {
      setStatus("unsupported");
      return;
    }
    setStatus("requesting");
    try {
      const granted = await navigator.requestMIDIAccess({ sysex: false });
      access.current = granted;
      granted.onstatechange = () => {
        latest.current.onPanic();
        refresh();
      };
      refresh();
    } catch {
      setStatus("denied");
    }
  }, [refresh]);

  const select = useCallback((id: string) => {
    latest.current.onPanic();
    setSelectedId(id);
    attach(inputs.find((input) => input.id === id));
  }, [attach, inputs]);

  useEffect(() => () => {
    if (access.current) access.current.onstatechange = null;
    for (const input of access.current?.inputs.values() ?? []) input.onmidimessage = null;
    latest.current.onPanic();
  }, []);

  return { supported: Boolean(navigator.requestMIDIAccess), inputs, selectedId, status, connect, select };
}
