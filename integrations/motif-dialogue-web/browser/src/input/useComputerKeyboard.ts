import { useEffect, useRef } from "react";
import { getComputerKeyBinding, type KeyboardLayout } from "../domain/keyboardMap";

interface ComputerKeyboardHandlers {
  layout: KeyboardLayout;
  onNoteOn: (midi: number, velocity: number, input: string) => void;
  onNoteOff: (midi: number, input: string) => void;
  onPanic: () => void;
}

export function useComputerKeyboard(handlers: ComputerKeyboardHandlers) {
  const latest = useRef(handlers);
  latest.current = handlers;

  useEffect(() => {
    const active = new Map<string, number>();
    const keydown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing ||
        (event.target instanceof HTMLElement && (event.target.isContentEditable ||
          event.target.closest('input:not([name="reply-model"]), select, textarea')))) return;
      const binding = getComputerKeyBinding(event, latest.current.layout);
      if (!binding || active.has(event.code)) return;
      event.preventDefault();
      active.set(event.code, binding.midi);
      latest.current.onNoteOn(binding.midi, 96, event.code);
    };
    const keyup = (event: KeyboardEvent) => {
      const midi = active.get(event.code);
      if (midi === undefined) return;
      event.preventDefault();
      active.delete(event.code);
      latest.current.onNoteOff(midi, event.code);
    };
    const panic = () => {
      active.clear();
      latest.current.onPanic();
    };
    const visibilityChange = () => { if (document.hidden) panic(); };
    window.addEventListener("keydown", keydown);
    window.addEventListener("keyup", keyup);
    window.addEventListener("blur", panic);
    document.addEventListener("visibilitychange", visibilityChange);
    return () => {
      window.removeEventListener("keydown", keydown);
      window.removeEventListener("keyup", keyup);
      window.removeEventListener("blur", panic);
      document.removeEventListener("visibilitychange", visibilityChange);
      panic();
    };
  }, []);
}
