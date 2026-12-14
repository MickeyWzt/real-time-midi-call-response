import { useCallback, useEffect, useReducer, useRef, useState, useSyncExternalStore } from "react";
import { PianoEngine, type Timbre } from "../audio/PianoEngine";
import { requestEnhancedResponseStream, type EnhancedResponse } from "../api/responseClient";
import { chooseIntent } from "../domain/director";
import { analyzePhrase, SilenceBoundary } from "../domain/phrase";
import type { CapturedNote, ResponseIntent, ScheduledNote } from "../domain/types";
import { PianoFeedback } from "./PianoFeedback";
import { BrowserModel } from "../model/BrowserModel";
import { maxPedalMs, pedalMs } from "../model/pianoPedal";
import { singleLine } from "../model/texture";
import type { ModelVariant } from "../model/variants";
import type { KeyboardLayout } from "../domain/keyboardMap";
import { useComputerKeyboard } from "../input/useComputerKeyboard";
import { useWebMidi } from "../input/useWebMidi";
import { initialSessionState, sessionReducer } from "./sessionReducer";

const nowSeconds = () => performance.now() / 1000;
// Keep close attacks in the playback buffer together. Their actual onsets
// stay distinct, even if the worker takes longer to decode the next voice.
const ATTACK_BUFFER_SECONDS = 0.05;

interface SavedCall {
  notes: CapturedNote[];
  seed: number;
  intent: Exclude<ResponseIntent, "auto">;
}

export function useDialogueSession(layout: KeyboardLayout) {
  const [state, dispatch] = useReducer(sessionReducer, initialSessionState);
  const [feedback] = useState(() => new PianoFeedback());
  const [browserModel] = useState(() => new BrowserModel());
  const modelState = useSyncExternalStore(browserModel.subscribe, browserModel.snapshot);
  const [onDevice, setOnDevice] = useState(true);
  const [variant, setVariant] = useState<ModelVariant>("crd");
  const [lastCall, setLastCall] = useState<SavedCall | null>(null);
  const [usedFallback, setUsedFallback] = useState(false);
  const engineChoice = useRef<Promise<boolean> | null>(null);
  const armTicket = useRef(0);
  const [audioError, setAudioError] = useState("");
  const [sustain, setSustainState] = useState(false);
  const [timbre, setTimbreState] = useState<Timbre>("piano");
  const [engineStatus, setEngineStatus] = useState<"ready" | "warming" | "error" | "unavailable">("warming");
  const [piano] = useState(() => new PianoEngine());
  const [boundary] = useState(() => new SilenceBoundary());
  const call = useRef<CapturedNote[]>([]);
  const activeStarts = useRef(new Map<string, { midi: number; start: number; velocity: number }>());
  const timers = useRef<number[]>([]);
  const processing = useRef(false);
  type PaperStream = {
    candidateTime: number;
    call: SavedCall;
    controller: AbortController;
    queuedOnsets: ScheduledNote[][];
    attackBuffer: ScheduledNote[];
    committed: boolean;
    responseStarted: boolean;
    played: ScheduledNote[];
    pedal: boolean;
    bufferUntilMs: number;
    playbackStartMs: number;
    finishAtMs: number;
    done: Promise<Pick<EnhancedResponse, "engine" | "engineStatus" | "fallbackReason"> | null>;
  };
  const speculative = useRef<PaperStream | null>(null);
  const requestResponse = useCallback((input: SavedCall, signal: AbortSignal,
    onNote: (note: ScheduledNote) => void) => onDevice
    ? browserModel.generate(input.notes, signal, onNote, { variant, seed: input.seed })
    : requestEnhancedResponseStream(input.notes, input.intent, signal, onNote), [browserModel, onDevice, variant]);

  const soundFailed = useCallback(() => setAudioError("声音未能启动，请点按琴键重试。"), []);
  const playStrike = useCallback((midi: number, velocity: number, voice: string | symbol) => {
    void piano.noteOn(midi, velocity, voice).then(() => setAudioError(""), soundFailed);
    feedback.press(voice, midi);
  }, [feedback, piano, soundFailed]);

  const clearTimers = useCallback(() => {
    timers.current.forEach((timer) => window.clearTimeout(timer));
    timers.current = [];
  }, []);

  const resetRound = useCallback(() => {
    speculative.current?.controller.abort();
    speculative.current = null;
    boundary.reset();
    call.current = [];
    activeStarts.current.clear();
    processing.current = false;
  }, [boundary]);

  const silence = useCallback(() => {
    clearTimers();
    piano.panic();
    feedback.clear();
    setSustainState(false);
    resetRound();
  }, [clearTimers, feedback, piano, resetRound]);

  const panic = useCallback(() => {
    silence();
    dispatch({ type: "PANIC" });
  }, [silence]);

  const noteOn = useCallback((midi: number, velocity: number, input: string) => {
    const voice = `${input}:${midi}`;
    const at = nowSeconds();
    playStrike(midi, velocity, voice);
    if (input === "demo" || !state.armed || state.phase === "responding" || state.phase === "understanding") return;
    if (state.phase === "idle") {
      dispatch({ type: "FIRST_NOTE" });
    }
    boundary.observeOnset(at);
    if (speculative.current && !speculative.current.committed) {
      speculative.current?.controller.abort();
      speculative.current = null;
      setEngineStatus("ready");
    }
    const previous = activeStarts.current.get(voice);
    if (previous) call.current.push({ ...previous, end: at });
    activeStarts.current.set(voice, { midi, start: at, velocity });
  }, [boundary, playStrike, state.armed, state.phase]);

  const noteOff = useCallback((midi: number, input: string) => {
    const voice = `${input}:${midi}`;
    if (!feedback.release(voice)) return;
    piano.noteOff(voice);
    const active = activeStarts.current.get(voice);
    if (!active) return;
    activeStarts.current.delete(voice);
    call.current.push({ ...active, end: Math.max(active.start + 0.01, nowSeconds()) });
  }, [feedback, piano]);

  const setSustain = useCallback((down: boolean) => {
    setSustainState(down);
    piano.setSustain(down);
  }, [piano]);

  const setTimbre = (value: Timbre) => { piano.timbre = value; setTimbreState(value); };
  useComputerKeyboard({ layout, onNoteOn: noteOn, onNoteOff: noteOff, onPanic: panic });
  const midi = useWebMidi({ onNoteOn: noteOn, onNoteOff: noteOff, onSustain: setSustain, onPanic: panic });
  const connectMidi = () => {
    void piano.unlock().catch(soundFailed);
    void midi.connect();
  };

  const scheduleOnset = useCallback((stream: PaperStream, notes: ScheduledNote[]) => {
    if (!stream.committed || stream.controller.signal.aborted) return;
    const now = performance.now();
    const offset = notes[0].start * 1000;
    // If decoding exhausts the buffer, slide the remaining phrase forward.
    // Notes delivered together still keep their musical onset intervals.
    stream.playbackStartMs = Math.max(stream.playbackStartMs, now - offset, stream.bufferUntilMs - offset);
    const startDelay = Math.max(0, stream.playbackStartMs + offset - now);
    const start = window.setTimeout(() => {
      if (stream.controller.signal.aborted) return;
      if (!stream.responseStarted) {
        stream.responseStarted = true;
        dispatch({ type: "RESPONSE_READY" });
      }
      stream.played.push(...notes);
      for (const note of notes) {
        const voice = Symbol("response");
        playStrike(note.midi, note.velocity, voice);
        timers.current.push(window.setTimeout(() => {
          if (!feedback.release(voice)) return;
          piano.noteOff(voice, stream.pedal ? pedalMs(note, stream.played) : 0);
        }, note.duration * 1000));
      }
    }, startDelay);
    for (const note of notes) {
      stream.finishAtMs = Math.max(stream.finishAtMs, now + startDelay + note.duration * 1000);
    }
    timers.current.push(start);
  }, [feedback, piano, playStrike]);

  const captureAt = useCallback((at: number) => [
    ...call.current,
    ...[...activeStarts.current.values()].map((active) => ({ ...active, end: at })),
  ].sort((a, b) => a.start - b.start), []);

  const saveInput = useCallback((notes: CapturedNote[]): SavedCall => ({
    notes,
    seed: crypto.getRandomValues(new Uint32Array(1))[0],
    intent: chooseIntent(analyzePhrase(notes), state.requestedIntent, state.intentHistory),
  }), [state.requestedIntent, state.intentHistory]);

  const startStream = useCallback((candidateTime: number, input: SavedCall) => {
    const controller = new AbortController();
    setEngineStatus("warming");
    const stream: PaperStream = {
      candidateTime,
      call: input,
      controller,
      queuedOnsets: [],
      attackBuffer: [],
      committed: false,
      responseStarted: false,
      played: [],
      pedal: piano.timbre === "piano" && !singleLine(input.notes) && input.notes.some(n => n.midi !== input.notes[0].midi),
      bufferUntilMs: 0,
      playbackStartMs: 0,
      finishAtMs: 0,
      done: Promise.resolve(null),
    };
    const flushAttacks = () => {
      if (controller.signal.aborted) return;
      const onsets = new Map<number, ScheduledNote[]>();
      for (const note of stream.attackBuffer) {
        const group = onsets.get(note.start);
        if (group) group.push(note);
        else onsets.set(note.start, [note]);
      }
      for (const group of onsets.values()) {
        if (stream.committed) scheduleOnset(stream, group);
        else stream.queuedOnsets.push(group);
      }
      stream.attackBuffer = [];
    };
    let firstReceivedMs: number | undefined;
    let firstGroup = true;
    stream.done = requestResponse(input, controller.signal, (note) => {
      if (controller.signal.aborted) return;
      const now = performance.now();
      firstReceivedMs ??= now;
      if (stream.attackBuffer.length && note.start > stream.attackBuffer[0].start + ATTACK_BUFFER_SECONDS) {
        // Decode ahead only when the first chord costs about as much time as
        // the interval to the next attack. Use the measured worker throughput.
        if (onDevice && firstGroup) {
          const cost = now - firstReceivedMs;
          const interval = (note.start - stream.attackBuffer[0].start) * 1000;
          const lead = Math.max(0, Math.min(650, 2 * cost - interval));
          stream.bufferUntilMs = now + lead;
        }
        firstGroup = false;
        flushAttacks();
      }
      stream.attackBuffer.push(note);
    }).then(result => {
      flushAttacks();
      return result;
    }).catch(() => null);
    speculative.current = stream;
    return stream;
  }, [requestResponse, scheduleOnset, piano, onDevice]);

  const playStream = useCallback(async (stream: PaperStream) => {
    processing.current = true;
    setLastCall(stream.call);
    setUsedFallback(false);
    dispatch({ type: "BOUNDARY", intent: stream.call.intent });
    stream.committed = true;
    stream.playbackStartMs = performance.now() + 80;
    stream.queuedOnsets.forEach(onset => scheduleOnset(stream, onset));
    stream.queuedOnsets = [];
    const enhanced = await stream.done;
    if (speculative.current !== stream || stream.controller.signal.aborted) return;
    if (!enhanced || stream.finishAtMs === 0) {
      setEngineStatus("error");
      dispatch({ type: "GENERATION_FAILED" });
      resetRound();
      return;
    }
    setEngineStatus(enhanced.engineStatus);
    setUsedFallback(enhanced.engine === "motif_fallback");
    const finishDelay = Math.max(0, stream.finishAtMs - performance.now()) + (stream.pedal ? maxPedalMs + 30 : 220);
    timers.current.push(window.setTimeout(() => {
      dispatch({ type: "RESPONSE_FINISHED" });
      resetRound();
      timers.current = [];
    }, finishDelay));
  }, [resetRound, scheduleOnset]);

  const selectVariant = useCallback((next: ModelVariant) => {
    if (next === variant || !onDevice) return;
    if (processing.current) {
      silence();
      dispatch({ type: "PANIC" });
    } else {
      speculative.current?.controller.abort();
      speculative.current = null;
    }
    setUsedFallback(false);
    setVariant(next);
  }, [onDevice, silence, variant]);

  const replay = useCallback(() => {
    if (!lastCall || !state.armed || !onDevice) return;
    silence();
    void playStream(startStream(nowSeconds(), lastCall));
  }, [lastCall, state.armed, onDevice, silence, playStream, startStream]);

  useEffect(() => {
    if (!state.armed || state.phase !== "listening") return;
    const interval = window.setInterval(() => {
      // A held bass or chord is still part of the player's phrase. Wait for
      // its key release so the model receives the full performed duration.
      if (call.current.length > 0 && activeStarts.current.size === 0) {
        const now = nowSeconds();
        const transition = boundary.tick(now);
        if (processing.current) return;
        let stream = speculative.current;
        // Precompute locally during silence. Any intervening attack aborts
        // this work, and only the original confirmed boundary permits sound.
        if (!transition && (!onDevice || stream || call.current.length < 2 || now - call.current.at(-1)!.end < .14)) return;
        if (!stream) {
          const captured = captureAt(now);
          if (captured.length < 2) {
            if (transition?.type === "commit") resetRound();
            return;
          }
          stream = startStream(transition?.candidateTime ?? now, saveInput(captured));
        }
        if (transition?.type === "commit") void playStream(stream);
      }
    }, 20);
    return () => window.clearInterval(interval);
  }, [boundary, captureAt, playStream, resetRound, saveInput, startStream, state.armed, state.phase, onDevice]);

  useEffect(() => {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 5000);
    let mounted = true;
    const discovery = fetch("/api/engine", { signal: controller.signal })
      .then((response) => response.json())
      .then((payload: { engine?: string; status?: "ready" | "warming" | "error" | "unavailable" | "on_device" }) => {
        const { engine, status } = payload;
        if (engine === "browser_amt" || !status || status === "on_device" || status === "unavailable") return true;
        if (mounted) setEngineStatus(status);
        return false;
      })
      .catch(() => true)
      .finally(() => window.clearTimeout(timeout));
    engineChoice.current = discovery;
    void discovery.then(local => {
      if (!mounted) return;
      setOnDevice(local);
      if (local) void browserModel.inspect();
    });
    return () => { mounted = false; window.clearTimeout(timeout); controller.abort(); armTicket.current++; browserModel.release(); };
  }, [browserModel]);

  useEffect(() => () => { clearTimers(); piano.panic(); }, [clearTimers, piano]);

  const arm = useCallback(async () => {
    const ticket = ++armTicket.current;
    try {
      await piano.unlock();
      setAudioError("");
    } catch { soundFailed(); return; }
    const local = await (engineChoice.current ?? true);
    if (ticket !== armTicket.current) return;
    if (local) {
      try { await browserModel.activate(); } catch { return; }
      if (ticket !== armTicket.current) return;
      setEngineStatus("ready");
    }
    dispatch({ type: "ARM" });
  }, [browserModel, piano, soundFailed]);

  const stop = useCallback(() => {
    armTicket.current++;
    browserModel.release();
    silence();
    setLastCall(null);
    setUsedFallback(false);
    dispatch({ type: "STOP" });
  }, [browserModel, silence]);

  const skip = useCallback(() => {
    silence();
    dispatch({ type: "SKIP" });
  }, [silence]);

  const setIntent = useCallback((intent: ResponseIntent) => dispatch({ type: "SET_INTENT", intent }), []);

  return { state, feedback, audioError, sustain, engineStatus, timbre, setTimbre, onDevice, browserModel, modelState,
    variant, selectVariant, canReplay: !!lastCall && state.armed && onDevice, replay, usedFallback,
    midi: { ...midi, connect: connectMidi }, arm, stop, skip, setIntent, setSustain, noteOn, noteOff, panic };
}
