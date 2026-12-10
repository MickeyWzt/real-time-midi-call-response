import type { CapturedNote, ResponseIntent, ScheduledNote } from "../domain/types";

export interface EnhancedResponse {
  intent: Exclude<ResponseIntent, "auto">;
  notes: ScheduledNote[];
  engine: "controlled_amt" | "motif_fallback";
  engineStatus: "ready" | "warming" | "error" | "unavailable";
  fallbackReason: string | null;
}

const responseBody = (notes: CapturedNote[], intent: ResponseIntent) => {
  const origin = Math.min(...notes.map((note) => note.start));
  return JSON.stringify({
    intent,
    notes: notes.map((note) => ({
      midi: note.midi,
      velocity: note.velocity,
      start: note.start - origin,
      duration: Math.max(0.08, note.end - note.start),
    })),
  });
};

export async function requestEnhancedResponse(
  notes: CapturedNote[],
  intent: ResponseIntent,
  signal: AbortSignal,
): Promise<EnhancedResponse> {
  const response = await fetch("/api/respond", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: responseBody(notes, intent),
    signal,
  });
  if (!response.ok) throw new Error(`Response service returned ${response.status}`);
  const payload = await response.json() as {
    intent: EnhancedResponse["intent"];
    notes: ScheduledNote[];
    engine: EnhancedResponse["engine"];
    engine_status: EnhancedResponse["engineStatus"];
    fallback_reason?: string | null;
  };
  return {
    intent: payload.intent,
    notes: payload.notes,
    engine: payload.engine,
    engineStatus: payload.engine_status,
    fallbackReason: payload.fallback_reason ?? null,
  };
}

export async function requestEnhancedResponseStream(
  notes: CapturedNote[],
  intent: ResponseIntent,
  signal: AbortSignal,
  onNote: (note: ScheduledNote) => void,
): Promise<Pick<EnhancedResponse, "engine" | "engineStatus" | "fallbackReason">> {
  const response = await fetch("/api/respond/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/x-ndjson" },
    body: responseBody(notes, intent),
    signal,
  });
  if (!response.ok || !response.body) throw new Error(`Response stream returned ${response.status}`);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let engine: EnhancedResponse["engine"] = "controlled_amt";
  let engineStatus: EnhancedResponse["engineStatus"] = "warming";
  let fallbackReason: string | null = null;

  const acceptLine = (line: string) => {
    if (!line.trim()) return;
    const event = JSON.parse(line) as {
      type: "meta" | "note" | "done" | "error";
      engine?: EnhancedResponse["engine"];
      engine_status?: EnhancedResponse["engineStatus"];
      fallback_reason?: string | null;
      note?: ScheduledNote;
      detail?: string;
    };
    if (event.type === "error") throw new Error(event.detail ?? "Controlled AMT stream failed");
    if (event.engine) engine = event.engine;
    if (event.engine_status) engineStatus = event.engine_status;
    if (event.fallback_reason !== undefined) fallbackReason = event.fallback_reason;
    if (event.type === "note" && event.note) onNote(event.note);
  };

  while (true) {
    const { value, done } = await reader.read();
    pending += decoder.decode(value, { stream: !done });
    const lines = pending.split("\n");
    pending = lines.pop() ?? "";
    lines.forEach(acceptLine);
    if (done) break;
  }
  acceptLine(pending);
  return { engine, engineStatus, fallbackReason };
}
