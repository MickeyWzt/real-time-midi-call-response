import type { DialoguePhase, ResponseIntent } from "../domain/types";

type ConcreteIntent = Exclude<ResponseIntent, "auto">;

export interface SessionState {
  armed: boolean;
  phase: DialoguePhase;
  requestedIntent: ResponseIntent;
  activeIntent: ConcreteIntent | null;
  intentHistory: ConcreteIntent[];
  round: number;
}

export type SessionAction =
  | { type: "ARM" }
  | { type: "FIRST_NOTE" }
  | { type: "SET_INTENT"; intent: ResponseIntent }
  | { type: "BOUNDARY"; intent: ConcreteIntent }
  | { type: "CONTINUE_INPUT" }
  | { type: "RESPONSE_READY" }
  | { type: "RESPONSE_FINISHED" }
  | { type: "GENERATION_FAILED" }
  | { type: "SKIP" }
  | { type: "PANIC" }
  | { type: "STOP" };

export const initialSessionState: SessionState = {
  armed: false,
  phase: "idle",
  requestedIntent: "auto",
  activeIntent: null,
  intentHistory: [],
  round: 0,
};

function finishRound(state: SessionState): SessionState {
  const history = state.activeIntent
    ? [...state.intentHistory, state.activeIntent].slice(-4)
    : state.intentHistory;
  return { ...state, phase: "listening", activeIntent: null, intentHistory: history, round: state.round + 1 };
}

export function sessionReducer(state: SessionState, action: SessionAction): SessionState {
  if (action.type === "ARM") return { ...state, armed: true };
  if (action.type === "FIRST_NOTE") return state.armed ? { ...state, phase: "listening" } : state;
  if (action.type === "SET_INTENT") return { ...state, requestedIntent: action.intent };
  if (action.type === "BOUNDARY") return { ...state, phase: "understanding", activeIntent: action.intent };
  if (action.type === "CONTINUE_INPUT") return { ...state, phase:"listening", activeIntent:null };
  if (action.type === "RESPONSE_READY") return { ...state, phase: "responding" };
  if (action.type === "RESPONSE_FINISHED" || action.type === "SKIP" || action.type === "GENERATION_FAILED") return finishRound(state);
  if (action.type === "PANIC") return { ...state, phase: "idle", activeIntent: null };
  if (action.type === "STOP") return initialSessionState;
  return state;
}
