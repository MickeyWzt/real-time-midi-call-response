import type { ResponseIntent } from "./types";
import type { PhraseProfile } from "./phrase";

type ConcreteIntent = Exclude<ResponseIntent, "auto">;

export function chooseIntent(
  profile: PhraseProfile,
  requested: ResponseIntent,
  history: ConcreteIntent[],
): ConcreteIntent {
  if (requested !== "auto") return requested;

  let choice: ConcreteIntent;
  if (profile.noteCount <= 3) choice = "imitate";
  else if (profile.repeatedTail) choice = "vary";
  else if (profile.closure === "open") choice = "complete";
  else if (profile.density >= 5) choice = "vary";
  else choice = profile.contour === "flat" ? "imitate" : "question";

  if (history.at(-1) !== choice) return choice;
  const alternatives: Record<ConcreteIntent, ConcreteIntent> = {
    imitate: "vary",
    vary: "question",
    complete: "question",
    question: "complete",
  };
  return alternatives[choice];
}
