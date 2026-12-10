import type { DialoguePhase } from "../domain/types";

interface StatusCopyProps {
  phase: DialoguePhase;
  armed: boolean;
  engineStatus: "ready" | "warming" | "error" | "unavailable";
  modelHint?: string;
  usedFallback?: boolean;
  onSkip: () => void;
}

export function StatusCopy({ phase, armed, engineStatus, modelHint, usedFallback, onSkip }: StatusCopyProps) {
  const busy = phase === "understanding" || phase === "responding";
  let status = modelHint || "自由演奏";
  if (armed) {
    if (phase === "understanding") status = "正在准备回应";
    else if (phase === "responding") status = usedFallback ? "正在播放动机回退" : "正在回应";
    else if (engineStatus === "error" || engineStatus === "unavailable") status = "回应未连接，可继续弹奏";
    else status = usedFallback ? "上句用了动机回退，可再弹一句" : "聆听中，弹奏一句后停下";
  }
  return <div className="session-status">
    <span role="status" aria-atomic="true">{status}</span>
    {busy && <button className="skip-button" type="button" onClick={onSkip}>跳过</button>}
  </div>;
}
