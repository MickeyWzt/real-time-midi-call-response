import type { ResponseIntent } from "../domain/types";
import { InstrumentIcon } from "./InstrumentIcon";

const intentNames = { auto: "自动", imitate: "模仿", vary: "变化", complete: "补全", question: "反问" };

interface IntentControlProps {
  value: ResponseIntent;
  onChange: (intent: ResponseIntent) => void;
}

export function IntentControl({ value, onChange }: IntentControlProps) {
  return <label className="intent-control">
    <span>乐句标记</span>
    <span className="select-wrap">
      <select aria-label="乐句标记" value={value} onChange={(event) => onChange(event.target.value as ResponseIntent)}>
        {Object.entries(intentNames).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
      </select>
      <InstrumentIcon name="down" />
    </span>
  </label>;
}
