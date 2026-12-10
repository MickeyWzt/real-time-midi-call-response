import { InstrumentIcon } from "./InstrumentIcon";

interface DevicePickerProps {
  supported: boolean;
  status: "idle" | "requesting" | "connected" | "empty" | "denied" | "unsupported";
  devices: { id: string; name: string | null; manufacturer: string | null }[];
  selectedId: string;
  onConnect: () => void;
  onSelect: (id: string) => void;
}

export function DevicePicker({ supported, status, devices, selectedId, onConnect, onSelect }: DevicePickerProps) {
  if (status !== "connected") {
    const labels = {
      idle: supported ? "连接 MIDI" : "浏览器不支持 MIDI",
      requesting: "正在连接 MIDI",
      empty: "未发现 MIDI 设备",
      denied: "重新请求 MIDI 权限",
      unsupported: "浏览器不支持 Web MIDI",
      connected: "",
    };
    return <button className="device-button" type="button" onClick={onConnect}
      aria-label={labels[status]} title={labels[status]} disabled={!supported || status === "requesting"}>
      <InstrumentIcon name="midi" /><span>{labels[status]}</span>
    </button>;
  }

  return (
    <label className="device-picker">
      <span className="sr-only">MIDI 输入设备</span>
      <InstrumentIcon name="midi" />
      <select value={selectedId} onChange={(event) => onSelect(event.target.value)}>
        {devices.map((device) => <option key={device.id} value={device.id}>{device.name || device.manufacturer || "MIDI 设备"}</option>)}
      </select>
    </label>
  );
}
