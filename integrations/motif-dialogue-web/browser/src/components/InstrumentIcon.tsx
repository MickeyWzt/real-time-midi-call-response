const paths = {
  midi: "M5.5 17.5a9 9 0 1 1 13 0L16 20h-2v-2h-4v2H8z M7 10v.1 M10 7.5v.1 M14 7.5v.1 M17 10v.1 M12 12v.1",
  play: "m8 5 10 7-10 7z",
  stop: "M6.5 6.5h11v11h-11z",
  left: "m14 6-6 6 6 6",
  right: "m10 6 6 6-6 6",
  down: "m6 9 6 6 6-6",
  settings: "M3 7h4m6 0h8M3 17h10m6 0h2 M13 7a3 3 0 1 1-6 0 3 3 0 0 1 6 0 M19 17a3 3 0 1 1-6 0 3 3 0 0 1 6 0",
} as const;

export function InstrumentIcon({ name }: { name: keyof typeof paths }) {
  return <svg className="instrument-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
    <path d={paths[name]} fill={name === "play" || name === "stop" ? "currentColor" : "none"}
      stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
  </svg>;
}
