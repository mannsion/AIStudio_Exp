/** Magnifying glass with a marker tucked beside it. */
export function Magnifier() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M2 -2 L-5 -10" stroke="var(--foreground)" strokeWidth="3" />
    <circle cx="-8" cy="-15" r="7" fill="var(--background)" fillOpacity="0.55" stroke="var(--foreground)" strokeWidth="1.8" />
    <rect x="5" y="-17" width="4" height="15" rx="1.5" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="0.8" transform="rotate(12 7 -10)" />
  </g>
}
