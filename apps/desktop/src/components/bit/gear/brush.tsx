/** Paint brush: a handle, a ferrule and a loaded tip. */
export function Brush() {
  return <g strokeLinecap="round" strokeLinejoin="round" transform="rotate(30)">
    <rect x="-1.8" y="-14" width="3.6" height="18" rx="1.8" fill="var(--foreground)" />
    <rect x="-3" y="-20" width="6" height="7" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="0.8" />
    <path d="M-3 -20 Q0 -30 3 -20 Z" fill="var(--primary)" />
  </g>
}
