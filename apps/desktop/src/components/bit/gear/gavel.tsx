/** A judge's gavel held out by its handle; for a stamp the player swings the whole arm (`GAVEL`). */
export function Gavel() {
  return <g strokeLinecap="round" strokeLinejoin="round" transform="rotate(-35)">
    <rect x="-2.5" y="-1.7" width="18" height="3.4" rx="1.7" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="0.9" />
    <rect x="13" y="-7.5" width="9" height="15" rx="2.5" fill="var(--foreground)" />
    <path d="M15.2 -7.5 V7.5 M19.8 -7.5 V7.5" stroke="var(--muted-foreground)" strokeWidth="1" strokeLinecap="butt" />
  </g>
}
