/** Binoculars: two barrels and a bridge, held up at the eyes' height of the hand anchor. */
export function Binoculars() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <rect x="-9" y="-16" width="8" height="16" rx="3" fill="var(--foreground)" />
    <rect x="1" y="-16" width="8" height="16" rx="3" fill="var(--foreground)" />
    <rect x="-3" y="-11" width="6" height="4" fill="var(--muted-foreground)" />
    <circle cx="-5" cy="-17" r="3.4" fill="var(--primary)" stroke="var(--background)" strokeWidth="1" />
    <circle cx="5" cy="-17" r="3.4" fill="var(--primary)" stroke="var(--background)" strokeWidth="1" />
  </g>
}
