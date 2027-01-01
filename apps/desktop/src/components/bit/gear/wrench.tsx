/** Wrench: a handle with an open jaw. */
export function Wrench() {
  return <g strokeLinecap="round" strokeLinejoin="round" transform="rotate(35)">
    <rect x="-2" y="-18" width="4" height="22" rx="2" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="1" />
    <path d="M-6 -26 L-6 -18 L-2 -18 L-2 -22 L2 -22 L2 -18 L6 -18 L6 -26 Q0 -30 -6 -26 Z" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="1" />
  </g>
}
