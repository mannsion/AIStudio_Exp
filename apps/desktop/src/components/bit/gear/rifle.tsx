/** Hunting rifle with a scope, held forward; it comes with the camo hat (see `GEAR`). */
export function Rifle() {
  return <g strokeLinecap="round" strokeLinejoin="round" transform="rotate(-18)">
    <path d="M-16 -3 L-8 -3 L-4 -6 L22 -6 L22 -3.6 L-2 -3.6 L-4 0 L-12 3 Z" fill="var(--foreground)" />
    <rect x="-2" y="-11" width="16" height="3.6" rx="1.8" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="0.8" />
    <path d="M1 -7.4 V-5.6 M11 -7.4 V-5.6" stroke="var(--foreground)" strokeWidth="1.2" />
  </g>
}
