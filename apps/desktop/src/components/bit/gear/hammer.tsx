/** Hammer; the anvil sits beside it (see {@link Anvil}). */
export function Hammer() {
  return <g className="bit-hammer" strokeLinecap="round" strokeLinejoin="round">
    <rect x="-1.8" y="-22" width="3.6" height="22" rx="1.8" fill="var(--foreground)" />
    <rect x="-8" y="-28" width="16" height="8" rx="2" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="1" />
  </g>
}

/** The anvil Bit hammers on, in the avatar's coordinates (drawn at its feet). */
export function Anvil() {
  return <g strokeLinejoin="round">
    <path d="M60 82 H92 Q92 86 88 87 L84 87 L84 92 H68 V87 H64 Q60 86 60 82 Z" fill="var(--foreground)" />
    <circle cx="76" cy="80" r="2.4" className="bit-glow" fill="var(--primary)" />
  </g>
}
