/** Scissors, blades up, snipping while they are held (`bit-snip`). */
export function Scissors() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <g className="bit-snip-a">
      <path d="M0 -11 L-4 -27" stroke="var(--muted-foreground)" strokeWidth="2.4" />
      <path d="M0 -11 L3.2 -4.6" stroke="var(--foreground)" strokeWidth="2" />
      <circle cx="4.4" cy="-2.4" r="2.8" fill="none" stroke="var(--primary)" strokeWidth="1.8" />
    </g>
    <g className="bit-snip-b">
      <path d="M0 -11 L4 -27" stroke="var(--muted-foreground)" strokeWidth="2.4" />
      <path d="M0 -11 L-3.2 -4.6" stroke="var(--foreground)" strokeWidth="2" />
      <circle cx="-4.4" cy="-2.4" r="2.8" fill="none" stroke="var(--primary)" strokeWidth="1.8" />
    </g>
    <circle cx="0" cy="-11" r="1.2" fill="var(--foreground)" />
  </g>
}
