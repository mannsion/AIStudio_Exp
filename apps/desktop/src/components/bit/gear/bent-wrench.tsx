/** A bent wrench with a smoke puff: the error prop. */
export function BentWrench() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M0 0 L0 -10 L8 -17 L8 -22" stroke="var(--muted-foreground)" strokeWidth="4" fill="none" />
    <path d="M8 -22 L4 -27 M8 -22 L12 -27" stroke="var(--muted-foreground)" strokeWidth="3" />
    <g className="bit-smoke" fill="var(--muted-foreground)" fillOpacity="0.55">
      <circle cx="-5" cy="-24" r="3" /><circle cx="-9" cy="-30" r="2.4" /><circle cx="-4" cy="-34" r="1.8" />
    </g>
  </g>
}
