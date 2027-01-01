/** Flask with a liquid line. */
export function Flask() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M-3 -24 V-15 L-9 -4 Q-10 -1 -7 -1 H7 Q10 -1 9 -4 L3 -15 V-24 Z" fill="var(--background)" fillOpacity="0.5" stroke="var(--foreground)" strokeWidth="1.4" />
    <path d="M-7 -8 L-9 -4 Q-10 -1 -7 -1 H7 Q10 -1 9 -4 L7 -8 Z" fill="var(--primary)" className="bit-liquid" />
    <path d="M-4.5 -24 H4.5" stroke="var(--foreground)" strokeWidth="1.8" />
  </g>
}
