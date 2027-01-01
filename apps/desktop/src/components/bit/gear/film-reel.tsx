const HOLES = [0, 1, 2, 3, 4].map((i) => (i / 5) * Math.PI * 2)

/** A film reel with a strip of film running off it; the reel turns while it is held (`bit-reel`). */
export function FilmReel() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M7 -9 C15 -5 16 1 12 6" stroke="var(--foreground)" strokeWidth="4.6" fill="none" />
    <path d="M7 -9 C15 -5 16 1 12 6" stroke="var(--background)" strokeWidth="1.2" strokeDasharray="1.4 1.8" strokeLinecap="butt" fill="none" />
    <g className="bit-reel">
      <circle cx="0" cy="-14" r="10" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="1.3" />
      {HOLES.map((angle) => <circle key={angle} cx={Math.sin(angle) * 5.6} cy={-14 - Math.cos(angle) * 5.6} r="2.3" fill="var(--background)" />)}
      <circle cx="0" cy="-14" r="1.8" fill="var(--foreground)" />
    </g>
  </g>
}
