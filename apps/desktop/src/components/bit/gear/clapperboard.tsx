/** A clapperboard: the slate with its striped top and the clapstick hinged at its left end, held open (see `bit-clapstick` in the
 * avatar's styles); the player snaps it shut for a clap (`CLAPSTICK`). */
export function Clapperboard() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <rect x="-11" y="-18" width="22" height="15" rx="1.5" fill="var(--foreground)" />
    <path d="M-8 -11.5 H7 M-8 -8 H3 M-8 -4.8 H5" stroke="var(--background)" strokeWidth="1" opacity="0.7" />
    <rect x="-11" y="-18" width="22" height="3.6" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1" />
    <path d="M-7 -18 L-4.6 -14.4 M-1 -18 L1.4 -14.4 M5 -18 L7.4 -14.4" stroke="var(--foreground)" strokeWidth="2" strokeLinecap="butt" />
    <g className="bit-clapstick">
      <rect x="-11" y="-22.4" width="22" height="4" rx="0.8" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1" />
      <path d="M-7.4 -22.4 L-5 -18.4 M-1.4 -22.4 L1 -18.4 M4.6 -22.4 L7 -18.4" stroke="var(--foreground)" strokeWidth="2" strokeLinecap="butt" />
    </g>
  </g>
}
