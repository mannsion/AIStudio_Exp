const PUFFS = [[-5, -18.5, 3], [0, -20.5, 3.4], [5, -18.5, 3], [-2.6, -23, 2.6], [2.8, -23.4, 2.4]]

/** A striped bucket of popcorn, heaped: Bit munches from it with his free hand while he watches (the `munch` state). */
export function Popcorn() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    {PUFFS.map(([x, y, r]) => <circle key={`${x}:${y}`} cx={x} cy={y} r={r} fill="var(--background)" stroke="var(--foreground)" strokeWidth="0.9" />)}
    <path d="M-8 -17 L-6 0 H6 L8 -17 Z" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1.2" />
    <path d="M-4.4 -17 L-3.3 0 M0 -17 V0 M4.4 -17 L3.3 0" stroke="var(--primary)" strokeWidth="2.2" strokeLinecap="butt" />
    <path d="M-8.6 -17 H8.6" stroke="var(--foreground)" strokeWidth="1.5" />
  </g>
}
