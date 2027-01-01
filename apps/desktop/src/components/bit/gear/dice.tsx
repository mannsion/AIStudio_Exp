/** A die with pips; the avatar's roll animation spins it. */
export function Dice() {
  return <g className="bit-dice" strokeLinecap="round" strokeLinejoin="round">
    <rect x="-8" y="-20" width="16" height="16" rx="3.5" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1.3" />
    {[[-3.6, -16.4], [3.6, -16.4], [0, -12], [-3.6, -7.6], [3.6, -7.6]].map(([x, y]) => <circle key={`${x}${y}`} cx={x} cy={y} r="1.3" fill="var(--foreground)" />)}
  </g>
}
