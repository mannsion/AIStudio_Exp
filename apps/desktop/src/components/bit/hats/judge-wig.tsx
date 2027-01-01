const TOP = [[31.5, 14.5], [37, 11], [42.5, 9.6], [53.5, 9.6], [59, 11], [64.5, 14.5]]
const SIDE = [[25.5, 19.5], [25, 26], [25.5, 32.5], [26.5, 38.5]]

/** A judge's powdered wig: rolled curls over the top and down both sides, parted in the middle, where the antenna pokes through. */
export function JudgeWig() {
  return <g fill="var(--muted)" stroke="var(--foreground)" strokeWidth="1">
    {SIDE.flatMap(([x, y]) => [<circle key={`l${y}`} cx={x} cy={y} r="3.7" />, <circle key={`r${y}`} cx={96 - x} cy={y} r="3.7" />])}
    {TOP.map(([x, y]) => <circle key={x} cx={x} cy={y} r="3.8" />)}
  </g>
}
