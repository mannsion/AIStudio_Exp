/**
 * Levels for the trace graphs. A LoRA's push is spread fairly evenly (a style LoRA touches the whole picture), so a plain
 * 0…max scale paints everything nearly the same: the levels are stretched between the 5th and 99th percentile instead, so
 * where it pushes more than usual stands out.
 */
export function stretch(values: ArrayLike<number>): (value: number) => number {
  const sorted = Float32Array.from(values).filter((value) => Number.isFinite(value)).sort()
  if (!sorted.length) return () => 0
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))]
  const low = at(0.05), high = at(0.99)
  const span = high - low
  if (span <= 1e-12) return (value) => (value > 0 ? 0.5 : 0)
  return (value) => Math.min(1, Math.max(0, (value - low) / span))
}

/** Stops of a dark-to-hot ramp (black, violet, red, orange, pale yellow), readable over a picture and on a dark panel. */
const RAMP: readonly [number, number, number][] = [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]]

/** The heat color of a level 0…1 as [r, g, b]. */
export function heat(level: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, level)) * (RAMP.length - 1)
  const i = Math.min(RAMP.length - 2, Math.floor(t))
  const f = t - i
  const [a, b] = [RAMP[i], RAMP[i + 1]]
  return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)]
}
