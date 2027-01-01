/**
 * A stable hue for an arbitrary string id (family, tag, …), so lineages get visually
 * distinct colors with no per-name branching — new families need no code change here.
 */
export function hueFor(id: string): number {
  let hash = 0
  for (let i = 0; i < id.length; i++) {
    hash = (hash * 31 + id.charCodeAt(i)) >>> 0
  }
  return hash % 360
}

export function swatchStyle(id: string, opts: { saturation?: number; lightness?: number } = {}): { background: string; color: string; borderColor: string } {
  const hue = hueFor(id)
  const saturation = opts.saturation ?? 55
  const lightness = opts.lightness ?? 36
  return {
    background: `hsl(${hue} ${saturation}% ${lightness}% / 0.14)`,
    color: `hsl(${hue} ${saturation}% ${lightness}%)`,
    borderColor: `hsl(${hue} ${saturation}% ${lightness}% / 0.35)`,
  }
}
