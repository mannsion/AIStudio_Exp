/** A stable color per LoRA (its hash, else its loader name), used by strips, chips, graphs and overlays. */
export function loraColor(key: string): string {
  let hash = 2166136261
  for (let i = 0; i < key.length; i++) hash = Math.imul(hash ^ key.charCodeAt(i), 16777619)
  return `hsl(${(hash >>> 0) % 360} 65% 52%)`
}

/** The key a LoRA is identified by on screen: its sha256, else its loader name. */
export const loraKey = (lora: { sha256: string; lora: string }) => lora.sha256 || lora.lora

/** The same color with an alpha, for overlays (`hsl(h s l)` becomes `hsl(h s l / a)`). */
export const withAlpha = (color: string, alpha: number) => color.replace(/\)$/, ` / ${alpha})`)
