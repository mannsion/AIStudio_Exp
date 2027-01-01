import { Blend, Diff, type LucideIcon, Rotate3d, Sigma, Vote } from 'lucide-react'
import { cn } from '~/lib/utils'
import type { MergeMethodId } from '~/plugins/model-studio/contracts/merge'
import { type MergeMethodGroup, MERGE_METHODS } from '~/plugins/model-studio/domain/merge/methods'

export { formatBytes } from '~/plugins/model-studio/domain/merge/estimate'

/*
 * One palette for the whole Merge Exp page. A source keeps its color everywhere (badges, canvas ports and edges, chart lines,
 * overlays); heat colors are built from theme variables with color-mix, so they follow light and dark by themselves.
 */

/** The source colors in letter order: A blue, B orange, C green, D purple, E red, F teal, G yellow, H pink (then they repeat). */
export const SOURCE_COLORS = ['#3b82f6', '#f97316', '#10b981', '#a855f7', '#ef4444', '#14b8a6', '#eab308', '#ec4899'] as const

/** Letters on a light color need dark ink (yellow, green, teal). */
const DARK_INK = new Set([2, 5, 6])

const indexOf = (letter: string) => Math.max(0, letter.toUpperCase().charCodeAt(0) - 65) % SOURCE_COLORS.length

/** The color of a source letter (A, B, C…). Anything that is not a letter (an operation id) gets a neutral color. */
export function sourceColor(letter: string): string {
  return /^[A-Za-z]$/.test(letter) ? SOURCE_COLORS[indexOf(letter)]! : 'var(--muted-foreground)'
}

/** The ink that reads on a source's color. */
export const sourceInk = (letter: string) => /^[A-Za-z]$/.test(letter) && DARK_INK.has(indexOf(letter)) ? '#0b0b0d' : '#ffffff'

const BADGE_SIZE = { xs: 'size-4 rounded text-[9px]', sm: 'size-5 rounded-md text-[11px]', md: 'size-6 rounded-md text-small' } as const

/** A source's letter, a rounded square in its color. */
export function SourceBadge({ id, size = 'md', className }: { id: string; size?: 'xs' | 'sm' | 'md'; className?: string }) {
  return <span aria-label={`Source ${id}`} className={cn('grid shrink-0 place-items-center font-sans font-bold leading-none tabular-nums', BADGE_SIZE[size], className)}
    style={{ background: sourceColor(id), color: sourceInk(id) }}>{id}</span>
}

const GLYPH: Record<MergeMethodGroup, LucideIcon> = { blend: Blend, difference: Diff, consensus: Vote, average: Sigma, structure: Rotate3d }

/** The icon of a method's group (blend, difference, consensus, average, structure). */
export function glyphOf(method: MergeMethodId): LucideIcon {
  return GLYPH[MERGE_METHODS[method]?.group ?? 'blend']
}

/** A small icon for an operation's method. */
export function OpGlyph({ method, className }: { method: MergeMethodId; className?: string }) {
  const Icon = glyphOf(method)
  return <Icon aria-hidden className={cn('size-3.5 shrink-0', className)} />
}

export type HeatScale = 'alpha' | 'magnitude' | 'diverging' | 'unit'

const clamp = (value: number, low = 0, high = 1) => Math.min(high, Math.max(low, Number.isFinite(value) ? value : low))
const pct = (value: number) => `${Math.round(value * 1000) / 10}%`

/**
 * A cell color for a value. `alpha`: 0 slate, 1 the primary color, above 1 deeper. `magnitude`: 0 clear, 1 amber to red.
 * `diverging`: -1 blue, 0 neutral, +1 red. `unit`: 0 neutral, 1 emerald. CSS strings, so they work as backgrounds anywhere.
 */
export function heatColor(value: number, scale: HeatScale): string {
  switch (scale) {
    case 'alpha': {
      const t = clamp(value)
      const base = `color-mix(in oklab, var(--primary) ${pct(t)}, color-mix(in oklab, var(--muted-foreground) 28%, var(--background)))`
      return value > 1 ? `color-mix(in oklab, var(--foreground) ${pct(clamp(value - 1) * 0.4)}, ${base})` : base
    }
    case 'magnitude': {
      const t = clamp(value)
      if (t <= 0.004) return 'transparent'
      return `color-mix(in oklab, color-mix(in oklab, #dc2626 ${pct(t)}, #f59e0b) ${pct(0.2 + 0.8 * t)}, transparent)`
    }
    case 'diverging': {
      const t = clamp(value, -1, 1)
      return `color-mix(in oklab, ${t < 0 ? '#3b82f6' : '#ef4444'} ${pct(Math.abs(t))}, var(--muted))`
    }
    case 'unit':
      return `color-mix(in oklab, #10b981 ${pct(clamp(value))}, var(--muted))`
  }
}

/** α with two decimals and no trailing zeros (0.5, 0.25, 1). */
export function formatAlpha(value: number): string {
  return Number.isFinite(value) ? String(Math.round(value * 100) / 100) : '–'
}

/** A share as a percent (0.254 → "25%"). */
export function formatPercent(value: number, digits = 0): string {
  return Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : '–'
}

/** The dot color of a candidate, render or analysis status. */
export const STATUS_DOT: Record<string, string> = {
  queued: 'bg-muted-foreground/50', merging: 'bg-primary animate-pulse', running: 'bg-primary animate-pulse', rendering: 'bg-primary animate-pulse',
  ready: 'bg-emerald-500', complete: 'bg-emerald-500', done: 'bg-emerald-500', failed: 'bg-destructive', cancelled: 'bg-muted-foreground/30',
}

/** A status dot (decoration: the status is named by the text beside it or the tooltip). */
export function StatusDot({ status, className }: { status: string; className?: string }) {
  return <span aria-hidden className={cn('inline-block size-1.5 shrink-0 rounded-full', STATUS_DOT[status] ?? 'bg-muted-foreground/50', className)} />
}

/** A skeleton block: the shimmer every loading panel uses. */
export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden className={cn('animate-pulse rounded bg-muted', className)} />
}

/** A gradient tile with the source letter, for models that have no preview picture. */
export function SourceTile({ id, className }: { id: string; className?: string }) {
  const color = sourceColor(id)
  return <div aria-hidden className={cn('grid place-items-center font-sans font-bold', className)}
    style={{ background: `linear-gradient(135deg, ${color}, color-mix(in oklab, ${color} 45%, #0b0b0d))`, color: sourceInk(id) }}>{id}</div>
}
