import { useMemo } from 'react'
import { cn } from '~/lib/utils'
import type { MergeCandidate, MergeCandidateOrigin, MergeResidency } from '~/plugins/model-studio/contracts/merge'

const CHIP_WIDTH = 188
const CHIP_HEIGHT = 46
const GAP_X = 44
const GAP_Y = 12
const PAD = 12

const DOT = { queued: 'bg-muted-foreground/50', merging: 'bg-primary animate-pulse', ready: 'bg-emerald-500', failed: 'bg-destructive', cancelled: 'bg-muted-foreground/40' } as const
const ORIGIN_LABEL: Record<MergeCandidateOrigin, string> = { manual: 'manual', sweep: 'sweep', plot: 'XY', optimizer: 'optimizer', agent: 'agent', import: 'import' }

type Placed = { candidate: MergeCandidate; depth: number; row: number }

/** Lays the candidates out as a tree by `parent`: roots on the left, children to the right, one row per leaf, a parent centered on its children. */
export function layoutLineage(candidates: readonly MergeCandidate[]): { placed: Placed[]; edges: { from: string; to: string }[]; rows: number; depth: number } {
  const byId = new Map(candidates.map((candidate) => [candidate.id, candidate]))
  const children = new Map<string, MergeCandidate[]>()
  const roots: MergeCandidate[] = []
  for (const candidate of candidates) {
    const parent = candidate.parent && candidate.parent !== candidate.id ? byId.get(candidate.parent) : undefined
    if (!parent) roots.push(candidate)
    else children.set(parent.id, [...(children.get(parent.id) ?? []), candidate])
  }
  const placed: Placed[] = []
  const edges: { from: string; to: string }[] = []
  const seen = new Set<string>()
  let nextRow = 0
  let maxDepth = 0
  const visit = (candidate: MergeCandidate, depth: number): number => {
    seen.add(candidate.id)
    maxDepth = Math.max(maxDepth, depth)
    const kids = (children.get(candidate.id) ?? []).filter((kid) => !seen.has(kid.id))
    let row: number
    if (!kids.length) row = nextRow++
    else {
      const rows = kids.map((kid) => { edges.push({ from: candidate.id, to: kid.id }); return visit(kid, depth + 1) })
      row = (rows[0]! + rows[rows.length - 1]!) / 2
    }
    placed.push({ candidate, depth, row })
    return row
  }
  for (const root of roots) visit(root, 0)
  // A cycle in `parent` would leave candidates unreached: show them as roots rather than losing them.
  for (const candidate of candidates) if (!seen.has(candidate.id)) visit(candidate, 0)
  return { placed, edges, rows: nextRow, depth: maxDepth }
}

/**
 * The lineage of an experiment's candidates: a tree by `parent` (forks, sweeps, plot cells, optimizer trials hang under the
 * candidate they started from). Each chip shows status, name, origin, score and whether it is in RAM. Click selects, Ctrl/⌘ or
 * Shift click adds to the selection (two are compared).
 */
export function LineageTree({ candidates, residency, experimentId, selected, best, onSelect }: {
  candidates: readonly MergeCandidate[]
  residency?: MergeResidency | null
  experimentId: string
  selected: readonly string[]
  /** a candidate to mark as the optimizer's best */
  best?: string | null
  onSelect: (id: string, additive: boolean) => void
}) {
  const layout = useMemo(() => layoutLineage(candidates), [candidates])
  const inRam = useMemo(() => new Set((residency?.entries ?? []).filter((entry) => entry.experiment === experimentId && entry.candidate).map((entry) => entry.candidate!)), [residency, experimentId])
  const position = (item: { depth: number; row: number }) => ({ x: PAD + item.depth * (CHIP_WIDTH + GAP_X), y: PAD + item.row * (CHIP_HEIGHT + GAP_Y) })
  const at = new Map(layout.placed.map((item) => [item.candidate.id, position(item)]))
  const width = PAD * 2 + (layout.depth + 1) * CHIP_WIDTH + layout.depth * GAP_X
  const height = PAD * 2 + Math.max(1, layout.rows) * CHIP_HEIGHT + Math.max(0, layout.rows - 1) * GAP_Y
  const top = Math.max(1, ...candidates.map((candidate) => candidate.score ?? 0))

  return <div data-merge="lineage" role="group" aria-label="Candidate lineage" className="relative" style={{ width, height }}>
    <svg width={width} height={height} className="pointer-events-none absolute inset-0 text-border" aria-hidden="true">
      {layout.edges.map((edge) => {
        const from = at.get(edge.from)
        const to = at.get(edge.to)
        if (!from || !to) return null
        const x1 = from.x + CHIP_WIDTH
        const y1 = from.y + CHIP_HEIGHT / 2
        const x2 = to.x
        const y2 = to.y + CHIP_HEIGHT / 2
        const mid = (x1 + x2) / 2
        const hot = selected.includes(edge.from) || selected.includes(edge.to)
        return <path key={`${edge.from}-${edge.to}`} d={`M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`} fill="none" stroke="currentColor" strokeWidth={hot ? 2 : 1.25}
          className={cn('transition-colors duration-150', hot && 'text-primary')} />
      })}
    </svg>
    {layout.placed.map(({ candidate }) => {
      const spot = at.get(candidate.id)!
      const on = selected.includes(candidate.id)
      const origin = candidate.origin ?? 'manual'
      return <button key={candidate.id} type="button" data-merge={`candidate:${candidate.id}`} aria-pressed={on}
        onClick={(event) => onSelect(candidate.id, event.ctrlKey || event.metaKey || event.shiftKey)}
        style={{ left: spot.x, top: spot.y, width: CHIP_WIDTH, height: CHIP_HEIGHT }}
        title={`${candidate.name} · ${candidate.status}${candidate.score != null ? ` · score ${candidate.score.toFixed(2)}` : ''}`}
        className={cn('absolute flex flex-col justify-center gap-0.5 rounded-lg border bg-card px-2.5 text-left outline-none transition-colors duration-150 focus-visible:ring-2 focus-visible:ring-ring/50',
          on ? 'border-primary bg-primary/10 ring-1 ring-primary/40' : 'border-border hover:border-primary/50')}>
        <span className="flex items-center gap-1.5">
          <span className={cn('size-2 shrink-0 rounded-full', DOT[candidate.status])} aria-hidden="true" />
          <span className="min-w-0 flex-1 truncate text-small font-medium">{candidate.name}</span>
          {best === candidate.id ? <span className="rounded bg-amber-500/15 px-1 text-[9px] font-medium text-amber-700 dark:text-amber-400">best</span> : null}
          <span className={cn('size-1.5 shrink-0 rounded-full', inRam.has(candidate.id) ? 'bg-primary' : 'bg-transparent ring-1 ring-muted-foreground/40')} title={inRam.has(candidate.id) ? 'In RAM' : 'Not in RAM'} />
        </span>
        <span className="flex items-center gap-1.5 text-[10px] text-muted-foreground">
          <span className="rounded bg-muted px-1">{ORIGIN_LABEL[origin]}</span>
          {candidate.saved ? <span className="rounded bg-emerald-500/15 px-1 text-emerald-700 dark:text-emerald-400">saved</span> : null}
          {candidate.score != null
            ? <span className="ml-auto flex items-center gap-1 tabular-nums"><span className="relative h-1 w-8 overflow-hidden rounded bg-muted"><span className="absolute inset-y-0 left-0 bg-primary" style={{ width: `${Math.min(100, (candidate.score / top) * 100)}%` }} /></span>{candidate.score.toFixed(2)}</span>
            : null}
        </span>
      </button>
    })}
  </div>
}
