import { ArrowDown, ArrowUp, ChevronRight, ChevronsDownUp, ChevronsUpDown, Layers, Search } from 'lucide-react'
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { ToggleChip } from '~/components/ui/badge'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { cn } from '~/lib/utils'
import type { MergeCompareResult, MergeKeyStats, MergeWeights } from '../../contracts/merge'
import { componentStrip, normalizeKey, type ArchitectureView } from '../../domain/merge/architectures'
import { compileRules } from '../../domain/merge/matrix'
import { formatAlpha, heatColor } from './theme'

const ROW = 24
const OVERSCAN = 12
const NO_BLOCK = '(no block)'

/** One tensor of the model being merged: its key as the file has it, its shape and, when known, its size. */
export type TensorInfo = { name: string; shape: number[]; numel?: number; dtype?: string }

type Row = {
  name: string
  /** the key without the model prefix, as rules see it */
  key: string
  shape: number[]
  numel: number
  block: string | null
  element: string | null
  alpha: number
  stats: MergeKeyStats | null
}
type Item = { kind: 'group'; block: string; count: number; numel: number; alpha: number; open: boolean } | { kind: 'row'; row: Row }
type SortKey = 'key' | 'numel' | 'alpha' | 'rel' | 'cos' | 'conflict'

const compact = (n: number) => n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e7 ? `${Math.round(n / 1e6)}M` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n)
const anchored = (pattern: string): RegExp | null => { try { return new RegExp(`^(?:${pattern})`) } catch { return null } }

/** The filter box: plain text matches anywhere in the key, `/pattern/` is a regular expression. */
function filterOf(text: string): { test: (name: string) => boolean; bad: boolean } {
  const trimmed = text.trim()
  if (!trimmed) return { test: () => true, bad: false }
  const slashed = /^\/(.+)\/$/.exec(trimmed)
  if (slashed) {
    try { const re = new RegExp(slashed[1], 'i'); return { test: (name) => re.test(name), bad: false } } catch { return { test: () => true, bad: true } }
  }
  const needle = trimmed.toLowerCase()
  return { test: (name) => name.toLowerCase().includes(needle), bad: false }
}

/**
 * Every tensor of the model as a table, grouped by the block it belongs to: key, shape, size, block, element and the α the
 * weights (custom rules first, then the matrix) give it. With a compare analysis, each member also shows how far its tensor
 * is from the anchor's (rel, cos) as small bars, and the share of elements whose task vectors disagree. Click a row to focus
 * its cell in the weight matrix. The list is windowed, so thousands of rows stay fast.
 */
export function TensorInspector({ tensors, view, weights, analysis, onFocus, strip }: {
  tensors: readonly TensorInfo[]
  view: ArchitectureView
  weights: MergeWeights
  analysis: MergeCompareResult | null
  /** The cell of the matrix a clicked tensor belongs to. */
  onFocus: (block: string, element: string) => void
  /** Defaults to the prefixes of the architecture's component. */
  strip?: readonly string[]
}) {
  const prefixes = strip ?? componentStrip(view.architecture, view.component)
  const [filter, setFilter] = useState('')
  const [grouped, setGrouped] = useState(true)
  const [sort, setSort] = useState<{ by: SortKey; down: boolean }>({ by: 'key', down: false })
  const [closed, setClosed] = useState<ReadonlySet<string>>(() => new Set())
  const [picked, setPicked] = useState<string | null>(null)
  const [scroll, setScroll] = useState({ top: 0, height: 420 })
  const body = useRef<HTMLDivElement>(null)

  // block and element of every key: the same longest-pattern-first order the compiled rules use
  const rows = useMemo<Row[]>(() => {
    const order = view.blocks.map((block, at) => ({ block, at })).sort((a, b) => b.block.pattern.length - a.block.pattern.length || a.at - b.at)
      .flatMap(({ block }) => { const re = anchored(block.pattern); return re ? [{ id: block.id, re }] : [] })
    const elements = new Map(view.elements.map((element) => [element.id, element]))
    const custom = (weights.rules ?? []).flatMap(([pattern, alpha]) => { const re = anchored(pattern); return re ? [{ re, alpha }] : [] })
    const compiled = compileRules(view, weights).flatMap(([pattern, alpha]) => { const re = anchored(pattern); return re ? [{ re, alpha }] : [] })
    const stats = new Map<string, MergeKeyStats>()
    for (const item of analysis?.keys ?? []) stats.set(item.key, item)
    return tensors.map((tensor) => {
      const key = normalizeKey(tensor.name, prefixes)
      let block: string | null = null
      let element: string | null = null
      for (const candidate of order) {
        const hit = candidate.re.exec(key)
        if (!hit) continue
        block = candidate.id
        const rest = key.slice(hit[0].length)
        const ids = view.applicable[block] ?? []
        const named = ids.find((id) => { const pattern = elements.get(id)?.pattern; return pattern ? new RegExp(pattern).test(rest) : false })
        element = named ?? ids.find((id) => elements.get(id)?.pattern === '') ?? ids[0] ?? null
        break
      }
      let alpha = weights.default
      const decided = custom.find((rule) => rule.re.test(key)) ?? compiled.find((rule) => rule.re.test(key))
      if (decided) alpha = decided.alpha
      return {
        name: tensor.name, key, shape: tensor.shape, numel: tensor.numel ?? tensor.shape.reduce((product, size) => product * size, 1),
        block, element, alpha, stats: stats.get(tensor.name) ?? stats.get(key) ?? null,
      }
    })
  }, [tensors, view, weights, analysis, prefixes])

  const members = useMemo(() => (analysis ? analysis.members.filter((member) => member !== analysis.anchor) : []), [analysis])
  const hasConflict = useMemo(() => Boolean(analysis && rows.some((row) => row.stats?.conflict !== undefined)), [analysis, rows])
  const relMax = useMemo(() => {
    let top = 0
    for (const row of rows) for (const value of Object.values(row.stats?.rel ?? {})) top = Math.max(top, value)
    return top > 0 ? top : 1
  }, [rows])

  const metric = (row: Row, by: SortKey): number => {
    switch (by) {
      case 'numel': return row.numel
      case 'alpha': return row.alpha
      case 'rel': return Math.max(-1, ...Object.values(row.stats?.rel ?? {}))
      case 'cos': return Math.min(2, ...Object.values(row.stats?.cos ?? {}))
      case 'conflict': return row.stats?.conflict ?? -1
      default: return 0
    }
  }

  const test = useMemo(() => filterOf(filter), [filter])
  const items = useMemo<Item[]>(() => {
    const visible = rows.filter((row) => test.test(row.name))
    const ordered = sort.by === 'key' ? (sort.down ? [...visible].sort((a, b) => b.name.localeCompare(a.name, undefined, { numeric: true })) : visible)
      : [...visible].sort((a, b) => (metric(a, sort.by) - metric(b, sort.by)) * (sort.down ? -1 : 1))
    if (!grouped) return ordered.map((row) => ({ kind: 'row' as const, row }))
    const by = new Map<string, Row[]>()
    for (const row of ordered) { const id = row.block ?? NO_BLOCK; const list = by.get(id); if (list) list.push(row); else by.set(id, [row]) }
    const sequence = [...view.blocks.map((block) => block.id), NO_BLOCK].filter((id) => by.has(id))
    return sequence.flatMap((id) => {
      const list = by.get(id)!
      const numel = list.reduce((sum, row) => sum + row.numel, 0)
      const alpha = numel ? list.reduce((sum, row) => sum + row.alpha * row.numel, 0) / numel : weights.default
      const open = !closed.has(id)
      return [{ kind: 'group' as const, block: id, count: list.length, numel, alpha, open }, ...(open ? list.map((row) => ({ kind: 'row' as const, row })) : [])]
    })
  }, [rows, test, sort, grouped, closed, view.blocks, weights.default])

  // the window of items that is drawn
  useEffect(() => {
    const el = body.current
    if (!el) return
    const measure = () => setScroll((current) => (current.height === el.clientHeight ? current : { ...current, height: el.clientHeight }))
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  const start = Math.max(0, Math.floor(scroll.top / ROW) - OVERSCAN)
  const end = Math.min(items.length, Math.ceil((scroll.top + scroll.height) / ROW) + OVERSCAN)

  const shownCount = items.reduce((count, item) => count + (item.kind === 'row' ? 1 : 0), 0)
  const toggle = (id: string) => setClosed((current) => { const next = new Set(current); if (next.has(id)) next.delete(id); else next.add(id); return next })
  const setSortBy = (by: SortKey) => setSort((current) => (current.by === by ? { by, down: !current.down } : { by, down: by !== 'key' }))

  const memberColumn = 96
  const columns = `minmax(240px,1fr) 92px 50px 84px 84px 46px${members.map(() => ` ${memberColumn}px`).join('')}${hasConflict ? ' 52px' : ''}`
  const minWidth = 240 + 92 + 50 + 84 + 84 + 46 + members.length * memberColumn + (hasConflict ? 52 : 0) + 8 * 6

  if (!tensors.length) return <div data-merge="tensors"><EmptyState variant="box" icon={Layers} title="No tensors yet">Add a model to the recipe to list its tensors here.</EmptyState></div>

  const header = (by: SortKey, label: string, align = 'text-left') => <button type="button" onClick={() => setSortBy(by)} aria-label={`Sort by ${label}`}
    className={cn('inline-flex w-full items-center gap-0.5 truncate outline-none hover:text-foreground focus-visible:text-foreground', align === 'text-right' ? 'justify-end' : 'justify-start', sort.by === by && 'text-foreground')}>
    {label}{sort.by === by ? (sort.down ? <ArrowDown className="size-2.5" /> : <ArrowUp className="size-2.5" />) : null}
  </button>

  return <div data-merge="tensors" className="flex min-w-0 flex-col gap-2">
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <h3 className="font-serif text-ui font-semibold">Tensors</h3>
      <p className="min-w-0 flex-1 text-[11px] text-muted-foreground tabular-nums">
        {shownCount === rows.length ? `${rows.length.toLocaleString()} tensors` : `${shownCount.toLocaleString()} of ${rows.length.toLocaleString()} tensors`}
        {analysis ? ` · compared with ${analysis.anchor}` : ' · run a compare in the Analyze tab to see how far each one moved'}
      </p>
      <div className="relative">
        <Search className="pointer-events-none absolute top-1/2 left-2 size-3 -translate-y-1/2 text-muted-foreground" />
        <Input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Filter, or /regex/" aria-label="Filter tensors" spellCheck={false}
          className={cn('h-7 w-52 pl-7 font-mono text-[11px]', test.bad && 'border-destructive')} />
      </div>
      <ToggleChip active={grouped} onClick={() => setGrouped(!grouped)} title="Group the tensors by block">By block</ToggleChip>
      {grouped ? <>
        <Button type="button" variant="ghost" size="xs" onClick={() => setClosed(new Set(items.flatMap((item) => (item.kind === 'group' ? [item.block] : []))))} title="Collapse every group"><ChevronsDownUp className="size-3" /></Button>
        <Button type="button" variant="ghost" size="xs" onClick={() => setClosed(new Set())} title="Expand every group"><ChevronsUpDown className="size-3" /></Button>
      </> : null}
    </div>

    <div ref={body} onScroll={(event) => { const top = event.currentTarget.scrollTop; setScroll((current) => (Math.abs(current.top - top) < ROW / 2 ? current : { ...current, top })) }}
      className="relative h-[28rem] max-h-[60vh] overflow-auto rounded-md border border-border bg-card">
      <div style={{ minWidth }}>
        <div role="row" className="sticky top-0 z-10 grid items-center gap-x-1.5 border-b border-border bg-muted px-2 text-[10px] font-medium text-muted-foreground" style={{ gridTemplateColumns: columns, height: ROW }}>
          {header('key', 'Key')}
          <span className="truncate">Shape</span>
          {header('numel', 'Size', 'text-right')}
          <span className="truncate">Block</span>
          <span className="truncate">Element</span>
          {header('alpha', 'α', 'text-right')}
          {members.map((member) => <span key={member} className="flex items-center justify-center gap-1" title={`${member}: rel (top) and cos (bottom) against ${analysis?.anchor}`}>
            <span className="rounded-sm bg-muted-foreground/15 px-1 text-foreground">{member}</span>
            <button type="button" onClick={() => setSortBy('rel')} className={cn('hover:text-foreground', sort.by === 'rel' && 'text-foreground')} aria-label="Sort by rel">rel</button>
            <button type="button" onClick={() => setSortBy('cos')} className={cn('hover:text-foreground', sort.by === 'cos' && 'text-foreground')} aria-label="Sort by cos">cos</button>
          </span>)}
          {hasConflict ? header('conflict', 'Conflict', 'text-right') : null}
        </div>

        {items.length ? <div className="relative" style={{ height: items.length * ROW }}>
          {items.slice(start, end).map((item, at) => {
            const top = (start + at) * ROW
            if (item.kind === 'group') {
              return <button key={`g-${item.block}`} type="button" onClick={() => toggle(item.block)} aria-expanded={item.open}
                className="absolute inset-x-0 flex items-center gap-1.5 border-b border-border/60 bg-muted/60 px-2 text-left text-[11px] font-medium outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50" style={{ top, height: ROW }}>
                <ChevronRight className={cn('size-3 text-muted-foreground transition-transform duration-150', item.open && 'rotate-90')} />
                <span className="font-mono">{item.block}</span>
                <span className="text-[10px] font-normal text-muted-foreground tabular-nums">{item.count.toLocaleString()} {item.count === 1 ? 'tensor' : 'tensors'} · {compact(item.numel)} · mean α {formatAlpha(item.alpha)}</span>
              </button>
            }
            return <TensorRow key={item.row.name} row={item.row} top={top} columns={columns} members={members} conflict={hasConflict} relMax={relMax}
              selected={picked === item.row.name} onPick={() => {
                setPicked(item.row.name)
                if (item.row.block && item.row.element) onFocus(item.row.block, item.row.element)
              }} />
          })}
        </div> : <p className="px-3 py-6 text-center text-small text-muted-foreground">No tensor matches the filter.</p>}
      </div>
    </div>
  </div>
}

/** A bar scaled 0 to 1 in the heat color of its value. */
function Bar({ fraction, color, title }: { fraction: number; color: string; title: string }) {
  return <span className="block h-1.5 w-full overflow-hidden rounded-full bg-muted" title={title}>
    <span className="block h-full rounded-full" style={{ width: `${Math.round(Math.min(1, Math.max(0, fraction)) * 100)}%`, background: color }} />
  </span>
}

const TensorRow = memo(function TensorRow({ row, top, columns, members, conflict, relMax, selected, onPick }: {
  row: Row; top: number; columns: string; members: string[]; conflict: boolean; relMax: number; selected: boolean; onPick: () => void
}) {
  const stats = row.stats
  return <button type="button" role="row" onClick={onPick} disabled={!row.block} aria-selected={selected}
    title={row.block ? `${row.name}\nClick to focus ${row.block} · ${row.element} in the matrix` : `${row.name}\nBelongs to no block: it takes the default`}
    className={cn('absolute inset-x-0 grid items-center gap-x-1.5 px-2 text-left text-[11px] outline-none transition-colors duration-150 hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 disabled:cursor-default',
      selected && 'bg-primary/10')} style={{ top, height: ROW, gridTemplateColumns: columns }}>
    <span className="truncate font-mono text-[11px]">{row.name}</span>
    <span className="truncate font-mono text-[10px] text-muted-foreground tabular-nums">{row.shape.join('×') || 'scalar'}</span>
    <span className="text-right text-[10px] text-muted-foreground tabular-nums">{compact(row.numel)}</span>
    <span className="truncate text-[10px] text-muted-foreground">{row.block ?? <span className="italic">none</span>}</span>
    <span className="truncate text-[10px] text-muted-foreground">{row.element ?? ''}</span>
    <span className="text-right font-medium tabular-nums">{formatAlpha(row.alpha)}</span>
    {members.map((member) => {
      const rel = stats?.rel[member]
      const cos = stats?.cos[member]
      if (rel === undefined && cos === undefined) return <span key={member} className="text-center text-[10px] text-muted-foreground/50">-</span>
      return <span key={member} className="flex flex-col gap-0.5 px-1">
        {rel !== undefined ? <Bar fraction={rel / relMax} color={heatColor(rel / relMax, 'magnitude')} title={`${member} · rel ${rel.toFixed(4)} (distance from the anchor, relative)`} /> : null}
        {cos !== undefined ? <Bar fraction={Math.max(0, cos)} color={heatColor(Math.max(0, cos), 'unit')} title={`${member} · cos ${cos.toFixed(4)} (1 = same direction as the anchor)`} /> : null}
      </span>
    })}
    {conflict ? (stats?.conflict !== undefined
      ? <span className="flex items-center gap-1" title={`${(stats.conflict * 100).toFixed(1)}% of elements: the task vectors disagree in sign`}>
        <Bar fraction={stats.conflict} color={heatColor(stats.conflict, 'magnitude')} title={`conflict ${(stats.conflict * 100).toFixed(1)}%`} />
        <span className="w-7 shrink-0 text-right text-[10px] text-muted-foreground tabular-nums">{Math.round(stats.conflict * 100)}%</span>
      </span>
      : <span className="text-center text-[10px] text-muted-foreground/50">-</span>) : null}
  </button>
})
