import { ChevronDown, ChevronRight, ChevronUp, Lock } from 'lucide-react'
import { Fragment, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { StorageRecord, StorageUse } from '../../../core/src/storage.ts'
import { getKind } from '../../../core/src/kinds.ts'
import { formatBytes, formatRelativeTime } from '../lib/format.ts'
import { linkPath, originLabel, type SortDirection, sourceLabel, type StorageSortKey, windowRange } from '../lib/storage.ts'
import { askedWithin, type DisplayRow, groupSortRecord, groupSummary, howMade, type StorageContext, type StorageGroup, unusedCopies } from '../lib/storage-groups.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { Button } from '../primitives/button.tsx'
import { SimpleTooltip } from '../primitives/tooltip.tsx'

const ROW = 58
const GRID = 'grid grid-cols-[2rem_minmax(14rem,2.4fr)_minmax(9rem,1fr)_7rem_8rem_8rem_6.5rem_6.5rem_minmax(12rem,1.6fr)] items-center gap-x-3 px-2'

const COLUMNS: { key: StorageSortKey; label: string }[] = [
  { key: 'name', label: 'Name' },
  { key: 'size', label: 'Size on disk' },
  { key: 'kind', label: 'Kind' },
  { key: 'family', label: 'Family' },
  { key: 'source', label: 'Source' },
  { key: 'added', label: 'Added' },
  { key: 'asked', label: 'Last asked' },
  { key: 'uses', label: 'Used by' },
]

const ASKED_HINT = 'When AIStudio last asked weightroom for this model. Tracked from now on, so older models show a dash until they are asked for.'
const COPY_HINT = 'A converted copy is a cache of its original. AIStudio makes it again when an engine needs it: that costs conversion time, not a download.'

export type StorageTableProps = {
  rows: readonly DisplayRow[]
  context: StorageContext
  /** every record of the library by id, to name the copies, sharers and duplicates a row points at */
  names: ReadonlyMap<string, string>
  sort: StorageSortKey
  direction: SortDirection
  onSort: (key: StorageSortKey) => void
  selected: ReadonlySet<string>
  onToggle: (id: string) => void
  /** the models that pass the filters: what the header checkbox selects */
  selectableIds: readonly string[]
  onToggleAll: (select: boolean) => void
  /** the models that pass the filters; the others in a shown group are dimmed (undefined: no filter) */
  matching?: ReadonlySet<string>
  onToggleGroup: (groupId: string) => void
  onSelectUnusedCopies: (group: StorageGroup) => void
  /** scroll to a model's row (a parent link) */
  onFocus: (id: string) => void
  /** bring this model's row into view; a new `nonce` scrolls again */
  reveal?: { id: string; nonce: number }
  onOpen?: (id: string) => void
  className?: string
}

function Check({ checked, mixed, label, onChange }: { checked: boolean; mixed?: boolean; label: string; onChange: (next: boolean) => void }) {
  const ref = useRef<HTMLInputElement>(null)
  useLayoutEffect(() => { if (ref.current) ref.current.indeterminate = Boolean(mixed) }, [mixed])
  return <input ref={ref} type="checkbox" aria-label={label} checked={checked} onChange={(event) => onChange(event.target.checked)} onClick={(event) => event.stopPropagation()} className="size-4 cursor-pointer accent-primary" />
}

function sharedNote(record: StorageRecord, names: ReadonlyMap<string, string>): string {
  const others = record.sharedWith.map((id) => names.get(id) ?? id)
  return `${formatBytes(record.sharedBytes)} of its files are shared with ${others.length} other${others.length === 1 ? '' : 's'} (${others.join(', ')}). Shared files are counted once, in the library total, and are freed only when every one of them is removed.`
}

function ParentLinks({ record, names, onFocus }: { record: StorageRecord; names: ReadonlyMap<string, string>; onFocus: (id: string) => void }) {
  const made = howMade(record, names)
  return (
    <span className="flex min-w-0 items-center gap-1 truncate" title={`${made.lead} ${made.parents.map((parent) => `${parent.name} (${parent.role})`).join(' + ')}`}>
      <span className="shrink-0">{made.lead}</span>
      {made.parents.map((parent, index) => (
        <Fragment key={`${parent.id ?? parent.name}${index}`}>
          {index > 0 && <span className="shrink-0">+</span>}
          {parent.id
            ? <button type="button" onClick={() => onFocus(parent.id!)} className="truncate text-left text-foreground underline decoration-dotted underline-offset-2 hover:decoration-solid">{parent.name}</button>
            : <span className="truncate" title="Not in the library">{parent.name}</span>}
        </Fragment>
      ))}
    </span>
  )
}

function UseBadges({ uses }: { uses: readonly StorageUse[] }) {
  const seen = new Set<string>()
  const unique = uses.filter((use) => { const key = `${use.pinned}${use.by}`; if (seen.has(key)) return false; seen.add(key); return true })
  return (
    <>
      {unique.filter((use) => use.pinned).map((use, index) => (
        <Badge key={`p${index}`} variant="destructive" className="max-w-full" title={`Pinned: ${use.by} needs this model to run. Removing it means downloading it again before that runs.`}><Lock />Pinned · {use.by}</Badge>
      ))}
      {unique.filter((use) => !use.pinned).map((use, index) => <Badge key={`u${index}`} variant="muted" className="max-w-full truncate">{use.by}</Badge>)}
    </>
  )
}

type RowProps = {
  record: StorageRecord
  group: StorageGroup
  /** a row of the group's header (its size, summary and use are the group's), or a member under it */
  header: boolean
  depth: number
  open: boolean
  dim: boolean
  checked: boolean
  mixed: boolean
  context: StorageContext
  names: ReadonlyMap<string, string>
  onToggle: (id: string) => void
  onToggleGroup: (groupId: string) => void
  onSelectUnusedCopies: (group: StorageGroup) => void
  onFocus: (id: string) => void
  onOpen?: (id: string) => void
  top: number
}

function Row({ record, group, header, depth, open, dim, checked, mixed, context, names, onToggle, onToggleGroup, onSelectUnusedCopies, onFocus, onOpen, top }: RowProps) {
  const origin = originLabel(record.origin)
  const multi = group.members.length > 1
  const whole = header && multi
  const stand = whole ? groupSortRecord(group) : record
  const now = context.now
  const summary = whole ? groupSummary(group, now) : ''
  const unused = whole ? unusedCopies(group, context) : []
  const groupUsed = whole && context.inUse(group, 30)
  const flag = context.duplicates.get(record.id)
  const links = record.links.map(linkPath)
  const isCopy = record.copyOf !== null
  const askedRecently = askedWithin(record, 30, now)
  const flagText = flag
    ? `${flag.kind === 'identical' ? 'same file as' : 'same name and size as'} ${names.get(flag.others[0]) ?? flag.others[0]}${flag.others.length > 1 ? ` +${flag.others.length - 1}` : ''}`
    : ''
  return (
    <div role="row" style={{ top, height: ROW }} className={cn(GRID, 'absolute inset-x-0 border-b border-border text-ui', depth > 0 && 'bg-muted/30', checked ? 'bg-accent/60' : 'hover:bg-accent/30', dim && 'opacity-55')}>
      <Check checked={checked} mixed={mixed} label={`Select ${record.name}`} onChange={() => onToggle(record.id)} />
      <div className="min-w-0" style={{ paddingLeft: depth * 18 }}>
        <div className="flex min-w-0 items-baseline gap-1">
          {whole && (
            <button type="button" onClick={() => onToggleGroup(group.id)} aria-expanded={open} aria-label={open ? `Hide what belongs to ${record.name}` : `Show what belongs to ${record.name}`} className="-ml-1 shrink-0 self-center rounded p-0.5 hover:bg-accent">
              {open ? <ChevronDown className="size-4" /> : <ChevronRight className="size-4" />}
            </button>
          )}
          {onOpen
            ? <button type="button" onClick={() => onOpen(record.id)} title="Open in Library" className="truncate text-left font-medium hover:underline">{record.name}</button>
            : <span className="truncate font-medium" title={record.name}>{record.name}</span>}
          {record.version && <span className="shrink-0 text-small text-muted-foreground">{record.version}</span>}
        </div>
        <div className="flex min-w-0 items-center gap-1.5 text-small text-muted-foreground">
          {whole
            ? (
              <>
                <span className="truncate" title={`${summary}. ${group.members.some((member) => member.relation === 'copy') ? COPY_HINT : ''}`}>{summary}</span>
                {unused.length > 0 && (
                  <Button variant="link" size="xs" className="h-auto shrink-0 p-0 text-small" onClick={() => onSelectUnusedCopies(group)} title={`Ticks the ${unused.length} converted cop${unused.length === 1 ? 'y' : 'ies'} nothing uses, with an original that was not asked for since tracking began. ${COPY_HINT}`}>
                    Select {unused.length} unused cop{unused.length === 1 ? 'y' : 'ies'}
                  </Button>
                )}
              </>
            )
            : <ParentLinks record={record} names={names} onFocus={onFocus} />}
          {record.missingFiles > 0 && <span className="shrink-0 text-destructive" title="A file of this model is not on disk (a drive not mounted, or deleted by hand).">{record.missingFiles} file{record.missingFiles === 1 ? '' : 's'} missing</span>}
        </div>
      </div>
      <div className="min-w-0 text-right">
        <SimpleTooltip label={whole ? `Every file of the original, its converted copies and what was made from it: ${formatBytes(group.bytes)}. Files shared inside the group are counted once.` : record.extraBytes > 0 ? `${formatBytes(record.extraBytes)} more for its card, page and images, freed too.` : undefined}>
          <div className="font-medium tabular-nums">{formatBytes(whole ? group.bytes : record.bytes)}</div>
        </SimpleTooltip>
        {whole && <div className="truncate text-small text-muted-foreground" title="The original's own files">original {formatBytes(record.bytes)}</div>}
        {!whole && record.sharedBytes > 0 && (
          <SimpleTooltip label={sharedNote(record, names)}>
            <div className="truncate text-small text-muted-foreground">+ {formatBytes(record.sharedBytes)} shared with {record.sharedWith.length} other{record.sharedWith.length === 1 ? '' : 's'}</div>
          </SimpleTooltip>
        )}
        {flag && (
          <SimpleTooltip label={`${flag.kind === 'identical' ? 'Identical file contents as' : 'The same name and size, from a different source, as'} ${flag.others.map((id) => names.get(id) ?? id).join(', ')}, stored as a separate copy. Removing this one frees ${formatBytes(flag.frees)} and the other still works.`}>
            <div className="truncate text-small text-amber-600 dark:text-amber-400">{flagText} · dropping frees {formatBytes(flag.frees)}</div>
          </SimpleTooltip>
        )}
      </div>
      <span className="truncate text-small" title={record.kind}>{getKind(record.kind)?.label ?? record.kind}</span>
      <span className="truncate text-small" title={record.family ?? undefined}>{record.familyLabel ?? record.family ?? '—'}</span>
      <div className="flex min-w-0 flex-wrap items-center gap-1">
        <span className="text-small">{sourceLabel(record.source)}</span>
        {origin && <Badge variant="muted">{origin}</Badge>}
      </div>
      <span className="text-small text-muted-foreground" title={new Date(record.createdAt).toLocaleString()}>{new Date(record.createdAt).toLocaleDateString()}</span>
      <SimpleTooltip label={stand.lastAskedAt ? `${new Date(stand.lastAskedAt).toLocaleString()}${whole ? ' (the latest of the group)' : ''}. ${ASKED_HINT}` : ASKED_HINT}>
        <span className="text-small text-muted-foreground">{stand.lastAskedAt ? formatRelativeTime(stand.lastAskedAt) : '—'}</span>
      </SimpleTooltip>
      <div className="min-w-0">
        <div className="flex min-w-0 flex-wrap gap-1 overflow-hidden" style={{ maxHeight: 22 }}>
          {whole && (
            <Badge variant={groupUsed ? 'default' : 'muted'} title={groupUsed ? 'Something in this group is named by a AIStudio stage or was asked for in the last 30 days.' : 'Nothing in this group is named by AIStudio or was asked for in the last 30 days.'}>
              {groupUsed ? 'In use' : 'Not in use'}
            </Badge>
          )}
          <UseBadges uses={stand.uses} />
          {stand.uses.length === 0 && !whole && (isCopy
            ? <span className="text-small text-muted-foreground" title={COPY_HINT}>{askedRecently ? 'Asked for lately' : 'Made again when needed'}</span>
            : <span className="text-small text-muted-foreground">Nothing</span>)}
        </div>
        {links.length > 0 && <div className="truncate font-mono text-[11px] text-muted-foreground" title={links.join('\n')}>{links[0]}{links.length > 1 ? ` +${links.length - 1}` : ''}</div>}
      </div>
    </div>
  )
}

/** The groups as rows of one height; only the rows in view are drawn, so 1,000+ rows stay fast, open groups included. */
export function StorageTable({
  rows, context, names, sort, direction, onSort, selected, onToggle, selectableIds, onToggleAll, matching, onToggleGroup, onSelectUnusedCopies, onFocus, reveal, onOpen, className,
}: StorageTableProps) {
  const scroller = useRef<HTMLDivElement>(null)
  const [scroll, setScroll] = useState({ top: 0, height: 600 })
  const revealed = useRef(0)
  const measure = () => {
    const element = scroller.current
    if (element) setScroll({ top: element.scrollTop, height: element.clientHeight })
  }
  useLayoutEffect(() => {
    measure()
    const element = scroller.current
    if (!element) return
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  useLayoutEffect(() => {
    const element = scroller.current
    if (!reveal || !element || revealed.current === reveal.nonce) return
    const index = rows.findIndex((row) => row.kind === 'group' ? row.group.root.id === reveal.id : row.member.record.id === reveal.id)
    if (index < 0) return
    revealed.current = reveal.nonce
    element.scrollTop = Math.max(0, (index - 2) * ROW)
    measure()
  }, [reveal, rows])
  const range = useMemo(() => windowRange(scroll.top, scroll.height, ROW, rows.length), [scroll, rows.length])
  const chosen = selectableIds.reduce((count, id) => count + (selected.has(id) ? 1 : 0), 0)
  return (
    <div ref={scroller} onScroll={measure} role="table" aria-rowcount={rows.length} className={cn('h-[min(70vh,44rem)] min-h-72 overflow-auto rounded-md border border-border bg-card', className)}>
      <div className="min-w-[78rem]">
        <div role="row" className={cn(GRID, 'sticky top-0 z-10 h-9 border-b border-border bg-muted text-small font-medium text-muted-foreground')}>
          <Check checked={selectableIds.length > 0 && chosen === selectableIds.length} mixed={chosen > 0 && chosen < selectableIds.length} label="Select every model that matches the filters" onChange={onToggleAll} />
          {COLUMNS.map((column) => (
            <button key={column.key} type="button" onClick={() => onSort(column.key)} className={cn('inline-flex items-center gap-1 text-left hover:text-foreground', column.key === 'size' && 'justify-end')}>
              {column.label}
              {sort === column.key && (direction === 'asc' ? <ChevronUp className="size-3" /> : <ChevronDown className="size-3" />)}
            </button>
          ))}
        </div>
        {rows.length === 0
          ? <p className="px-4 py-10 text-center text-small text-muted-foreground">No model matches these filters.</p>
          : (
            <div className="relative" style={{ height: rows.length * ROW }}>
              {rows.slice(range.start, range.end).map((row, index) => {
                const record = row.kind === 'group' ? row.group.root : row.member.record
                const rowGroupSelected = row.kind === 'group' && row.group.members.slice(1).some((member) => selected.has(member.record.id))
                return (
                  <Row
                    key={row.key} record={record} group={row.group} header={row.kind === 'group'} depth={row.kind === 'group' ? 0 : row.member.depth} open={row.kind === 'group' && row.open}
                    dim={row.kind === 'member' && matching !== undefined && !matching.has(record.id)} checked={selected.has(record.id)} mixed={!selected.has(record.id) && rowGroupSelected}
                    context={context} names={names} onToggle={onToggle} onToggleGroup={onToggleGroup} onSelectUnusedCopies={onSelectUnusedCopies} onFocus={onFocus} onOpen={onOpen}
                    top={(range.start + index) * ROW}
                  />
                )
              })}
            </div>
          )}
      </div>
    </div>
  )
}
