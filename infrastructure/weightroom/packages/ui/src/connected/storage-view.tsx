import { HardDrive, RefreshCw, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useJob, useMeasureStorage, useRemoveStorage, useStorage, useStoragePlan } from '../../../react/mod.ts'
import type { RemovalRequest } from '../../../core/src/storage.ts'
import { StorageFilterChips } from '../components/storage-filter-chips.tsx'
import { StorageLeftovers } from '../components/storage-leftovers.tsx'
import { RemovalDialog, RemovalProgress } from '../components/storage-removal.tsx'
import { StorageSuggestions } from '../components/storage-suggestions.tsx'
import { StorageTable } from '../components/storage-table.tsx'
import { useDebouncedValue } from '../lib/debounce.ts'
import { formatBytes, formatRelativeTime } from '../lib/format.ts'
import { usePersistentScroll, usePersistentState } from '../lib/persistent-state.ts'
import { defaultDirection, isEmptyRequest, removalRequest, type SortDirection, selectionTotals, sortRecords, type StorageSortKey } from '../lib/storage.ts'
import {
  buildContext, chipCounts, displayRows, dropImpliedCopies, filterGroups, hasFilters, NO_FILTERS, normalizeFilters, removedBytes, type StorageFilters, type StorageGroup,
  groupSortRecord, suggestCleanups, type Suggestion, unusedCopies,
} from '../lib/storage-groups.ts'
import { cn } from '../lib/utils.ts'
import { Button } from '../primitives/button.tsx'
import { ErrorState } from '../primitives/error-state.tsx'
import { SearchInput } from '../primitives/search-input.tsx'
import { Spinner } from '../primitives/spinner.tsx'
import { showInLibrary } from './library-view.tsx'

export type StorageViewProps = {
  /** show the Library section (after `showInLibrary` named the model to open) */
  onOpenLibrary?: () => void
  className?: string
}

function Stack({ parts, total }: { parts: { label: string; bytes: number; className: string }[]; total: number }) {
  return (
    <div>
      <div className="flex h-2.5 overflow-hidden rounded-full bg-muted">
        {parts.map((part) => <div key={part.label} title={`${part.label}: ${formatBytes(part.bytes)}`} className={part.className} style={{ width: `${total > 0 ? (part.bytes / total) * 100 : 0}%` }} />)}
      </div>
      <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-small text-muted-foreground">
        {parts.map((part) => <span key={part.label} className="inline-flex items-center gap-1"><span className={cn('size-2 rounded-full', part.className)} />{part.label} {formatBytes(part.bytes)}</span>)}
      </div>
    </div>
  )
}

/**
 * Where the library's disk space goes and a safe way to give some back: totals, suggested clean-ups, filter chips with live
 * counts, every original with its converted copies and merges, a confirmed and watchable removal, and weightroom's own leftovers.
 */
export function StorageView({ onOpenLibrary, className }: StorageViewProps) {
  const [all, setAll] = usePersistentState('storage.all', false)
  const report = useStorage({ all })
  const measure = useMeasureStorage({ all })
  const [savedFilters, setFilters] = usePersistentState<StorageFilters>('storage.filters.v2', NO_FILTERS)
  const filters = useMemo(() => normalizeFilters(savedFilters), [savedFilters])
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set())
  const [reveal, setReveal] = useState<{ id: string; nonce: number } | undefined>()
  const leftoversRef = useRef<HTMLDivElement>(null)
  const [sort, setSort] = usePersistentState<{ key: StorageSortKey; direction: SortDirection }>('storage.sort', { key: 'size', direction: 'desc' })
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set())
  const [leftoverSelected, setLeftoverSelected] = useState<ReadonlySet<string>>(new Set())
  const [confirm, setConfirm] = useState<RemovalRequest | undefined>()
  const [jobId, setJobId] = usePersistentState<string | undefined>('storage.removeJob', undefined)
  const job = useJob(jobId)
  const remove = useRemoveStorage()
  const scrollRef = usePersistentScroll('storage', { ready: report.isSuccess })

  const data = report.data
  const records = useMemo(() => data?.records ?? [], [data])
  const names = useMemo(() => new Map(records.map((record) => [record.id, record.version ? `${record.name} ${record.version}` : record.name])), [records])
  const context = useMemo(() => buildContext(records, Date.now(), data?.usageSince ?? null), [records, data])
  const filtered = useMemo(() => filterGroups(context, filters), [context, filters])
  const sortedGroups = useMemo(() => {
    const byRoot = new Map(filtered.groups.map((group) => [group.id, group]))
    return sortRecords(filtered.groups.map(groupSortRecord), sort.key, sort.direction).map((record) => byRoot.get(record.id)!)
  }, [filtered, sort])
  const rows = useMemo(() => displayRows(sortedGroups, expanded), [sortedGroups, expanded])
  const counts = useMemo(() => chipCounts(records, context, filters), [records, context, filters])
  const suggestions = useMemo(() => suggestCleanups(records, data?.leftovers ?? [], context), [records, data, context])
  const matchingRecords = useMemo(() => records.filter((record) => filtered.matching.has(record.id)), [records, filtered])

  // selections only ever name what is still in the report (a finished removal drops its items)
  useEffect(() => {
    if (!data) return
    const ids = new Set(data.records.map((record) => record.id))
    const paths = new Set(data.leftovers.map((item) => item.path))
    setSelected((now) => now.size && [...now].some((id) => !ids.has(id)) ? new Set([...now].filter((id) => ids.has(id))) : now)
    setLeftoverSelected((now) => now.size && [...now].some((path) => !paths.has(path)) ? new Set([...now].filter((path) => paths.has(path))) : now)
  }, [data])

  // the report refreshes from the event stream; this covers a stream that is down
  const refetched = useRef<string>('')
  const finishedState = job.data && ['done', 'failed', 'cancelled'].includes(job.data.state) ? job.data.state : undefined
  useEffect(() => {
    if (!jobId || !finishedState || refetched.current === jobId) return
    refetched.current = jobId
    void report.refetch()
  }, [jobId, finishedState])

  // an original takes its converted copies with it, so a copy ticked beside its original is not named twice
  const removalIds = useMemo(() => dropImpliedCopies(records, selected), [records, selected])
  const footerRequest = useMemo(() => removalRequest(removalIds), [removalIds])
  const settled = useDebouncedValue(footerRequest, 400)
  const footerPlan = useStoragePlan(isEmptyRequest(settled) ? undefined : settled)
  const dialogPlan = useStoragePlan(confirm)

  if (report.isPending) return <div className={cn('flex flex-col items-center gap-2 py-16', className)}><Spinner size={24} /><p className="text-ui">Measuring the library on disk…</p><p className="text-small text-muted-foreground">A big library takes several seconds.</p></div>
  if (report.isError || !data) return <ErrorState message={report.error?.message ?? 'The storage report could not be read.'} onRetry={() => report.refetch()} className={className} />

  const totals = selectionTotals(records, selected)
  const freesAtLeast = removedBytes(records, removalIds)
  const planCurrent = footerPlan.data && !footerPlan.isPlaceholderData && !isEmptyRequest(settled) && settled === footerRequest
  const keptShared = planCurrent ? footerPlan.data!.items.reduce((sum, item) => sum + item.keeps, 0) : 0
  const measuring = measure.isPending || report.isFetching
  const diskUsed = data.disk ? data.disk.total - data.disk.free : 0

  const setFilter = (patch: Partial<StorageFilters>) => setFilters({ ...filters, ...patch })
  const hasCopies = records.some((record) => record.copyOf !== null)
  const toggleAll = (select: boolean) => setSelected((now) => {
    const next = new Set(now)
    for (const record of matchingRecords) select ? next.add(record.id) : next.delete(record.id)
    return next
  })
  const toggleOne = (id: string) => setSelected((now) => { const next = new Set(now); if (!next.delete(id)) next.add(id); return next })
  const toggleGroup = (id: string) => setExpanded((now) => { const next = new Set(now); if (!next.delete(id)) next.add(id); return next })
  const open = (groupIds: Iterable<string>) => setExpanded((now) => new Set([...now, ...groupIds]))
  const selectUnusedCopies = (group: StorageGroup) => {
    const picked = unusedCopies(group, context).map((record) => record.id)
    setSelected((now) => new Set([...now, ...picked]))
    open([group.id])
  }
  const focusRecord = (id: string) => {
    const group = context.groupOf.get(id)
    if (!group) return
    if (!filtered.groups.includes(group)) setFilters({ ...NO_FILTERS })
    open([group.id])
    setReveal({ id, nonce: Date.now() })
  }
  // a suggestion only filters and ticks; the removal is still the confirm below
  const review = (suggestion: Suggestion) => {
    if (suggestion.ids.length) {
      setFilters(suggestion.filters)
      setSelected(new Set(suggestion.ids))
      open(suggestion.ids.map((id) => context.groupOf.get(id)?.id).filter((id): id is string => id !== undefined))
    }
    if (suggestion.leftovers.length) {
      setLeftoverSelected(new Set(suggestion.leftovers))
      leftoversRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }
  const shownBytes = matchingRecords.reduce((sum, record) => sum + record.bytes, 0)

  const start = (force: boolean) => {
    if (!confirm) return
    remove.mutate({ ...confirm, force: force || undefined }, {
      onSuccess: (started) => {
        setJobId(started.id)
        if (confirm.ids?.length) setSelected(new Set())
        if (confirm.leftovers?.length) setLeftoverSelected(new Set())
        setConfirm(undefined)
        remove.reset()
      },
    })
  }

  return (
    <div ref={scrollRef} className={cn('flex flex-col gap-5', className)}>
      <section className="grid gap-3 lg:grid-cols-3">
        <div className="flex flex-col gap-1 rounded-lg border border-border bg-card p-3">
          <p className="flex items-center gap-1.5 text-small text-muted-foreground"><HardDrive className="size-3.5" />Library on disk</p>
          <p className="text-2xl font-semibold tabular-nums">{formatBytes(data.totals.home)}</p>
          <p className="truncate font-mono text-small text-muted-foreground" title={data.home}>{data.home}</p>
          <div className="mt-auto flex items-center gap-2 pt-1 text-small text-muted-foreground">
            <span>{measuring ? 'Measuring… a big library takes several seconds.' : `Measured ${formatRelativeTime(data.measuredAt)} in ${(data.durationMs / 1000).toFixed(1)} s`}</span>
            <Button variant="outline" size="xs" disabled={measuring} onClick={() => measure.mutate()} className="ml-auto">
              {measuring ? <Spinner className="size-3.5" /> : <RefreshCw className="size-3.5" />}Measure again
            </Button>
          </div>
          {measure.isError && <p className="text-small text-destructive">{measure.error.message}</p>}
        </div>
        <div className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3">
          <p className="text-small text-muted-foreground">Free space on this disk</p>
          {data.disk
            ? (
              <>
                <p className="text-2xl font-semibold tabular-nums">{formatBytes(data.disk.free)} <span className="text-ui font-normal text-muted-foreground">free of {formatBytes(data.disk.total)}</span></p>
                <Stack total={data.disk.total} parts={[
                  { label: 'Library', bytes: data.totals.home, className: 'bg-primary' },
                  { label: 'Other files', bytes: Math.max(0, diskUsed - data.totals.home), className: 'bg-muted-foreground/40' },
                  { label: 'Free', bytes: data.disk.free, className: 'bg-muted' },
                ]} />
              </>
            )
            : <p className="text-ui text-muted-foreground">The disk could not be read.</p>}
        </div>
        <div className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3">
          <p className="text-small text-muted-foreground">What the library is made of</p>
          <Stack total={data.totals.home} parts={[
            { label: 'Models', bytes: data.totals.models, className: 'bg-primary' },
            { label: 'Cards, pages and media', bytes: data.totals.metadata, className: 'bg-sky-500' },
            { label: 'Leftovers', bytes: data.totals.leftovers, className: 'bg-amber-500' },
          ]} />
          <p className="text-small text-muted-foreground">{data.records.length} models listed. Files shared by several models are counted once.</p>
        </div>
      </section>

      {(data.hidden.count > 0 || all) && (
        <p className="flex flex-wrap items-center gap-2 text-ui text-muted-foreground">
          {all && data.hidden.count === 0
            ? 'Showing models the content setting would hide.'
            : `${data.hidden.count} model${data.hidden.count === 1 ? '' : 's'} (${formatBytes(data.hidden.bytes)}) hidden by the content setting; they are counted in the totals.`}
          <Button variant="link" size="xs" onClick={() => setAll(!all)}>{all ? 'Hide them again' : 'Show all'}</Button>
        </p>
      )}

      <StorageSuggestions suggestions={suggestions} onReview={review} />

      <section className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="mr-2 text-base font-semibold">Models</h2>
          <SearchInput value={filters.query} onChange={(query) => setFilter({ query })} placeholder="Search name, version or view path…" className="w-72" />
          {hasFilters(filters) && <Button variant="outline" size="xs" onClick={() => setFilters({ ...NO_FILTERS })}>Clear filters</Button>}
        </div>
        <StorageFilterChips records={records} counts={counts} context={context} filters={filters} families={data.byFamily} onChange={setFilter} />
        <p className="text-small text-muted-foreground">
          {hasFilters(filters) ? `${filtered.matching.size} of ${records.length} models` : `${records.length} models`} in {filtered.groups.length} row{filtered.groups.length === 1 ? '' : 's'} · {formatBytes(shownBytes)} of their own files
          {report.isFetching && !report.isPending ? ' · updating…' : ''}
        </p>
        {hasCopies && (
          <p className="text-small text-muted-foreground">
            A converted copy is a cache of its original: removing the original removes its copies too, and a copy can go alone. AIStudio makes a copy again when an engine needs it, which costs conversion time and no download.
          </p>
        )}
        <StorageTable
          rows={rows} context={context} names={names} sort={sort.key} direction={sort.direction} selected={selected}
          onSort={(key) => setSort(sort.key === key ? { key, direction: sort.direction === 'asc' ? 'desc' : 'asc' } : { key, direction: defaultDirection(key) })}
          onToggle={toggleOne} selectableIds={matchingRecords.map((record) => record.id)} onToggleAll={toggleAll}
          matching={hasFilters(filters) ? filtered.matching : undefined} onToggleGroup={toggleGroup} onSelectUnusedCopies={selectUnusedCopies}
          onFocus={focusRecord} reveal={reveal}
          onOpen={onOpenLibrary ? (id) => { showInLibrary(id); onOpenLibrary() } : undefined}
        />
      </section>

      <div ref={leftoversRef}>
        <StorageLeftovers
          leftovers={data.leftovers} selected={leftoverSelected}
          onToggle={(paths, on) => setLeftoverSelected((now) => { const next = new Set(now); for (const path of paths) on ? next.add(path) : next.delete(path); return next })}
          onClean={() => setConfirm(removalRequest([], leftoverSelected))}
        />
      </div>

      {/* the removal under way stays in view wherever it was started (the list, the leftovers) */}
      {job.data && jobId && (
        <div className={cn('sticky z-30 -mx-4 bg-background px-4 pt-2', selected.size > 0 ? 'bottom-14' : 'bottom-0 -mb-4 pb-3')}>
          <RemovalProgress job={job.data} onDismiss={() => setJobId(undefined)} />
        </div>
      )}

      {selected.size > 0 && (
        <div className="sticky bottom-0 z-20 -mx-4 -mb-4 flex flex-wrap items-center gap-3 border-t border-border bg-card px-4 py-2.5 shadow-lg">
          <p className="text-ui">
            <span className="font-medium">{selected.size} selected</span> · {planCurrent
              ? <>frees <span className="font-medium">{formatBytes(footerPlan.data!.frees)}</span></>
              : <>frees at least {formatBytes(freesAtLeast)} <span className="text-muted-foreground">{footerPlan.isError ? '(could not work out the rest)' : '(working out the exact amount…)'}</span></>}
            {keptShared > 0 && <span className="text-muted-foreground"> · {formatBytes(keptShared)} of shared files stay</span>}
            {totals.pinned > 0 && <span className="ml-2 font-medium text-destructive">{totals.pinned} pinned by AIStudio</span>}
          </p>
          <Button variant="ghost" size="sm" className="ml-auto" onClick={() => setSelected(new Set())}>Clear selection</Button>
          <Button variant="destructive" size="sm" onClick={() => setConfirm(removalRequest(removalIds))}><Trash2 />Remove…</Button>
        </div>
      )}

      <RemovalDialog
        open={Boolean(confirm)} onClose={() => { setConfirm(undefined); remove.reset() }}
        plan={dialogPlan.data && !dialogPlan.isPlaceholderData ? dialogPlan.data : undefined}
        error={dialogPlan.isError ? dialogPlan.error.message : undefined}
        starting={remove.isPending} startError={remove.isError ? remove.error.message : undefined}
        onConfirm={start}
      />
    </div>
  )
}
