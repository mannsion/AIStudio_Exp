import { useQuery } from '@tanstack/react-query'
import { ExternalLink, LayoutGrid, List, RefreshCw, Trash2 } from 'lucide-react'
import { useJob, useLearn, useModel, useModels, useRemoveModel, useResync, useResyncAll, useTaxonomy, useUpdateModel, useWeightroom } from '../../../react/mod.ts'
import { mergeMethod } from '../../../core/src/lineage.ts'
import { compatibleFamilies } from '../../../core/src/targets.ts'
import { civitaiPageUrl } from '../../../core/src/references.ts'
import type { ContentRating, Job, Kind, KindInfo } from '../../../core/src/types.ts'
import type { LibraryQuery } from '../../../core/src/ports.ts'
import type { ModelView } from '../../../server/src/contract.ts'
import { buildFamilyLineage } from '../lib/family-lineage.ts'
import { type RouteCodec, useRoutedState } from '../lib/navigation.ts'
import { usePersistentScroll, usePersistentState, writePersistentState } from '../lib/persistent-state.ts'
import { useContentPolicy } from '../lib/content-policy.tsx'
import { Button } from '../primitives/button.tsx'
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger,
} from '../primitives/dialog.tsx'
import { EmptyState } from '../primitives/empty-state.tsx'
import { ErrorState } from '../primitives/error-state.tsx'
import { SearchInput } from '../primitives/search-input.tsx'
import { SegmentedControl } from '../primitives/segmented-control.tsx'
import { Spinner } from '../primitives/spinner.tsx'
import { type FacetOption, FacetFilters } from '../components/facet-filters.tsx'
import { LIBRARY_RATINGS, ratingIn } from '../components/rating-select.tsx'
import { KindTabs } from '../components/kind-tabs.tsx'
import { FileTable } from '../components/file-table.tsx'
import { KindIcon, ModelPlaceholder } from '../components/kind-icon.tsx'
import { LibraryTable } from '../components/library-table.tsx'
import { ModelCardMarkdown } from '../components/model-card-markdown.tsx'
import { ModelGrid, type ModelGridItem } from '../components/model-grid.tsx'
import { type InspectorDraft, ModelInspector } from '../components/model-inspector.tsx'
import { NsfwImage } from '../components/nsfw-image.tsx'
import { TargetFit } from '../components/target-fit.tsx'

const SORT_OPTIONS: FacetOption<string>[] = [
  { value: 'name', label: 'Name' },
  { value: 'newest', label: 'Newest' },
  { value: 'size', label: 'Size' },
]

const SELECTED_KEY = 'library.selected'

/** the record id */
const SELECTED_ROUTE: RouteCodec<string | undefined> = {
  format: (id) => id ? encodeURIComponent(id) : '',
  parse: (route) => route ? decodeURIComponent(route) : undefined,
}

/** Open a record in the library from another view ("Show in library"); the host then shows the library. */
export function showInLibrary(id: string): void {
  writePersistentState(SELECTED_KEY, id)
}

export type LibraryViewProps = { nsfwThreshold?: number; className?: string }

/** Enough for a whole local library on one page (grouped by kind). */
const LIBRARY_LIMIT = 1000

/**
 * Installed models as image cards (or a table): filter, open one (a history entry), inspect and
 * edit it, resync its metadata (one or all) from the source, or remove it. Filters, sort, layout, the open record, unsaved
 * edits and both scroll positions are remembered (docs/design.md §10).
 */
export function LibraryView({ nsfwThreshold = 4, className }: LibraryViewProps) {
  const [query, setQuery] = usePersistentState('library.query', '')
  const [kind, setKind] = usePersistentState<Kind | undefined>('library.kind', undefined)
  const [family, setFamily] = usePersistentState<string | undefined>('library.family', undefined)
  const [compatible, setCompatible] = usePersistentState('library.compatible', true)
  const [sort, setSort] = usePersistentState<LibraryQuery['sort']>('library.sort', undefined)
  const { allowNsfw } = useContentPolicy()
  // All ratings (NSFW blurred as Settings › Content says), Safe (NSFW left out) or NSFW only (shown unblurred) while NSFW is
  // allowed; a host that hides NSFW (AIStudio's workspace setting) gets Safe: NSFW models are left out, not blurred
  const [ratingChoice, setRating] = usePersistentState<ContentRating>('library.rating', 'all')
  const rating = allowNsfw ? ratingIn(LIBRARY_RATINGS, ratingChoice) : 'safe'
  const revealNsfw = rating === 'nsfw'
  const [layout, setLayout] = usePersistentState<'grid' | 'table'>('library.layout', 'grid')
  const [selectedId, setSelectedId] = useRoutedState(SELECTED_KEY, undefined, SELECTED_ROUTE)
  const [lastOpened, setLastOpened] = usePersistentState<string | undefined>('library.lastOpened', undefined)

  const [resyncJobId, setResyncJobId] = usePersistentState<string | undefined>('library.resyncJob', undefined)
  const resyncAll = useResyncAll()
  const resyncJob = useJob(resyncJobId)

  const taxonomy = useTaxonomy()
  const filters = { q: query.trim() || undefined, kind, family, compatible, sort }
  const models = useModels({ ...filters, limit: LIBRARY_LIMIT })
  // counts per kind for the tabs: the same search and family, every kind
  const counts = useModels({ q: filters.q, family, compatible, limit: 0 })
  const scrollRef = usePersistentScroll('library.list', { ready: models.isSuccess, scope: JSON.stringify({ ...filters, layout }) })

  const families = taxonomy.data?.families ?? []
  const kinds = taxonomy.data?.kinds ?? []
  // "NSFW only" reveals: nothing is blurred
  const threshold = revealNsfw ? Number.POSITIVE_INFINITY : nsfwThreshold

  const open = (id: string) => {
    setLastOpened(id)
    setSelectedId(id)
  }

  // a remembered record that is NSFW stays closed while NSFW is hidden
  const hiddenRecord = !allowNsfw && Boolean(models.data?.items.some((item) => item.id === selectedId && item.nsfw))
  if (selectedId && !hiddenRecord) {
    return (
      <LibraryRecord
        key={selectedId}
        id={selectedId}
        kinds={kinds}
        nsfwThreshold={threshold}
        revealNsfw={revealNsfw}
        onBack={() => setSelectedId(undefined)}
        className={className}
      />
    )
  }

  const items = (models.data?.items ?? []).filter((item) => rating === 'safe' ? !item.nsfw : rating === 'nsfw' ? item.nsfw : true)
  const gridItems: ModelGridItem[] = items.map((item) => ({
    id: item.id, name: item.name, version: item.version, kind: item.kind,
    kindLabel: kinds.find((k) => k.id === item.kind)?.label,
    family: item.family, familyLabel: families.find((f) => f.id === item.family)?.label,
    familyLineage: item.family ? buildFamilyLineage(item.family, families) : undefined,
    source: item.source === 'civitai' || item.source === 'hf' ? item.source : undefined,
    thumbnail: item.preview, nsfw: item.nsfw && !revealNsfw, nsfwThreshold: threshold,
    triggerWords: item.triggerWords, size: item.size, precision: item.precision,
    selected: item.id === lastOpened,
  }))

  return (
    <div ref={scrollRef} className={className}>
      <div className="flex flex-col gap-3">
        <div className="flex items-center gap-2">
          <SearchInput value={query} onChange={setQuery} placeholder="Search your library…" className="min-w-56 flex-1" />
          <SegmentedControl
            value={layout}
            onChange={setLayout}
            options={[
              { value: 'grid', label: '', icon: <LayoutGrid className="size-3.5" aria-label="Cards" /> },
              { value: 'table', label: '', icon: <List className="size-3.5" aria-label="Table" /> },
            ] as const}
          />
          <Button
            variant="outline"
            size="sm"
            onClick={() => resyncAll.mutate(undefined, { onSuccess: (job) => setResyncJobId(job.id) })}
            disabled={resyncAll.isPending || isActive(resyncJob.data)}
            title="Fetch every installed model's whole source page, card, trigger words and example images again"
          >
            <RefreshCw className={isActive(resyncJob.data) ? 'size-3.5 animate-spin' : 'size-3.5'} />
            Resync all metadata
          </Button>
        </div>
        {resyncAll.isError && <ErrorState message={resyncAll.error.message} />}
        {resyncJob.data && <ResyncProgress job={resyncJob.data} onDismiss={() => setResyncJobId(undefined)} />}
        <KindTabs kinds={kinds} counts={counts.data?.facets.kinds ?? {}} value={kind} onChange={setKind} />
        <FacetFilters
          families={families.map((f) => ({ value: f.id, label: f.label }))}
          family={family}
          onFamilyChange={setFamily}
          compatible={{
            on: compatible,
            onChange: setCompatible,
            families: family ? compatibleFamilies(family, kind).map((id) => families.find((f) => f.id === id)?.label ?? id) : [],
          }}
          sortOptions={SORT_OPTIONS}
          sort={sort}
          sortDefaultLabel="Newest first"
          onSortChange={(value) => setSort(value as LibraryQuery['sort'])}
          rating={rating}
          ratings={LIBRARY_RATINGS}
          onRatingChange={allowNsfw ? setRating : undefined}
        />
      </div>

      <div className="mt-3">
        {models.isPending && <Spinner />}
        {models.isError && <ErrorState message={models.error.message} onRetry={() => models.refetch()} />}
        {models.isSuccess && items.length === 0 && <EmptyState title="No models" description="Nothing installed matches these filters yet." />}
        {items.length > 0 && layout === 'table' && <LibraryTable items={items} onSelect={open} highlightedId={lastOpened} />}
        {items.length > 0 && layout === 'grid' && (kind
          ? <ModelGrid items={gridItems} onSelect={open} />
          : <div className="flex flex-col gap-6">
              {kinds.filter((k) => gridItems.some((item) => item.kind === k.id)).map((k) => {
                const group = gridItems.filter((item) => item.kind === k.id)
                return (
                  <section key={k.id} aria-label={k.label} className="flex flex-col gap-2">
                    <h3 className="flex items-center gap-2 text-ui font-semibold"><KindIcon kind={k.id} className="size-4 text-muted-foreground" />{k.label}<span className="text-small font-normal text-muted-foreground">{group.length}</span></h3>
                    <ModelGrid items={group} onSelect={open} />
                  </section>
                )
              })}
            </div>)}
      </div>
    </div>
  )
}

function LibraryRecord({ id, kinds, nsfwThreshold, revealNsfw, onBack, className }: {
  id: string
  kinds: KindInfo[]
  nsfwThreshold: number
  revealNsfw: boolean
  onBack: () => void
  className?: string
}) {
  const client = useWeightroom()
  const model = useModel(id)
  const updateModel = useUpdateModel()
  const removeModel = useRemoveModel()
  const resync = useResync()
  const learn = useLearn()
  const card = useQuery({
    queryKey: ['weightroom', 'model', id, 'card'] as const,
    queryFn: ({ signal }) => client.cardText(id, signal),
    enabled: Boolean(model.data?.cardUrl),
  })
  const record = model.data?.record
  // unsaved edits belong to this record as it was when they were made; a save (new updatedAt) ends them
  const [draft, setDraft] = usePersistentState<InspectorDraft | undefined>('library.draft', undefined, { scope: record ? `${record.id}@${record.updatedAt}` : '' })
  const scrollRef = usePersistentScroll('library.detail', { ready: model.isSuccess, scope: id })

  const back = <Button variant="ghost" size="sm" onClick={onBack} className="mb-3">← Back to library</Button>
  if (model.isPending) return <div className={className}>{back}<Spinner /></div>
  if (model.isError || !record) {
    return <div className={className}>{back}<ErrorState message={model.error?.message ?? 'This model is no longer in the library.'} onRetry={() => model.refetch()} /></div>
  }

  const { fits, media } = model.data
  const nsfwNow = model.data.nsfw.nsfw
  const preview = media.find((item) => item.role === 'preview')
  const canResync = record.source.type === 'civitai' || record.source.type === 'hf'
  const forged = record.origin.via === 'forge' ? record.origin : null
  const merged = record.origin.via === 'merge' ? record.origin : null
  const placeholder = <ModelPlaceholder kind={record.overrides.kind ?? record.classification.kind} family={record.overrides.family ?? record.classification.family} />

  return (
    <div ref={scrollRef} className={className}>
      {back}
      <div className="flex flex-col gap-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="size-24 shrink-0 overflow-hidden rounded-md">
              {preview
                ? <NsfwImage src={preview.url} alt={record.name} nsfwLevel={nsfwNow && !revealNsfw ? Math.max(preview.nsfwLevel, nsfwThreshold) : preview.nsfwLevel} threshold={nsfwThreshold} className="size-full" fallback={placeholder} />
                : placeholder}
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-base font-semibold">{record.name}</h2>
                {forged && <span className="rounded-full border px-2 py-0.5 text-small text-muted-foreground" title="Forged from other LoRAs in AIStudio">Made in AIStudio</span>}
                {merged && <span className="rounded-full border px-2 py-0.5 text-small text-muted-foreground" title="Merged from other models in AIStudio">Merged in AIStudio</span>}
                {record.url && (
                  <a href={civitaiPageUrl(record.url, nsfwNow || revealNsfw)} target="_blank" rel="noreferrer" aria-label="Open the source page" className="text-muted-foreground hover:text-foreground">
                    <ExternalLink className="size-3.5" />
                  </a>
                )}
              </div>
              {record.version && <p className="text-small text-muted-foreground">{record.version}</p>}
              <div className="mt-1 flex flex-wrap gap-3">
                {fits.map((fit) => <TargetFit key={fit.target} fit={fit} />)}
              </div>
              <NsfwControl
                verdict={model.data.nsfw}
                override={record.overrides.nsfw}
                busy={updateModel.isPending}
                onChange={(nsfw) => updateModel.mutate({ id: record.id, patch: { overrides: { nsfw } } })}
              />
            </div>
          </div>
          <div className="flex items-center gap-2">
            {canResync && (
              <Button variant="outline" size="sm" onClick={() => resync.mutate(record.id)} disabled={resync.isPending} title="Fetch the whole source page, card, trigger words and example images again; your edits and notes are kept">
                <RefreshCw className={resync.isPending ? 'size-3.5 animate-spin' : 'size-3.5'} />
                {resync.isPending ? 'Resyncing…' : 'Resync metadata'}
              </Button>
            )}
            <Dialog>
              <DialogTrigger asChild>
                <Button variant="destructive" size="sm"><Trash2 className="size-3.5" />Remove</Button>
              </DialogTrigger>
              <DialogContent>
                <DialogHeader>
                  <DialogTitle>Remove {record.name}?</DialogTitle>
                  <DialogDescription>This deletes the record and its files from the library. This cannot be undone.</DialogDescription>
                </DialogHeader>
                <DialogFooter>
                  <Button
                    variant="destructive"
                    onClick={() => removeModel.mutate({ id: record.id, files: true }, { onSuccess: onBack })}
                    disabled={removeModel.isPending}
                  >
                    {removeModel.isPending ? 'Removing…' : 'Remove permanently'}
                  </Button>
                </DialogFooter>
              </DialogContent>
            </Dialog>
          </div>
        </div>

        {resync.isError && <ErrorState message={resync.error.message} />}
        {canResync && !record.page && !resync.isPending && (
          <p className="text-small text-muted-foreground">This model's whole source page (all versions' notes, example prompts) isn't stored yet. Resync metadata fills it.</p>
        )}
        {resync.isSuccess && media.length === 0 && (
          <p className="text-small text-muted-foreground">The source has no images this server can fetch for this model.</p>
        )}

        {forged && (
          <section className="flex flex-col gap-1" aria-label="Lineage">
            <h3 className="text-small font-medium">Lineage</h3>
            {forged.parents.length === 0 && <p className="text-small text-muted-foreground">No parents were recorded.</p>}
            <ul className="flex flex-col gap-0.5 text-small">
              {forged.parents.map((parent) => (
                <li key={parent.sha256} className="flex flex-wrap items-baseline gap-x-2">
                  <span className="font-medium">{parent.version ? `${parent.name} (${parent.version})` : parent.name}</span>
                  <span className="text-muted-foreground">strength {parent.strength}</span>
                  <span className="font-mono text-muted-foreground" title={parent.sha256}>{parent.sha256.slice(0, 12)}</span>
                  {parent.ref && <span className="text-muted-foreground">{parent.ref}</span>}
                </li>
              ))}
            </ul>
          </section>
        )}

        {merged && (
          <section className="flex flex-col gap-1" aria-label="Lineage">
            <h3 className="text-small font-medium">Merged from{mergeMethod(merged.recipe) ? ` (${mergeMethod(merged.recipe)})` : ''}</h3>
            {merged.parents.length === 0 && <p className="text-small text-muted-foreground">No parents were recorded.</p>}
            <ul className="flex flex-col gap-0.5 text-small">
              {merged.parents.map((parent) => (
                <li key={`${parent.role}-${parent.sha256}`} className="flex flex-wrap items-baseline gap-x-2">
                  {parent.record
                    ? <button type="button" className="font-medium underline-offset-2 hover:underline" onClick={() => showInLibrary(parent.record!)} title="Open this model in the library">{parent.version ? `${parent.name} (${parent.version})` : parent.name}</button>
                    : <span className="font-medium" title="No longer in this library">{parent.version ? `${parent.name} (${parent.version})` : parent.name}</span>}
                  <span className="text-muted-foreground">{parent.role}</span>
                  {parent.weight !== undefined && <span className="text-muted-foreground">weight {parent.weight}</span>}
                  <span className="font-mono text-muted-foreground" title={parent.sha256}>{parent.sha256.slice(0, 12)}</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        <FileTable files={record.files.map((file) => ({ path: file.path, name: file.name, size: file.size, format: file.format, precision: file.role === 'model' ? record.classification.precision?.dominant ?? null : null }))} />

        {card.data && <ModelCardMarkdown markdown={card.data} />}

        <ModelInspector
          record={record}
          sizes={model.data?.sizes}
          sampling={model.data?.sampling}
          profile={model.data?.profile}
          learning={model.data?.learning ?? undefined}
          onLearn={() => learn.mutate(record.id)}
          learnBusy={learn.isPending}
          learnError={learn.isError ? learn.error.message : undefined}
          availableKinds={kinds.map((k) => ({ value: k.id, label: k.label }))}
          onSave={(patch) => updateModel.mutate({ id: record.id, patch }, { onSuccess: () => setDraft(undefined) })}
          saving={updateModel.isPending}
          draft={draft}
          onDraftChange={setDraft}
        />
      </div>
    </div>
  )
}


type NsfwChoice = 'auto' | 'nsfw' | 'safe'

/** The model's NSFW flag: from the source or its name/tags (auto, with what it resolved to and why), or marked NSFW or safe by the user. */
function NsfwControl({ verdict, override, busy, onChange }: {
  verdict: ModelView['nsfw']
  override: boolean | undefined
  busy: boolean
  onChange: (nsfw: boolean | null) => void
}) {
  const value: NsfwChoice = override === undefined ? 'auto' : override ? 'nsfw' : 'safe'
  const why = verdict.by === 'override' ? 'marked by you' : verdict.by === 'source' ? 'source' : verdict.by === 'terms' ? `name/tags: ${verdict.term}` : 'no explicit terms'
  return (
    <div className="mt-2 flex flex-wrap items-center gap-2" aria-label="NSFW">
      <span className="text-small text-muted-foreground">NSFW</span>
      <SegmentedControl
        value={value}
        onChange={(choice) => !busy && onChange(choice === 'auto' ? null : choice === 'nsfw')}
        options={[
          { value: 'auto', label: 'From source/terms' },
          { value: 'nsfw', label: 'Mark NSFW' },
          { value: 'safe', label: 'Mark safe' },
        ] as const}
      />
      <span className="text-small text-muted-foreground">{verdict.nsfw ? 'NSFW' : 'Safe'} ({why})</span>
    </div>
  )
}

function isActive(job: Job | undefined): boolean {
  return job?.state === 'queued' || job?.state === 'running'
}

/** The bulk resync's progress (done of total, the model being fetched) and its failures, until dismissed. */
function ResyncProgress({ job, onDismiss }: { job: Job; onDismiss: () => void }) {
  const { filesDone, filesTotal, current } = job.progress
  const counts = filesTotal == null ? '' : ` ${filesDone} of ${filesTotal}`
  const status = isActive(job)
    ? `Resyncing metadata…${counts}${current ? ` · ${current}` : ''}`
    : job.state === 'done' ? `Metadata resynced for${counts} model(s).` : `Resync ${job.state}.${counts ? ` Processed${counts}.` : ''}`
  return (
    <div className="flex flex-col gap-1 rounded-md border px-3 py-2 text-small" role="status">
      <div className="flex items-center justify-between gap-2">
        <span>{status}</span>
        {!isActive(job) && <Button variant="ghost" size="sm" onClick={onDismiss}>Dismiss</Button>}
      </div>
      {job.error && <p className="whitespace-pre-wrap text-destructive">{job.error}</p>}
    </div>
  )
}
