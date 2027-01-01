import { type ComponentType, type ReactNode, useMemo } from 'react'
import {
  type SourceStatus, useConfiguration, useDownload, useJobAction, useResolvePreview, useSearch, useSourceStatus,
} from '../../../react/mod.ts'
import { keysOfRef } from '../../../core/src/references.ts'
import { installedForFiles, type ModelStatus } from '../../../core/src/status.ts'
import type { Classification, Family, Fit, SearchHit, SourceId } from '../../../core/src/types.ts'
import type { BrowseFind } from '../lib/browse-route.ts'
import { buildFamilyLineage } from '../lib/family-lineage.ts'
import { usePersistentScroll, usePersistentState } from '../lib/persistent-state.ts'
import { Switch } from '../primitives/switch.tsx'
import { Badge } from '../primitives/badge.tsx'
import { Button } from '../primitives/button.tsx'
import { EmptyState } from '../primitives/empty-state.tsx'
import { ErrorState } from '../primitives/error-state.tsx'
import { Spinner } from '../primitives/spinner.tsx'
import { DownloadAction } from '../components/download-action.tsx'
import { FamilyBadge } from '../components/family-badge.tsx'
import { KindBadge } from '../components/kind-badge.tsx'
import { InfiniteGrid } from '../components/model-grid.tsx'
import { PrecisionBadge } from '../components/precision-badge.tsx'
import { TargetFit } from '../components/target-fit.tsx'
import { showInLibrary } from '../connected/library-view.tsx'

/**
 * What every source browser shares (docs/design.md §10): the props the Browse shell gives a
 * source, the results frame (remembered scroll, loading, errors, infinite pages), the download
 * state of a version and its action, the header-preflight and target-fit panels. A source module
 * (`sources/civitai`, `sources/huggingface`) adds its own filters, cards and detail on top.
 */

export type SourceBrowserProps = {
  /** the model open in this source (the route says which), or none: the results */
  openId?: string
  /** a host's find link: set this source's filters to it, in the source's own terms */
  find?: BrowseFind
  /** open a model of this source (a history entry) */
  onOpen: (id: string) => void
  /** the model was opened in a tab of its own: no results behind it, so the detail offers Browse instead of Back to results */
  standalone?: boolean
  /** back to this source's results (a history entry) */
  onBack: () => void
  /** the Civitai | Hugging Face switch, for the browser's search row */
  sourceSwitch: ReactNode
  nsfwThreshold: number
  /** the host shows its library view; enables "Show in library" */
  onOpenLibrary?: () => void
  className?: string
}

/** One source's browser: adding a source is one of these (and its query builder on the server). */
export type SourceModule = { id: SourceId; label: string; Browser: ComponentType<SourceBrowserProps> }

export function refFor(source: SourceId, modelId: string, versionId: string): string {
  return `${source}:${modelId}@${versionId}`
}

export type BrowseResultsProps<H extends SearchHit> = {
  search: ReturnType<typeof useSearch>
  /** `browse.<source>.results` — each source keeps its own place */
  scrollKey: string
  /** the search the results belong to: a new search starts at the top */
  scope: string
  header: ReactNode
  renderHit: (hit: H) => ReactNode
  /** grid columns (Tailwind classes) and the placeholder shown while a page loads */
  columns?: string
  skeleton?: ReactNode
  className?: string
}

/** A source's search results: header above, hits in an infinite grid, its scroll position remembered per search. */
/**
 * A host's configuration (`PUT /api/configure`) narrows Browse to the families and kinds it supports; turning the "<host> models only" switch off looks
 * past it (remembered under `browse.showAll`) by asking with `all=true`. Without a configuration there is nothing to look
 * past and no switch. NSFW stays capped by the configuration either way.
 */
export function useBrowseScope(): { all: boolean; control: ReactNode } {
  const configuration = useConfiguration().data
  const scoped = Boolean(configuration?.rules?.length)
  const [showAll, setShowAll] = usePersistentState('browse.showAll', false)
  const all = scoped && showAll
  const control = scoped
    ? (
      <label className="flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground" title={`On: only models ${configuration?.by ?? 'the host'} can use. Off: every model.`}>
        <Switch checked={!showAll} onCheckedChange={(only) => setShowAll(!only)} aria-label={`Only ${configuration?.by ?? 'host'} models`} />
        {`${configuration?.by ?? 'Host'} models only`}
      </label>
    )
    : null
  return { all, control }
}

export function BrowseResults<H extends SearchHit>({ search, scrollKey, scope, header, renderHit, columns, skeleton, className }: BrowseResultsProps<H>) {
  const scrollRef = usePersistentScroll(scrollKey, { ready: search.isSuccess, scope })
  const hits = useMemo(() => (search.data?.pages.flatMap((page) => page.hits) ?? []) as H[], [search.data])
  return (
    <div ref={scrollRef} className={className}>
      <div className="flex flex-col gap-2.5">{header}</div>
      <div className="mt-3">
        {search.isPending && <Spinner />}
        {search.isError && <ErrorState message={search.error.message} onRetry={() => search.refetch()} />}
        {search.isSuccess && hits.length === 0 && !search.hasNextPage && <EmptyState title="No results" description="Try other filters or another search term." />}
        {(hits.length > 0 || search.hasNextPage) && (
          <InfiniteGrid
            columns={columns}
            skeleton={skeleton}
            loading={search.isFetchingNextPage}
            hasMore={search.hasNextPage}
            onLoadMore={() => search.fetchNextPage()}
          >
            {hits.map(renderHit)}
          </InfiniteGrid>
        )}
      </div>
    </div>
  )
}

export type VersionDownload = {
  ref: string | undefined
  preview: ReturnType<typeof useResolvePreview>
  /** the files that will be fetched: the ones picked, else the source's default selection */
  selectedFiles: Set<string>
  status: ModelStatus
  action: ReactNode
  errors: ReactNode
}

/**
 * Download state for one version of a source model: the resolve preview for the files picked
 * (undefined: the source's default), its status from the jobs and the library, and the
 * state-aware action (Download → Queued → Downloading … → Installed / Show in library).
 */
export function useVersionDownload({ source, modelId, versionId, latest, files, title, onOpenLibrary }: {
  source: SourceId
  modelId: string
  versionId: string | undefined
  /** the newest version (a bare model key counts for it) */
  latest: boolean
  files: string[] | undefined
  title: string
  onOpenLibrary?: () => void
}): VersionDownload & { sourceStatus: SourceStatus } {
  const ref = versionId ? refFor(source, modelId, versionId) : undefined
  const preview = useResolvePreview(ref, files)
  const selectedFiles = useMemo(() => new Set(files ?? preview.data?.resolution.selected ?? []), [files, preview.data])
  const sourceStatus = useSourceStatus()
  const download = useDownload()
  const jobAction = useJobAction()
  const keys = ref ? keysOfRef(ref) : null
  const installedIds = preview.data ? installedForFiles(preview.data.resolution.files, selectedFiles, preview.data.installed) : undefined
  const status: ModelStatus = keys ? sourceStatus.statusOf({ ...keys, latest }, installedIds) : { state: 'available' }

  const action = (
    <DownloadAction
      status={status}
      starting={download.isPending && download.variables?.ref === ref}
      waiting={!ref ? null
        : !sourceStatus.ready && !sourceStatus.error ? 'Checking what your library already has and what is downloading…'
        : preview.isFetching ? 'Looking up this version\'s files and reading their headers from the source…'
        : null}
      blocked={sourceStatus.error ? 'Could not read the library (see below).'
        : preview.isError ? 'Could not look up this version (see below).'
        : preview.isSuccess && selectedFiles.size === 0 ? 'Pick at least one file to download.'
        : null}
      onDownload={() => ref && download.mutate({ ref, files, title })}
      onPause={(id) => jobAction.mutate({ id, action: 'pause' })}
      onResume={(id) => jobAction.mutate({ id, action: 'resume' })}
      onCancel={(id) => jobAction.mutate({ id, action: 'cancel' })}
      onShowInLibrary={onOpenLibrary
        ? (id) => {
          showInLibrary(id)
          onOpenLibrary()
        }
        : undefined}
    />
  )
  const errors = (
    <>
      {sourceStatus.error && <ErrorState message={`Could not read the library: ${sourceStatus.error.message}`} onRetry={sourceStatus.retry} />}
      {download.isError && <ErrorState message={download.error.message} />}
      {jobAction.isError && <ErrorState message={jobAction.error.message} />}
      {preview.isError && <ErrorState message={`Could not resolve this version: ${preview.error.message}`} onRetry={() => preview.refetch()} />}
    </>
  )
  return { ref, preview, selectedFiles, status, action, errors, sourceStatus }
}

/** What the file itself says, from a header preflight (two small range reads) before anything downloads. */
export function PreflightPanel({ classification, families }: { classification: Classification; families: Family[] }) {
  return (
    <div className="flex flex-col gap-2 rounded-md border border-border p-2.5">
      <p className="text-small font-medium text-muted-foreground">From the file itself (header preflight, before downloading)</p>
      <div className="flex flex-wrap items-center gap-1.5">
        <KindBadge kind={classification.kind} />
        {classification.family && <FamilyBadge family={classification.family} lineage={buildFamilyLineage(classification.family, families)} />}
        <PrecisionBadge precision={classification.precision?.dominant ?? null} mixed={classification.precision?.mixed} scaled={classification.precision?.scaled} />
        <Badge variant="outline">{Math.round(classification.confidence * 100)}% confidence</Badge>
      </div>
      {classification.conflicts.length > 0 && (
        <div className="flex flex-col gap-1 text-small text-destructive">
          {classification.conflicts.map((conflict, index) => <p key={index}>{conflict}</p>)}
        </div>
      )}
    </div>
  )
}

/** Which of weightroom's targets can use it, and how well. */
export function FitsPanel({ fits, labels, className }: { fits: Fit[]; labels?: Map<string, string>; className?: string }) {
  if (fits.length === 0) return null
  return (
    <div className={className ?? 'flex flex-wrap gap-3 rounded-md border border-border p-2.5'}>
      {fits.map((fit) => <TargetFit key={fit.target} fit={fit} targetLabel={labels?.get(fit.target)} />)}
    </div>
  )
}

/** "← Back to results" above a detail (in a tab of its own, with no results behind it: "Browse <source>"), with the source switch (or anything else) on the right. */
export function BackToResults({ onBack, browseLabel, children }: { onBack: () => void; browseLabel?: string; children?: ReactNode }) {
  return (
    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
      <Button variant="ghost" size="sm" onClick={onBack}>{browseLabel ? `Browse ${browseLabel}` : '← Back to results'}</Button>
      {children}
    </div>
  )
}

/** A query without its empty parts — the same search always has the same key (and scroll scope). */
export function compactQuery<Q extends object>(query: Q): Q {
  return Object.fromEntries(
    Object.entries(query).filter(([, value]) => value !== undefined && value !== '' && !(Array.isArray(value) && value.length === 0)),
  ) as Q
}
