import { useSearch, useSourceStatus, useSourceVocabulary, useTaxonomy, useWeightroom } from '../../../../react/mod.ts'
import { sourceModelKey } from '../../../../core/src/references.ts'
import type { ModelScopeSearchHit, ModelScopeSearchQuery } from '../../../../core/src/types.ts'
import { useDebouncedValue } from '../../lib/debounce.ts'
import { usePersistentState } from '../../lib/persistent-state.ts'
import { SearchInput } from '../../primitives/search-input.tsx'
import { BrowseResults, compactQuery, type SourceBrowserProps, useBrowseScope } from '../shared.tsx'
import { ModelCardMenu } from '../card-menu.tsx'
import { ModelScopeCardSkeleton, ModelScopeModelCard } from './card.tsx'
import { ModelScopeDetail } from './detail.tsx'
import { MODELSCOPE_FILTERS, ModelScopeFilterBar, type ModelScopeFilters } from './filters.tsx'

const TEXT_COLUMNS = 'grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4'

export function ModelScopeBrowser({ openId, standalone, onOpen, onBack, sourceSwitch, nsfwThreshold, onOpenLibrary, className }: SourceBrowserProps) {
  const client = useWeightroom()
  const [filters, setFilters] = usePersistentState<ModelScopeFilters>('browse.modelscope.filters', MODELSCOPE_FILTERS)
  const change = (patch: Partial<ModelScopeFilters>) => setFilters((current) => ({ ...current, ...patch }))
  const [lastOpened, setLastOpened] = usePersistentState<string | undefined>('browse.modelscope.lastOpened', undefined)
  const scope = useBrowseScope()
  const vocabulary = useSourceVocabulary('modelscope', scope.all ? { all: true } : undefined)
  const taxonomy = useTaxonomy(scope.all ? { all: true } : undefined)
  const families = taxonomy.data?.families ?? []
  const kinds = taxonomy.data?.kinds ?? []
  const status = useSourceStatus()

  const q = useDebouncedValue(filters.q)
  const query: ModelScopeSearchQuery = compactQuery({
    source: 'modelscope',
    q: q.trim(),
    task: filters.task,
    library: filters.library,
    license: filters.license,
    sort: filters.sort,
  })
  const scopedQuery = scope.all ? { ...query, all: true } : query
  const search = useSearch(scopedQuery)

  if (openId) {
    return (
      <ModelScopeDetail
        key={openId}
        id={openId}
        families={families}
        kinds={kinds}
        targets={taxonomy.data?.targets ?? []}
        sourceSwitch={sourceSwitch}
        standalone={standalone}
        onBack={onBack}
        onOpenLibrary={onOpenLibrary}
        onFilter={(patch) => {
          change(patch)
          onBack()
        }}
        className={className}
      />
    )
  }

  return (
    <BrowseResults<ModelScopeSearchHit>
      search={search}
      scrollKey="browse.modelscope.results"
      scope={JSON.stringify(scopedQuery)}
      columns={TEXT_COLUMNS}
      skeleton={<ModelScopeCardSkeleton />}
      className={className}
      header={
        <>
          <div className="flex flex-wrap items-center gap-2">
            <SearchInput value={filters.q} onChange={(value) => change({ q: value })} placeholder="Search ModelScope repos…" className="min-w-56 flex-1" />
            {scope.control}
            {sourceSwitch}
          </div>
          <ModelScopeFilterBar filters={filters} onChange={change} vocabulary={vocabulary.data} />
        </>
      }
      renderHit={(hit) => (
        <ModelCardMenu
          key={hit.id}
          source="modelscope"
          id={hit.id}
          name={hit.id}
          status={status.statusOf({ model: sourceModelKey('modelscope', hit.id) })}
          onOpen={() => {
            setLastOpened(hit.id)
            onOpen(hit.id)
          }}
        >
          <ModelScopeModelCard
            hit={hit}
            families={families}
            kinds={kinds}
            thumbnail={hit.thumbnail?.url ? client.thumbUrl(hit.thumbnail.url) : undefined}
            nsfwThreshold={nsfwThreshold}
            status={status.statusOf({ model: sourceModelKey('modelscope', hit.id) })}
            selected={lastOpened === hit.id}
            onOpen={() => {
              setLastOpened(hit.id)
              onOpen(hit.id)
            }}
          />
        </ModelCardMenu>
      )}
    />
  )
}
