import { useSearch, useSourceStatus, useSourceVocabulary, useTaxonomy, useWeightroom } from '../../../../react/mod.ts'
import { sourceModelKey } from '../../../../core/src/references.ts'
import type { ContentRating, HfSearchHit, HfSearchQuery } from '../../../../core/src/types.ts'
import { useContentPolicy } from '../../lib/content-policy.tsx'
import { useDebouncedValue } from '../../lib/debounce.ts'
import { usePersistentState } from '../../lib/persistent-state.ts'
import { SearchInput } from '../../primitives/search-input.tsx'
import { BrowseResults, compactQuery, type SourceBrowserProps, useBrowseScope } from '../shared.tsx'
import { ModelCardMenu } from '../card-menu.tsx'
import { HfCardSkeleton, HfModelCard } from './card.tsx'
import { HfDetail } from './detail.tsx'
import { HF_FILTERS, HfFilterBar, type HfFilters } from './filters.tsx'
import { FLAGGED_RATINGS, ratingIn } from '../../components/rating-select.tsx'

const TEXT_COLUMNS = 'grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4'

/**
 * Hugging Face, browsed in the Hub's terms: task, library, parameter size, license, author and
 * base-model relations (a model's fine-tunes, adapters, quantizations, merges); text-first cards;
 * a detail with the model card and the repo's variants. Everything is remembered under
 * `browse.hf.*`, apart from the Civitai browser's own state.
 */
export function HfBrowser({ openId, standalone, onOpen, onBack, sourceSwitch, nsfwThreshold, onOpenLibrary, className }: SourceBrowserProps) {
  const client = useWeightroom()
  const [filters, setFilters] = usePersistentState<HfFilters>('browse.hf.filters', HF_FILTERS)
  const change = (patch: Partial<HfFilters>) => setFilters((current) => ({ ...current, ...patch }))
  const { allowNsfw } = useContentPolicy()
  // the rating is remembered (the old "Show NSFW" switch reads as All ratings), but only counts while NSFW is allowed
  const [shownNsfw] = usePersistentState('browse.hf.nsfw', false)
  const [ratingChoice, setRating] = usePersistentState<ContentRating>('browse.hf.rating', shownNsfw ? 'all' : 'safe')
  const rating = allowNsfw ? ratingIn(FLAGGED_RATINGS, ratingChoice) : 'safe'
  const nsfw = rating !== 'safe'
  const [lastOpened, setLastOpened] = usePersistentState<string | undefined>('browse.hf.lastOpened', undefined)
  const scope = useBrowseScope()
  const vocabulary = useSourceVocabulary('hf', scope.all ? { all: true } : undefined)
  const taxonomy = useTaxonomy(scope.all ? { all: true } : undefined)
  const families = taxonomy.data?.families ?? []
  const kinds = taxonomy.data?.kinds ?? []
  const status = useSourceStatus()

  const [q, author, baseModel] = JSON.parse(useDebouncedValue(JSON.stringify([filters.q, filters.author, filters.baseModel]))) as string[]
  const query: HfSearchQuery = compactQuery({
    source: 'hf', q: q.trim(), author: author.trim(), task: filters.task, library: filters.library, baseModel: baseModel.trim(),
    relation: baseModel.trim() ? filters.relation : undefined, parameters: filters.parameters, license: filters.license, sort: filters.sort,
    nsfw: nsfw || undefined, rating: nsfw && rating !== 'all' ? rating : undefined,
  })
  const scopedQuery = scope.all ? { ...query, all: true } : query
  // the search lives here, above both the results and the detail, so opening a model never drops it
  const search = useSearch(scopedQuery)

  if (openId) {
    return (
      <HfDetail
        key={openId}
        id={openId}
        families={families}
        kinds={kinds}
        targets={taxonomy.data?.targets ?? []}
        sourceSwitch={sourceSwitch}
        standalone={standalone}
        onBack={onBack}
        onOpen={onOpen}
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
    <BrowseResults<HfSearchHit>
      search={search}
      scrollKey="browse.hf.results"
      scope={JSON.stringify(scopedQuery)}
      columns={TEXT_COLUMNS}
      skeleton={<HfCardSkeleton />}
      className={className}
      header={
        <>
          <div className="flex flex-wrap items-center gap-2">
            <SearchInput value={filters.q} onChange={(value) => change({ q: value })} placeholder="Search Hugging Face repos…" className="min-w-56 flex-1" />
            {scope.control}
            {sourceSwitch}
          </div>
          <HfFilterBar
            filters={filters}
            onChange={change}
            vocabulary={vocabulary.data}
            families={families}
            rating={rating}
            onRatingChange={allowNsfw ? setRating : undefined}
          />
        </>
      }
      renderHit={(hit) => (
        <ModelCardMenu
          key={hit.id}
          source="hf"
          id={hit.id}
          name={hit.id}
          status={status.statusOf({ model: sourceModelKey('hf', hit.id) })}
          onOpen={() => {
            setLastOpened(hit.id)
            onOpen(hit.id)
          }}
        >
        <HfModelCard
          hit={hit}
          families={families}
          kinds={kinds}
          thumbnail={hit.thumbnail ? client.thumbUrl(hit.thumbnail.url) : undefined}
          nsfwThreshold={nsfwThreshold}
          status={status.statusOf({ model: sourceModelKey('hf', hit.id) })}
          selected={hit.id === lastOpened}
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
