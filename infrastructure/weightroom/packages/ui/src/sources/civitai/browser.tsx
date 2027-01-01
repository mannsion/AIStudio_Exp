import { AtSign, Hash } from 'lucide-react'
import { type ReactNode, useEffect } from 'react'
import { civitaiBaseModelsForFamily, civitaiTypesToFind, compatibleCivitaiBaseModels } from '../../../../core/src/search.ts'
import { TARGETS } from '../../../../core/src/targets.ts'
import type { BrowseFind } from '../../lib/browse-route.ts'
import { useSearch, useSourceModel, useSourceStatus, useSourceVocabulary, useTaxonomy, useWeightroom } from '../../../../react/mod.ts'
import { keysOfRef, sourceModelKey } from '../../../../core/src/references.ts'
import { DEFAULT_CIVITAI_HIDDEN_WORDS, DEFAULT_CIVITAI_SAFE_RATING, type CivitaiSafeRating, type CivitaiSearchHit, type CivitaiSearchQuery, type ContentRating, type Family } from '../../../../core/src/types.ts'
import { LEVELLED_RATINGS, ratingIn } from '../../components/rating-select.tsx'
import { HIDDEN_WORDS_KEY, SAFE_RATING_KEY } from '../../lib/content-policy.tsx'
import { useContentPolicy } from '../../lib/content-policy.tsx'
import { useDebouncedValue } from '../../lib/debounce.ts'
import { formatRelativeTime } from '../../lib/format.ts'
import { usePersistentScroll, usePersistentState, writePersistentState } from '../../lib/persistent-state.ts'
import { Badge } from '../../primitives/badge.tsx'
import { Button } from '../../primitives/button.tsx'
import { ErrorState } from '../../primitives/error-state.tsx'
import { SearchInput } from '../../primitives/search-input.tsx'
import { Spinner } from '../../primitives/spinner.tsx'
import { ModelDetail } from '../../components/model-detail.tsx'
import { BackToResults, BrowseResults, compactQuery, FitsPanel, PreflightPanel, refFor, type SourceBrowserProps, useBrowseScope, useVersionDownload } from '../shared.tsx'
import { ModelCardMenu } from '../card-menu.tsx'
import { AccessBadge, BaseModelBadge, CivitaiModelCard, civitaiTypeLabel } from './card.tsx'
import { CIVITAI_FILTERS, CivitaiFilterBar, type CivitaiFilters } from './filters.tsx'

/**
 * The filters a find link means on Civitai: the types of its kinds and the base models of its families (with their
 * descendants), or the types and base models a target's rules for one role accept.
 */
function findFilters(current: CivitaiFilters, find: BrowseFind): CivitaiFilters {
  const unique = (values: string[]) => [...new Set(values)]
  const base = { ...CIVITAI_FILTERS, sort: find.sort ?? current.sort, period: current.period, q: find.q ?? '' }
  if (find.families?.length || find.kinds?.length) {
    return {
      ...base,
      types: unique((find.kinds ?? []).flatMap((kind) => civitaiTypesToFind(kind as Parameters<typeof civitaiTypesToFind>[0]))),
      baseModels: unique((find.families ?? []).flatMap((family) => civitaiBaseModelsForFamily(family, { lineage: true }))),
    }
  }
  const role = find.role ?? 'model'
  const rules = TARGETS.find((target) => target.id === find.target)?.accepts.filter((rule) => (rule.role ?? rule.id) === role) ?? []
  return {
    ...base,
    types: unique(rules.flatMap((rule) => [rule.kind].flat().flatMap(civitaiTypesToFind))),
    baseModels: unique(rules.flatMap((rule) => 'within' in rule.family ? civitaiBaseModelsForFamily(rule.family.within, { lineage: true }) : civitaiBaseModelsForFamily(rule.family.is))),
  }
}

/**
 * Civitai, browsed in Civitai's terms: model types, base models by family lineage, its sorts and
 * periods, checkpoint type, creator and tag; image-first cards; the detail with its gallery,
 * versions, trigger words and files. Everything is remembered under `browse.civitai.*` (the NSFW
 * switch under `browse.nsfw`), apart from the Hugging Face browser's own state.
 */
export function CivitaiBrowser({ openId, standalone, find, onOpen, onBack, sourceSwitch, nsfwThreshold, onOpenLibrary, className }: SourceBrowserProps) {
  const client = useWeightroom()
  const [saved, setFilters] = usePersistentState<CivitaiFilters>('browse.civitai.filters', CIVITAI_FILTERS)
  // a find link replaces what is searched (types, base models, its words or none; no creator or tag) and keeps the sort
  // unless it names one, and the period; it is searched at once and saved as the filters, so the results stay when the
  // route goes back to plain
  const filters = find ? findFilters(saved, find) : saved
  const findKey = find ? JSON.stringify(find) : null
  useEffect(() => {
    if (find) setFilters(findFilters(saved, find))
  }, [findKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const change = (patch: Partial<CivitaiFilters>) => setFilters((current) => ({ ...current, ...patch }))
  const { allowNsfw } = useContentPolicy()
  // the rating is remembered (the old "Show NSFW" switch reads as All ratings), but only counts while NSFW is allowed
  const [shownNsfw] = usePersistentState('browse.nsfw', false)
  const [ratingChoice, setRating] = usePersistentState<ContentRating>('browse.civitai.rating', shownNsfw ? 'all' : 'safe')
  const rating = allowNsfw ? ratingIn(LEVELLED_RATINGS, ratingChoice) : 'safe'
  const nsfw = rating !== 'safe'
  // with NSFW off, results are capped at this rating (Settings › Content)
  const [safeRating] = usePersistentState<CivitaiSafeRating>(SAFE_RATING_KEY, DEFAULT_CIVITAI_SAFE_RATING)
  const [hiddenWords] = usePersistentState<string[]>(HIDDEN_WORDS_KEY, DEFAULT_CIVITAI_HIDDEN_WORDS)
  const [lastOpened, setLastOpened] = usePersistentState<string | undefined>('browse.civitai.lastOpened', undefined)
  const scope = useBrowseScope()
  const vocabulary = useSourceVocabulary('civitai', scope.all ? { all: true } : undefined)
  const families = useTaxonomy(scope.all ? { all: true } : undefined).data?.families ?? []
  const status = useSourceStatus()

  // typing settles before it searches; picking a filter searches at once
  const [q, username, tag] = JSON.parse(useDebouncedValue(JSON.stringify([filters.q, filters.username, filters.tag]))) as string[]
  const [compatibleOn, setCompatibleOn] = usePersistentState('browse.civitai.compatible', true)
  const compatibleBases = compatibleCivitaiBaseModels(filters.baseModels, filters.types)
  const query: CivitaiSearchQuery = compactQuery({
    source: 'civitai', q: q.trim(), types: filters.types, baseModels: compatibleOn ? [...filters.baseModels, ...compatibleBases] : filters.baseModels, sort: filters.sort, period: filters.period,
    checkpointType: filters.types.length === 0 || filters.types.includes('Checkpoint') ? filters.checkpointType : undefined,
    username: username.trim(), tag: tag.trim(), nsfw: nsfw || undefined, rating: nsfw && rating !== 'all' ? rating : undefined,
    safeRating: nsfw ? undefined : safeRating, hiddenWords: nsfw || !hiddenWords.length ? undefined : hiddenWords,
  })
  const scopedQuery = scope.all ? { ...query, all: true } : query
  // the search lives here, above both the results and the detail, so opening a model never drops it
  const search = useSearch(scopedQuery)

  if (openId) {
    return (
      <CivitaiDetail
        key={openId}
        id={openId}
        families={families}
        nsfwThreshold={nsfwThreshold}
        browsingNsfw={nsfw}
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
    <BrowseResults<CivitaiSearchHit>
      search={search}
      scrollKey="browse.civitai.results"
      scope={JSON.stringify(scopedQuery)}
      className={className}
      header={
        <>
          <div className="flex flex-wrap items-center gap-2">
            <SearchInput value={filters.q} onChange={(value) => change({ q: value })} placeholder="Search Civitai…" className="min-w-56 flex-1" />
            {scope.control}
            {sourceSwitch}
          </div>
          <CivitaiFilterBar filters={filters} onChange={change} compatible={{ on: compatibleOn, onChange: setCompatibleOn, baseModels: compatibleBases }} vocabulary={vocabulary.data} rating={rating} onRatingChange={allowNsfw ? setRating : undefined} />
        </>
      }
      renderHit={(hit) => (
        <ModelCardMenu
          key={hit.id}
          source="civitai"
          id={hit.id}
          name={hit.name}
          versionId={hit.latest}
          versionName={hit.civitai.version}
          status={status.statusOf((hit.latest && keysOfRef(refFor('civitai', hit.id, hit.latest))) || { model: sourceModelKey('civitai', hit.id) })}
          onOpen={() => {
            setLastOpened(hit.id)
            if (hit.latest) writePersistentState('browse.civitai.version', hit.latest, sourceModelKey('civitai', hit.id))
            onOpen(hit.id)
          }}
        >
        <CivitaiModelCard
          hit={hit}
          families={families}
          thumbnail={hit.thumbnail ? client.thumbUrl(hit.thumbnail.url) : undefined}
          nsfwThreshold={nsfwThreshold}
          // a search filtered by base model lists only the matching versions: the card shows, and its status
          // and detail follow, that version, not the model's newest one
          status={status.statusOf((hit.latest && keysOfRef(refFor('civitai', hit.id, hit.latest))) || { model: sourceModelKey('civitai', hit.id) })}
          selected={hit.id === lastOpened}
          onOpen={() => {
            setLastOpened(hit.id)
            if (hit.latest) writePersistentState('browse.civitai.version', hit.latest, sourceModelKey('civitai', hit.id))
            onOpen(hit.id)
          }}
        />
        </ModelCardMenu>
      )}
    />
  )
}

function CivitaiDetail({ id, standalone, families, nsfwThreshold, browsingNsfw, sourceSwitch, onBack, onOpenLibrary, onFilter, className }: {
  id: string
  standalone?: boolean
  families: Family[]
  nsfwThreshold: number
  browsingNsfw: boolean
  sourceSwitch: ReactNode
  onBack: () => void
  onOpenLibrary?: () => void
  /** search Civitai for this creator, tag or base model instead */
  onFilter: (patch: Partial<CivitaiFilters>) => void
  className?: string
}) {
  const client = useWeightroom()
  const modelKey = sourceModelKey('civitai', id)
  const detail = useSourceModel('civitai', id)
  const versions = detail.data?.versions ?? []
  const [versionId, setVersionId] = usePersistentState<string | undefined>('browse.civitai.version', undefined, { scope: modelKey })
  const version = versions.find((item) => item.id === versionId) ?? versions[0]
  const versionKey = version ? `${modelKey}@${version.id}` : ''
  // per version: the files picked (undefined: Civitai's default selection) and the image shown
  const [chosenFiles, setChosenFiles] = usePersistentState<string[] | undefined>('browse.civitai.files', undefined, { scope: versionKey })
  const [imageIndex, setImageIndex] = usePersistentState('browse.civitai.image', 0, { scope: versionKey })
  const scrollRef = usePersistentScroll('browse.civitai.detail', { ready: detail.isSuccess, scope: modelKey })
  const download = useVersionDownload({
    source: 'civitai', modelId: id, versionId: version?.id, latest: version === versions[0], files: chosenFiles,
    title: [detail.data?.name, version?.name].filter(Boolean).join(' · '), onOpenLibrary,
  })
  const info = detail.data?.civitai
  const classification = download.preview.data?.classification

  return (
    <div ref={scrollRef} className={className}>
      <BackToResults onBack={onBack} browseLabel={standalone ? 'Civitai' : undefined}>{sourceSwitch}</BackToResults>
      {detail.isPending && <Spinner />}
      {detail.isError && <ErrorState message={detail.error.message} onRetry={() => detail.refetch()} />}
      {detail.data && (
        <div className="flex flex-col gap-3">
          <ModelDetail
            detail={detail.data}
            selectedVersionId={version?.id}
            onSelectVersion={setVersionId}
            selectedFiles={download.selectedFiles}
            onToggleFile={(path, isSelected) => {
              const next = new Set(download.selectedFiles)
              if (isSelected) next.add(path); else next.delete(path)
              setChosenFiles([...next])
            }}
            imageIndex={imageIndex}
            onImageIndexChange={setImageIndex}
            nsfwThreshold={nsfwThreshold}
            imageUrl={client.thumbUrl}
            browsingNsfw={browsingNsfw}
            badges={
              <>
                {info && <Badge variant="outline" className="font-normal">{civitaiTypeLabel(info.type)}</Badge>}
                {version?.baseModel && (
                  <button type="button" title="Search this base model" onClick={() => onFilter({ baseModels: [version.baseModel!] })}>
                    <BaseModelBadge baseModel={version.baseModel} families={families} />
                  </button>
                )}
                {version?.earlyAccess && version === versions[0] && info?.access && <AccessBadge access={info.access} />}
                {detail.data.creator && (
                  <Button variant="link" size="xs" className="h-auto px-0" onClick={() => onFilter({ username: detail.data.creator!.name })}>
                    <AtSign className="size-3" />
                    {detail.data.creator.name}
                  </Button>
                )}
              </>
            }
            facts={version?.publishedAt && <span>published {formatRelativeTime(version.publishedAt)}</span>}
            related={detail.data.tags.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                {detail.data.tags.slice(0, 16).map((tag) => (
                  <Button key={tag} variant="outline" size="xs" className="font-normal" onClick={() => onFilter({ tag })}>
                    <Hash className="size-3" />
                    {tag}
                  </Button>
                ))}
              </div>
            )}
            action={download.action}
          />
          {download.errors}
          {classification && <PreflightPanel classification={classification} families={families} />}
          {download.preview.data && <FitsPanel fits={download.preview.data.fits} />}
        </div>
      )}
    </div>
  )
}
