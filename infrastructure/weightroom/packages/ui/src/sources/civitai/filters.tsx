import { AtSign, Hash } from 'lucide-react'
import { useMemo } from 'react'
import {
  CIVITAI_CHECKPOINT_TYPES, CIVITAI_PERIODS, CIVITAI_SORTS, civitaiTypeEntries, groupCivitaiBaseModels,
} from '../../../../core/src/search.ts'
import type { CivitaiPeriod, CivitaiSearchQuery, CivitaiSort, ContentRating, SourceVocabulary } from '../../../../core/src/types.ts'
import { LEVELLED_RATINGS, RatingSelect } from '../../components/rating-select.tsx'
import {
  type ActiveFilter, ActiveFilters, FilterSelect, MultiSelectFilter, type MultiSelectGroup, TextFilter,
} from '../../components/filter-controls.tsx'

/** Everything a person sets in the Civitai browser (remembered as one value). */
export type CivitaiFilters = {
  q: string
  types: string[]
  baseModels: string[]
  sort?: CivitaiSort
  period?: CivitaiPeriod
  checkpointType?: NonNullable<CivitaiSearchQuery['checkpointType']>
  /** creator */
  username: string
  tag: string
}

export const CIVITAI_FILTERS: CivitaiFilters = { q: '', types: [], baseModels: [], username: '', tag: '' }

type Vocabulary = Extract<SourceVocabulary, { source: 'civitai' }>

/** Civitai's types in their groups (Models, Adapters, Components, …); a heading picks the whole group. */
function typeGroups(types: readonly string[]): MultiSelectGroup[] {
  const entries = civitaiTypeEntries(types)
  const groups = [...new Set(entries.map((entry) => entry.group ?? 'Other'))]
  return groups.map((group) => ({
    id: group,
    label: group,
    options: entries.filter((entry) => (entry.group ?? 'Other') === group).map((entry) => ({ value: entry.id, label: entry.label })),
  }))
}

/** Civitai's base models under weightroom's family tree; a family's heading picks its whole lineage. */
function baseModelGroups(baseModels: readonly string[]): MultiSelectGroup[] {
  return groupCivitaiBaseModels(baseModels).map((group) => ({
    id: group.family ?? 'other',
    label: group.label,
    depth: group.depth,
    values: group.lineage,
    options: group.baseModels.map((label) => ({ value: label, label })),
  }))
}

export type CivitaiFilterBarProps = {
  filters: CivitaiFilters
  onChange: (patch: Partial<CivitaiFilters>) => void
  vocabulary: Vocabulary | undefined
  /** the rating dropdown, only when the content policy allows NSFW (omit onRatingChange to hide it) */
  rating?: ContentRating
  onRatingChange?: (rating: ContentRating) => void
  /** the base models compatible with the chosen ones for the chosen types, and whether they are searched too */
  compatible?: { on: boolean; baseModels: string[]; onChange: (on: boolean) => void }
}

/** Civitai's own filters: type, base model (by family lineage), sort and period, checkpoint type, creator, tag. */
export function CivitaiFilterBar({ filters, onChange, vocabulary, rating, onRatingChange, compatible }: CivitaiFilterBarProps) {
  const types = useMemo(() => typeGroups(vocabulary?.types ?? []), [vocabulary?.types])
  const baseModels = useMemo(() => baseModelGroups(vocabulary?.baseModels ?? []), [vocabulary?.baseModels])
  const typeLabel = new Map(civitaiTypeEntries(vocabulary?.types ?? []).map((entry) => [entry.id, entry.label]))
  // checkpoint type only narrows checkpoints
  const checkpoints = filters.types.length === 0 || filters.types.includes('Checkpoint')

  const active: ActiveFilter[] = [
    ...filters.types.map((type) => ({ id: `type:${type}`, label: typeLabel.get(type) ?? type, onRemove: () => onChange({ types: filters.types.filter((item) => item !== type) }) })),
    ...filters.baseModels.map((base) => ({ id: `base:${base}`, label: base, onRemove: () => onChange({ baseModels: filters.baseModels.filter((item) => item !== base) }) })),
    ...(filters.period ? [{ id: 'period', label: CIVITAI_PERIODS.find((period) => period.id === filters.period)?.label ?? filters.period, onRemove: () => onChange({ period: undefined }) }] : []),
    ...(filters.checkpointType && checkpoints ? [{ id: 'checkpoint', label: `${filters.checkpointType} checkpoints`, onRemove: () => onChange({ checkpointType: undefined }) }] : []),
    ...(filters.username.trim() ? [{ id: 'creator', label: `by ${filters.username.trim()}`, onRemove: () => onChange({ username: '' }) }] : []),
    ...(filters.tag.trim() ? [{ id: 'tag', label: `#${filters.tag.trim()}`, onRemove: () => onChange({ tag: '' }) }] : []),
  ]

  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <MultiSelectFilter label="Type" values={filters.types} groups={types} onChange={(next) => onChange({ types: next })} />
        <MultiSelectFilter label="Base model" values={filters.baseModels} groups={baseModels} onChange={(next) => onChange({ baseModels: next })} searchable />
        {compatible && compatible.baseModels.length > 0 && (
          <label className="flex items-center gap-1.5 text-xs text-muted-foreground" title="Also models made for base models these load as compatible">
            <input type="checkbox" checked={compatible.on} onChange={(event) => compatible.onChange(event.target.checked)} />
            + compatible ({compatible.baseModels.join(', ')})
          </label>
        )}
        <FilterSelect
          label="Sort"
          value={filters.sort}
          options={CIVITAI_SORTS.map((sort) => ({ value: sort.id, label: sort.label }))}
          anyLabel={filters.q.trim() ? 'Best match' : 'Civitai default'}
          onChange={(sort) => onChange({ sort })}
        />
        <FilterSelect
          label="Period"
          value={filters.period}
          options={CIVITAI_PERIODS.filter((period) => period.id !== 'AllTime').map((period) => ({ value: period.id, label: period.label }))}
          anyLabel="All time"
          onChange={(period) => onChange({ period })}
        />
        {checkpoints && (
          <FilterSelect
            label="Checkpoint type"
            value={filters.checkpointType}
            options={CIVITAI_CHECKPOINT_TYPES.map((type) => ({ value: type.id, label: type.label }))}
            anyLabel="Trained or merge"
            onChange={(checkpointType) => onChange({ checkpointType })}
          />
        )}
        <TextFilter label="Creator" value={filters.username} onChange={(username) => onChange({ username })} icon={<AtSign />} className="w-36" />
        <TextFilter label="Tag" value={filters.tag} onChange={(tag) => onChange({ tag })} icon={<Hash />} className="w-32" />
        {onRatingChange && (
          <div className="ml-auto">
            <RatingSelect value={rating ?? 'safe'} ratings={LEVELLED_RATINGS} onChange={onRatingChange} />
          </div>
        )}
      </div>
      <ActiveFilters filters={active} onClear={() => onChange({ types: [], baseModels: [], period: undefined, checkpointType: undefined, username: '', tag: '' })} />
    </>
  )
}
