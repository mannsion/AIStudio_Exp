import { GitBranch, User } from 'lucide-react'
import { useMemo } from 'react'
import { HF_PARAMETER_BUCKETS, HF_RELATIONS, HF_SORTS, HF_TASK_GROUPS, hfLibraryEntries } from '../../../../core/src/search.ts'
import type { ContentRating, Family, HfRelation, HfSort, SourceVocabulary } from '../../../../core/src/types.ts'
import { SegmentedControl } from '../../primitives/segmented-control.tsx'
import { FLAGGED_RATINGS, RatingSelect } from '../../components/rating-select.tsx'
import { type ActiveFilter, ActiveFilters, FilterSelect, TextFilter } from '../../components/filter-controls.tsx'

/** Everything a person sets in the Hugging Face browser (remembered as one value). */
export type HfFilters = {
  q: string
  author: string
  task?: string
  library?: string
  /** derived from this repo … */
  baseModel: string
  /** … this way (any when unset) */
  relation?: HfRelation
  parameters?: string
  license?: string
  sort?: HfSort
}

export const HF_FILTERS: HfFilters = { q: '', author: '', baseModel: '' }

type Vocabulary = Extract<SourceVocabulary, { source: 'hf' }>

const ANY_RELATION = 'any'
const LIBRARY_GROUPS = [{ id: 'Common', label: 'For image and language models' }, { id: 'More', label: 'More libraries' }]

export type HfFilterBarProps = {
  filters: HfFilters
  onChange: (patch: Partial<HfFilters>) => void
  vocabulary: Vocabulary | undefined
  /** the families weightroom knows: their HF base repos are offered while typing a base model */
  families: Family[]
  /** the rating dropdown, only when the content policy allows NSFW (omit onRatingChange to hide it) */
  rating?: ContentRating
  onRatingChange?: (rating: ContentRating) => void
}

/**
 * The Hub's own filters: task, library, parameter size, license, sort, author, and what a repo
 * derives from — any repo id, optionally narrowed to its fine-tunes, adapters, quantizations or
 * merges (`base_model:<relation>:<repo>`).
 */
export function HfFilterBar({ filters, onChange, vocabulary, families, rating, onRatingChange }: HfFilterBarProps) {
  const tasks = useMemo(() => (vocabulary?.tasks ?? []).map((task) => ({ value: task.id, label: task.label, group: task.group })), [vocabulary?.tasks])
  const libraries = useMemo(() => hfLibraryEntries(vocabulary?.libraries ?? []).map((library) => ({ value: library.id, label: library.label, group: library.group })), [vocabulary?.libraries])
  const licenses = useMemo(() => (vocabulary?.licenses ?? []).map((license) => ({ value: license.id, label: license.label })), [vocabulary?.licenses])
  const bases = useMemo(
    () => families.flatMap((family) => (family.aliases.hfBaseModel ?? []).map((repo) => ({ value: repo, label: family.label }))),
    [families],
  )
  const labelOf = (options: { value: string; label: string }[], value: string) => options.find((option) => option.value === value)?.label ?? value
  const relation = HF_RELATIONS.find((item) => item.id === filters.relation)
  const baseModel = filters.baseModel.trim()

  const active: ActiveFilter[] = [
    ...(filters.task ? [{ id: 'task', label: labelOf(tasks, filters.task), onRemove: () => onChange({ task: undefined }) }] : []),
    ...(filters.library ? [{ id: 'library', label: labelOf(libraries, filters.library), onRemove: () => onChange({ library: undefined }) }] : []),
    ...(filters.parameters
      ? [{ id: 'parameters', label: `${HF_PARAMETER_BUCKETS.find((bucket) => bucket.id === filters.parameters)?.label ?? filters.parameters} parameters`, onRemove: () => onChange({ parameters: undefined }) }]
      : []),
    ...(filters.license ? [{ id: 'license', label: `license ${filters.license}`, onRemove: () => onChange({ license: undefined }) }] : []),
    ...(filters.author.trim() ? [{ id: 'author', label: `by ${filters.author.trim()}`, onRemove: () => onChange({ author: '' }) }] : []),
    ...(baseModel
      ? [{ id: 'base', label: `${relation ? relation.plural : 'Derived from'}${relation ? ' of' : ''} ${baseModel}`, onRemove: () => onChange({ baseModel: '', relation: undefined }) }]
      : []),
  ]

  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <FilterSelect label="Task" value={filters.task} options={tasks} groups={HF_TASK_GROUPS} anyLabel="Any task" onChange={(task) => onChange({ task })} />
        <FilterSelect label="Library" value={filters.library} options={libraries} groups={LIBRARY_GROUPS} anyLabel="Any library" onChange={(library) => onChange({ library })} />
        <FilterSelect
          label="Parameters"
          value={filters.parameters}
          options={HF_PARAMETER_BUCKETS.map((bucket) => ({ value: bucket.id, label: bucket.label }))}
          anyLabel="Any size"
          onChange={(parameters) => onChange({ parameters })}
        />
        <FilterSelect label="License" value={filters.license} options={licenses} anyLabel="Any license" onChange={(license) => onChange({ license })} />
        <FilterSelect
          label="Sort"
          value={filters.sort}
          options={HF_SORTS.filter((sort) => sort.id !== 'trendingScore').map((sort) => ({ value: sort.id, label: sort.label }))}
          anyLabel="Trending"
          onChange={(sort) => onChange({ sort })}
        />
        <TextFilter label="Author" value={filters.author} onChange={(author) => onChange({ author })} icon={<User />} placeholder="Author or org" className="w-40" />
        {onRatingChange && (
          <div className="ml-auto">
            <RatingSelect value={rating ?? 'safe'} ratings={FLAGGED_RATINGS} onChange={onRatingChange} />
          </div>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <TextFilter
          label="Base model"
          value={filters.baseModel}
          onChange={(value) => onChange({ baseModel: value })}
          suggestions={bases}
          icon={<GitBranch />}
          placeholder="Derived from… (org/repo)"
          className="w-72"
        />
        {baseModel && (
          <SegmentedControl
            value={filters.relation ?? ANY_RELATION}
            onChange={(value) => onChange({ relation: value === ANY_RELATION ? undefined : value as HfRelation })}
            options={[{ value: ANY_RELATION, label: 'Any' }, ...HF_RELATIONS.map((item) => ({ value: item.id, label: item.plural }))]}
          />
        )}
      </div>
      <ActiveFilters
        filters={active}
        onClear={() => onChange({ task: undefined, library: undefined, parameters: undefined, license: undefined, author: '', baseModel: '', relation: undefined })}
      />
    </>
  )
}
