import { useMemo } from 'react'
import { MODELSCOPE_SORTS } from '../../../../core/src/search.ts'
import type { ModelScopeSort, SourceVocabulary } from '../../../../core/src/types.ts'
import { type ActiveFilter, ActiveFilters, FilterSelect } from '../../components/filter-controls.tsx'

export type ModelScopeFilters = {
  q: string
  task?: string
  library?: string
  license?: string
  sort?: ModelScopeSort
}

export const MODELSCOPE_FILTERS: ModelScopeFilters = { q: '' }

type Vocabulary = Extract<SourceVocabulary, { source: 'modelscope' }>

export type ModelScopeFilterBarProps = {
  filters: ModelScopeFilters
  onChange: (patch: Partial<ModelScopeFilters>) => void
  vocabulary: Vocabulary | undefined
}

export function ModelScopeFilterBar({ filters, onChange, vocabulary }: ModelScopeFilterBarProps) {
  const tasks = useMemo(() => (vocabulary?.tasks ?? []).map((task) => ({ value: task.id, label: task.label })), [vocabulary?.tasks])
  const libraries = useMemo(() => (vocabulary?.libraries ?? []).map((library) => ({ value: library.id, label: library.label })), [vocabulary?.libraries])
  const licenses = useMemo(() => (vocabulary?.licenses ?? []).map((license) => ({ value: license.id, label: license.label })), [vocabulary?.licenses])
  const labelOf = (options: { value: string; label: string }[], value: string) => options.find((option) => option.value === value)?.label ?? value

  const active: ActiveFilter[] = [
    ...(filters.task ? [{ id: 'task', label: labelOf(tasks, filters.task), onRemove: () => onChange({ task: undefined }) }] : []),
    ...(filters.library ? [{ id: 'library', label: labelOf(libraries, filters.library), onRemove: () => onChange({ library: undefined }) }] : []),
    ...(filters.license ? [{ id: 'license', label: `license ${labelOf(licenses, filters.license)}`, onRemove: () => onChange({ license: undefined }) }] : []),
  ]

  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <FilterSelect label="Task" value={filters.task} options={tasks} anyLabel="Any task" onChange={(task) => onChange({ task })} />
        <FilterSelect label="Library" value={filters.library} options={libraries} anyLabel="Any library" onChange={(library) => onChange({ library })} />
        <FilterSelect label="License" value={filters.license} options={licenses} anyLabel="Any license" onChange={(license) => onChange({ license })} />
        <FilterSelect
          label="Sort"
          value={filters.sort}
          options={MODELSCOPE_SORTS.filter((sort) => sort.id !== 'DownloadsCount').map((sort) => ({ value: sort.id, label: sort.label }))}
          anyLabel="Most downloaded"
          onChange={(sort) => onChange({ sort })}
        />
      </div>
      <ActiveFilters filters={active} onClear={() => onChange({ task: undefined, library: undefined, license: undefined })} />
    </>
  )
}
