import type { SourceId } from '../../../core/src/types.ts'
import { cn } from '../lib/utils.ts'
import { SearchInput } from '../primitives/search-input.tsx'
import { SegmentedControl } from '../primitives/segmented-control.tsx'

export type SearchBarProps = {
  query: string
  onQueryChange: (query: string) => void
  source: SourceId
  onSourceChange: (source: SourceId) => void
  className?: string
}

export function SearchBar({ query, onQueryChange, source, onSourceChange, className }: SearchBarProps) {
  return (
    <div className={cn('flex flex-wrap items-center gap-2', className)}>
      <SearchInput value={query} onChange={onQueryChange} placeholder="Search models…" className="min-w-56 flex-1" />
      <SegmentedControl
        value={source}
        onChange={onSourceChange}
        options={[{ value: 'civitai', label: 'Civitai' }, { value: 'hf', label: 'Hugging Face' }] as const}
      />
    </div>
  )
}
