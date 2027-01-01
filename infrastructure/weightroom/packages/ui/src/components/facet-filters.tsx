import type { ContentRating, Kind } from '../../../core/src/types.ts'
import { cn } from '../lib/utils.ts'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '../primitives/select.tsx'
import { RatingSelect } from './rating-select.tsx'

export type FacetOption<T extends string> = { value: T; label: string; count?: number }

const ALL = '__all__'

function FacetSelect<T extends string>({ label, value, options, onChange, allLabel = `All ${label.toLowerCase()}` }: {
  label: string
  value: T | undefined
  options: FacetOption<T>[]
  onChange: (value: T | undefined) => void
  /** what "no choice" is called */
  allLabel?: string
}) {
  return (
    <Select value={value ?? ALL} onValueChange={(next) => onChange(next === ALL ? undefined : (next as T))}>
      <SelectTrigger size="sm" aria-label={label}>
        <SelectValue placeholder={label} />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={ALL}>{allLabel}</SelectItem>
        {options.map((option) => (
          <SelectItem key={option.value} value={option.value}>
            {option.label}{option.count !== undefined ? ` (${option.count})` : ''}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

export type FacetFiltersProps = {
  /** omit when kinds are chosen elsewhere (the library's kind tabs) */
  kinds?: FacetOption<Kind>[]
  kind?: Kind
  onKindChange?: (kind: Kind | undefined) => void
  families: FacetOption<string>[]
  family?: string
  onFamilyChange: (family: string | undefined) => void
  /** with a family chosen: whether families compatible with it count too, and what they are (labels); omit to hide the switch */
  compatible?: { on: boolean; families: string[]; onChange: (on: boolean) => void }
  sortOptions: FacetOption<string>[]
  sort?: string
  /** what the source's own order is called when no sort is chosen */
  sortDefaultLabel?: string
  onSortChange: (sort: string | undefined) => void
  /** the rating dropdown over `ratings`, only when the content policy allows NSFW (omit onRatingChange to hide it) */
  rating?: ContentRating
  ratings?: readonly ContentRating[]
  onRatingChange?: (rating: ContentRating) => void
  className?: string
}

/** Every option list is host-supplied (from `Taxonomy` and `Facets`) — no family/kind is ever hard-coded here. */
export function FacetFilters({
  kinds, kind, onKindChange, families, family, onFamilyChange, compatible, sortOptions, sort, sortDefaultLabel = 'Default order', onSortChange, rating, ratings, onRatingChange,
  className,
}: FacetFiltersProps) {
  return (
    <div className={cn('flex flex-wrap items-center gap-2', className)}>
      {kinds && onKindChange && <FacetSelect label="Kind" value={kind} options={kinds} onChange={onKindChange} />}
      <FacetSelect label="Family" value={family} options={families} onChange={onFamilyChange} />
      {family && compatible && compatible.families.length > 0 && (
        <label className="flex items-center gap-1.5 text-xs text-muted-foreground" title="Also models that load on this family's engine as compatible">
          <input type="checkbox" checked={compatible.on} onChange={(event) => compatible.onChange(event.target.checked)} />
          + compatible ({compatible.families.join(', ')})
        </label>
      )}
      {sortOptions.length > 0 && <FacetSelect label="Sort" value={sort} options={sortOptions} onChange={onSortChange} allLabel={sortDefaultLabel} />}
      {onRatingChange && ratings?.length ? (
        <div className="ml-auto">
          <RatingSelect value={rating ?? ratings[0]!} ratings={ratings} onChange={onRatingChange} />
        </div>
      ) : null}
    </div>
  )
}
