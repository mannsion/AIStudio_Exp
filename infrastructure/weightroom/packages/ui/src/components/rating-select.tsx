import { CONTENT_RATINGS, type ContentRating } from '../../../core/src/types.ts'
import { FilterSelect } from './filter-controls.tsx'

/** What each source can tell apart: Civitai rates by level, the Hub and the library only flag NSFW. */
export const LEVELLED_RATINGS: readonly ContentRating[] = ['safe', 'all', 'nsfw', 'r', 'x', 'xxx']
export const FLAGGED_RATINGS: readonly ContentRating[] = ['safe', 'all', 'nsfw']
export const LIBRARY_RATINGS: readonly ContentRating[] = ['all', 'safe', 'nsfw']

/** A remembered rating, checked against what this place offers: anything else is its first, resting choice. */
export function ratingIn(ratings: readonly ContentRating[], value: unknown): ContentRating {
  return ratings.includes(value as ContentRating) ? value as ContentRating : ratings[0]!
}

/**
 * The content rating dropdown (Safe, All ratings, NSFW only, Rated R/X/XXX — whichever `ratings` lists; the first is the
 * resting choice and is not highlighted). Shown only while the content policy allows NSFW: with NSFW off there is
 * nothing to choose, so callers leave it out.
 */
export function RatingSelect({ value, ratings, onChange, className }: {
  value: ContentRating
  ratings: readonly ContentRating[]
  onChange: (rating: ContentRating) => void
  className?: string
}) {
  const [rest, ...others] = ratings
  const label = (id: ContentRating) => CONTENT_RATINGS.find((rating) => rating.id === id)?.label ?? id
  return (
    <FilterSelect
      label="Rating"
      value={value === rest ? undefined : value}
      anyLabel={label(rest!)}
      options={others.map((id) => ({ value: id, label: label(id) }))}
      onChange={(next) => onChange(next ?? rest!)}
      className={className}
    />
  )
}
