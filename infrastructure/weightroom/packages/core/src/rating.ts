import { CONTENT_RATINGS, type ContentRating } from './types.ts'

/** The Civitai rating levels, highest first (`nsfwLevel` bits: 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX). */
const LEVELS = [16, 8, 4, 2, 1]
/** The lowest adult level (R). */
const ADULT = 4

/** The highest rating level in Civitai `nsfwLevel` bits, 0 when unknown. */
export function topNsfwLevel(bits: number): number {
  return LEVELS.find((level) => (bits & level) !== 0) ?? 0
}

/** A stored or requested rating, checked: anything else reads as `fallback`. */
export function contentRatingOf(value: unknown, fallback: ContentRating = 'all'): ContentRating {
  return CONTENT_RATINGS.some((rating) => rating.id === value) ? value as ContentRating : fallback
}

/**
 * Whether something with Civitai `nsfwLevel` bits `level`, flagged NSFW by its creator or not, fits a rating choice.
 * `safe` is decided by the safe rating (`withinRating` in source-civitai) and `all` keeps everything, so both are true
 * here; `nsfw` is anything rated R or above, or flagged; R, X and XXX are the highest level exactly (XXX and above).
 */
export function fitsRating(rating: ContentRating, level: number, nsfw: boolean): boolean {
  const top = topNsfwLevel(level)
  switch (rating) {
    case 'safe': case 'all': return true
    case 'nsfw': return nsfw || top >= ADULT
    case 'r': return top === 4
    case 'x': return top === 8
    case 'xxx': return top >= 16
  }
}
