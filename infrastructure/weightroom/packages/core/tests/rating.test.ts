import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { contentRatingOf, fitsRating, SEARCH_QUERY_FIELDS, topNsfwLevel } from '../mod.ts'

test('the highest level of Civitai nsfwLevel bits', () => {
  assertEquals([0, 1, 3, 7, 15, 31, 4, 12].map(topNsfwLevel), [0, 1, 2, 4, 8, 16, 4, 8])
})

test('ratings: all keeps everything, nsfw is R and up or flagged, R/X/XXX are exact by the highest level', () => {
  assert(fitsRating('all', 31, false) && fitsRating('safe', 31, false), 'safe is decided by the safe rating, not here')
  assert(fitsRating('nsfw', 4, false) && fitsRating('nsfw', 1, true) && !fitsRating('nsfw', 3, false))
  assert(fitsRating('r', 7, false) && !fitsRating('r', 15, false))
  assert(fitsRating('x', 12, false) && !fitsRating('x', 7, false))
  assert(fitsRating('xxx', 16, false) && fitsRating('xxx', 48, false) && !fitsRating('xxx', 8, false))
})

test('a rating travels in search URLs and unknown values read as the fallback', () => {
  assertEquals(SEARCH_QUERY_FIELDS.civitai.rating, 'string')
  assertEquals(SEARCH_QUERY_FIELDS.hf.rating, 'string')
  assertEquals(contentRatingOf('r'), 'r')
  assertEquals(contentRatingOf('bogus'), 'all')
  assertEquals(contentRatingOf(undefined, 'safe'), 'safe')
})
