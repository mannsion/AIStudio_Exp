import { test } from 'bun:test'
import { assertEquals, assertThrows } from '@weightroom/core/test-assert'
import {
  checkedNote, checkedResearchRequest, DIGEST_DEFAULTS, digestOptionsOf, digestParamsFromParams, notesQueryFromParams, ResearchInputError,
} from '../src/research.ts'

/** What research input weightroom takes: notes and digest requests checked and refused with a reason, never cut. */

const note = { source: 'civitai', modelId: ' 7 ', author: 'scout', topic: 'painterly knights', verdict: 'promising', text: 'Strong brush work.' }

test('checkedNote: parts trimmed, optional parts null, anything out of bounds refused', () => {
  assertEquals(checkedNote({ ...note, prompting: '  ', strength: 0.7 }), {
    source: 'civitai', modelId: '7', versionId: null, author: 'scout', topic: 'painterly knights', verdict: 'promising', text: 'Strong brush work.',
    prompting: null, strength: 0.7,
  })
  const refused = (input: unknown, message: string) => assertThrows(() => checkedNote(input), ResearchInputError, message)
  refused(null, 'JSON object')
  refused({ ...note, source: 'web' }, 'source is civitai or hf')
  refused({ ...note, verdict: 'great' }, 'verdict is recommended, promising, rejected')
  refused({ ...note, text: ' ' }, 'text is required')
  refused({ ...note, topic: 'x'.repeat(201) }, 'topic is at most 200 characters')
  refused({ ...note, author: 42 }, 'author must be text')
  refused({ ...note, strength: 9 }, 'strength is a number from -5 to 5')
})

test('digestOptionsOf: defaults filled in, bounds refused', () => {
  assertEquals(digestOptionsOf({}), DIGEST_DEFAULTS)
  assertEquals(digestOptionsOf({ terms: 5, descriptionChars: 0, exclude: [' masterpiece ', ''] }), { terms: 5, descriptionChars: 0, exclude: ['masterpiece'] })
  assertThrows(() => digestOptionsOf({ terms: 101 }), ResearchInputError, 'terms is a whole number from 0 to 100')
  assertThrows(() => digestOptionsOf({ descriptionChars: 1.5 }), ResearchInputError, 'descriptionChars')
  assertThrows(() => digestOptionsOf({ exclude: Array(201).fill('x') }), ResearchInputError, 'at most 200 terms')
})

test('checkedResearchRequest: 1 to 50 models, each a source and an id; digest options checked too', () => {
  assertEquals(checkedResearchRequest({ models: [{ source: 'hf', id: ' org/repo ' }], terms: 3, refresh: true }), {
    terms: 3, models: [{ source: 'hf', id: 'org/repo' }], refresh: true,
  })
  assertThrows(() => checkedResearchRequest({ models: [] }), ResearchInputError, '1 to 50 models')
  assertThrows(() => checkedResearchRequest({ models: Array(51).fill({ source: 'hf', id: 'a/b' }) }), ResearchInputError, '1 to 50 models')
  assertThrows(() => checkedResearchRequest({ models: [{ source: 'x', id: '1' }] }), ResearchInputError, 'models[0].source')
  assertThrows(() => checkedResearchRequest({ models: [{ source: 'hf' }] }), ResearchInputError, 'models[0].id is required')
  assertThrows(() => checkedResearchRequest({ models: [{ source: 'hf', id: 'a/b' }], terms: -1 }), ResearchInputError, 'terms')
  assertThrows(() => checkedResearchRequest({ models: [{ source: 'hf', id: 'a/b' }], refresh: 'yes' }), ResearchInputError, 'refresh')
})

test('notes and digest parameters: lists repeat their key, unknown values refused', () => {
  assertEquals(notesQueryFromParams(new URLSearchParams('q=brush&verdict=promising&verdict=recommended&family=sdxl&kind=lora&kind=checkpoint&limit=10&offset=20')), {
    q: 'brush', verdict: ['promising', 'recommended'], family: ['sdxl'], kind: ['lora', 'checkpoint'], limit: 10, offset: 20,
  })
  assertEquals(notesQueryFromParams(new URLSearchParams('source=hf&model=org/repo&author=scout&family=flux1&lineage=false')), {
    source: 'hf', model: 'org/repo', author: 'scout', family: ['flux1'], lineage: false,
  })
  assertThrows(() => notesQueryFromParams(new URLSearchParams('lineage=no')), ResearchInputError, 'lineage is true or false')
  assertThrows(() => notesQueryFromParams(new URLSearchParams('verdict=maybe')), ResearchInputError, 'verdict is')
  assertThrows(() => notesQueryFromParams(new URLSearchParams('kind=engine')), ResearchInputError, 'Unknown kind')
  assertThrows(() => notesQueryFromParams(new URLSearchParams('source=web')), ResearchInputError, 'Unknown source')
  assertThrows(() => notesQueryFromParams(new URLSearchParams('limit=0')), ResearchInputError, 'limit is from 1 to 200')
  assertEquals(digestParamsFromParams(new URLSearchParams('terms=8&exclude=masterpiece&exclude=score_9')), { terms: 8, exclude: ['masterpiece', 'score_9'] })
  assertThrows(() => digestParamsFromParams(new URLSearchParams('terms=-2')), ResearchInputError, 'terms must be a number')
})
