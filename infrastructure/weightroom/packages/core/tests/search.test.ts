import { test } from 'bun:test'
import { assert, assertEquals, assertThrows } from '@weightroom/core/test-assert'
import {
  catalogQueryFromParams, civitaiTypeEntries, cursorOfMarker, fallbackVocabulary, groupCivitaiBaseModels, hfLibraryEntries, pageMarker, SEARCH_QUERY_FIELDS,
  SearchQueryError, searchQueryFor, searchQueryFromParams,
} from '../mod.ts'
import type { SearchQuery } from '../mod.ts'

/** How the client sends a query: every value as a string, lists repeating their key (`toSearchParams`). */
function toParams(query: SearchQuery): URLSearchParams {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (Array.isArray(value)) for (const item of value) params.append(key, String(item))
    else if (value !== undefined) params.append(key, String(value))
  }
  return params
}

test('search queries round-trip through URL parameters, per source', () => {
  const civitai: SearchQuery = {
    source: 'civitai', q: 'ink', types: ['LORA', 'LoCon'], baseModels: ['Illustrious', 'SDXL 1.0'], sort: 'Most Downloaded', period: 'Week',
    checkpointType: 'Merge', username: 'someone', tag: 'style', nsfw: true, cursor: '1|2|3', limit: 24,
  }
  const hf: SearchQuery = {
    source: 'hf', q: 'flash', author: 'unsloth', task: 'image-text-to-text', library: 'gguf', baseModel: 'Qwen/Qwen3.8-Flash-Next',
    relation: 'quantized', parameters: 'gt120b', license: 'apache-2.0', tags: ['moe', 'vision'], sort: 'downloads', nsfw: false, limit: 24,
  }
  assertEquals(searchQueryFromParams(toParams(civitai)), civitai)
  assertEquals(searchQueryFromParams(toParams(hf)), hf)
})

test('every query field has a URL shape (a new field cannot be forgotten)', () => {
  assertEquals(SEARCH_QUERY_FIELDS.civitai.types, 'list')
  assertEquals(SEARCH_QUERY_FIELDS.hf.tags, 'list')
  assertEquals(SEARCH_QUERY_FIELDS.hf.nsfw, 'boolean')
})

test('searchQueryFromParams: another source\'s parameters are ignored; an unknown source is an error', () => {
  assertEquals(searchQueryFromParams(new URLSearchParams('source=hf&types=LORA&task=text-to-image&limit=x')), { source: 'hf', task: 'text-to-image' })
  assertEquals(searchQueryFromParams(new URLSearchParams('q=ink')), { source: 'civitai', q: 'ink' })
  assertThrows(() => searchQueryFromParams(new URLSearchParams('source=github')), SearchQueryError)
})

test('groupCivitaiBaseModels: base models follow the family tree, lineages carry their descendants, unknown labels last', () => {
  const groups = groupCivitaiBaseModels(['Illustrious', 'SDXL 1.0', 'Pony', 'NoobAI', 'Flux.1 D', 'Flux.1 S', 'Brand New 9', 'SDXL Lightning'])
  const by = (family: string | null) => groups.find((group) => group.family === family)!
  assertEquals(by('sdxl').baseModels, ['SDXL 1.0', 'SDXL Lightning'])
  assertEquals(new Set(by('sdxl').lineage), new Set(['SDXL 1.0', 'SDXL Lightning', 'Illustrious', 'NoobAI', 'Pony']))
  assertEquals(by('illustrious').depth, 1)
  assertEquals(by('noobai').depth, 2)
  assertEquals(by('illustrious').lineage, ['Illustrious', 'NoobAI'])
  // Flux.1 itself has no Civitai label but heads the lineage of the ones that do
  assertEquals(by('flux1').baseModels, [])
  assertEquals(by('flux1').lineage, ['Flux.1 D', 'Flux.1 S'])
  assertEquals(groups.at(-1), { family: null, label: 'Other base models', depth: 0, baseModels: ['Brand New 9'], lineage: ['Brand New 9'] })
  // families with nothing on offer are left out; a parent comes before its children
  assertEquals(groups.some((group) => group.family === 'qwen-image'), false)
  assert(groups.findIndex((group) => group.family === 'sdxl') < groups.findIndex((group) => group.family === 'illustrious'))
})

test('civitaiTypeEntries: known types get labels and groups, new ones are kept under Other', () => {
  const entries = civitaiTypeEntries(['LORA', 'Checkpoint', 'Splat'])
  assertEquals(entries.map((entry) => entry.id), ['Checkpoint', 'LORA', 'Splat'])
  assertEquals(entries[1], { id: 'LORA', label: 'LoRA', group: 'Adapters' })
  assertEquals(entries[2].group, 'Other')
})

test('hfLibraryEntries: the libraries weightroom targets use come first, the Hub\'s others after', () => {
  const entries = hfLibraryEntries([{ id: 'pytorch', label: 'PyTorch' }, { id: 'gguf', label: 'GGUF' }])
  assertEquals(entries[0].id, 'diffusers')
  assertEquals(entries.filter((entry) => entry.id === 'gguf').length, 1)
  assertEquals(entries.at(-1), { id: 'pytorch', label: 'PyTorch', group: 'More' })
})

test('fallbackVocabulary: each source has a usable list without the network', () => {
  const civitai = fallbackVocabulary('civitai')
  const hf = fallbackVocabulary('hf')
  assert(civitai.source === 'civitai' && civitai.baseModels.includes('Illustrious') && civitai.types.includes('LORA'))
  assert(hf.source === 'hf' && hf.tasks.some((task) => task.id === 'text-to-image') && hf.libraries.some((library) => library.id === 'gguf'))
})

test('searchQueryFor: weightroom kinds and families in each source\'s words', () => {
  const civitai = searchQueryFor('civitai', { q: 'ink', kind: 'lora', family: 'illustrious' })
  assert(civitai.source === 'civitai')
  assertEquals(civitai.types, ['LORA', 'LoCon', 'DoRA'])
  assertEquals(civitai.baseModels, ['Illustrious', 'NoobAI'])
  assertEquals(searchQueryFor('hf', { family: 'wan2.2' }), { source: 'hf', q: undefined, nsfw: undefined, limit: undefined, tags: ['wan2.2'] })
})

test('catalogQueryFromParams: lists repeat their key; unknown sources, kinds, sorts, content and lineage values are refused', () => {
  assertEquals(catalogQueryFromParams(new URLSearchParams('q=ink&family=illustrious&family=pony&lineage=false&kind=lora&tags=style&content=sfw&sort=rating&seenWithinHours=12&limit=20&offset=40')), {
    q: 'ink', family: ['illustrious', 'pony'], lineage: false, kind: ['lora'], tags: ['style'], content: 'sfw', sort: 'rating', seenWithinHours: 12, limit: 20, offset: 40,
  })
  for (const [params, message] of [
    ['source=web', 'Unknown source'], ['kind=engine', 'Unknown kind'], ['sort=random', 'sort is'], ['content=adult', 'content is'], ['lineage=1', 'lineage is true or false'],
    ['limit=-1', 'limit must be a number'],
  ]) assertThrows(() => catalogQueryFromParams(new URLSearchParams(params)), SearchQueryError, message)
})

test('page markers: a marker continues only the search that made it; another search starts over', () => {
  const words: SearchQuery = { source: 'civitai', q: 'anime', types: ['LORA'], baseModels: ['Qwen 2.1'] }
  const marker = pageMarker(words, '24')
  assertEquals(cursorOfMarker(words, marker), '24')
  // another page size is the same search; a cursor containing colons survives
  assertEquals(cursorOfMarker({ ...words, limit: 48 }, pageMarker(words, '1|2:3|4')), '1|2:3|4')
  // other words, another sort or another source: not this search's marker
  assertEquals(cursorOfMarker({ ...words, q: 'pixel art' }, marker), null)
  assertEquals(cursorOfMarker({ ...words, sort: 'Newest' }, marker), null)
  assertEquals(cursorOfMarker({ source: 'hf', q: 'anime' }, marker), null)
  // a bare source cursor (none of ours) is never passed on
  assertEquals(cursorOfMarker(words, '24'), null)
})

test('searchQueryFromParams: ModelScope queries parse task, library, license, sort, and cursor', () => {
  assertEquals(
    searchQueryFromParams(new URLSearchParams('source=modelscope&q=ming&task=text-to-image-synthesis&library=diffusers&license=MIT&sort=StarsCount&limit=15')),
    { source: 'modelscope', q: 'ming', task: 'text-to-image-synthesis', library: 'diffusers', license: 'MIT', sort: 'StarsCount', limit: 15 },
  )
})
