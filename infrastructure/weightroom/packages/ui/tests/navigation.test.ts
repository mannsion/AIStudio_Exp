import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { decideRoute, type RouteCodec } from '../src/lib/navigation.ts'
import { readPersistentState, writePersistentState } from '../src/lib/persistent-state.ts'

type Selected = { source: string; id: string } | undefined

const codec: RouteCodec<Selected> = {
  format: (value) => value ? `${value.source}/${value.id}` : '',
  parse: (route) => {
    const [source, ...id] = route.split('/').filter(Boolean)
    return source && id.length ? { source, id: id.join('/') } : undefined
  },
}

const model = { source: 'hf', id: 'Comfy-Org/Qwen-Image-2.1' }

test('routes: an entry the app wrote says what to show, even the bare root (Back from a detail shows the results)', () => {
  assertEquals(decideRoute({ route: 'hf/Comfy-Org/Qwen-Image-2.1', canonical: true }, undefined, codec), { value: model, remember: true })
  assertEquals(decideRoute({ route: '', canonical: true }, model, codec), { value: undefined, remember: true })
  assertEquals(decideRoute({ route: 'hf/Comfy-Org/Qwen-Image-2.1', canonical: false }, model, codec), { value: model, remember: false }, 'a deep link is honoured as it is')
})

test('routes: a bare section from outside (host page switch, sidebar, fresh load) shows the view as it was left', () => {
  assertEquals(decideRoute({ route: '', canonical: false }, model, codec), { value: model, remember: false, canonicalize: 'hf/Comfy-Org/Qwen-Image-2.1' })
  assertEquals(decideRoute({ route: '', canonical: false }, undefined, codec), { value: undefined, remember: false, canonicalize: '' })
  assertEquals(decideRoute(null, model, codec), { value: model, remember: false }, 'no host location: just remembered')
})

test('back to results never touches the search: open → Back restores the remembered search, filters and pages untouched', () => {
  const store = new Map<string, string>()
  const prev = (globalThis as { localStorage?: Storage }).localStorage
  ;(globalThis as { localStorage?: Partial<Storage> }).localStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => { store.set(k, v) },
    removeItem: (k: string) => { store.delete(k) },
  }
  const keys = ['browse.query', 'browse.kind', 'browse.nsfw', 'browse.selected']
  try {
    writePersistentState('browse.query', 'anime')
    writePersistentState('browse.kind', 'lora')
    writePersistentState('browse.nsfw', true)
    // open a model (pushes `#/browse/hf/…`), then Back pops to the results entry the app wrote
    const opened = decideRoute({ route: codec.format(model), canonical: true }, undefined, codec)
    writePersistentState('browse.selected', opened.value)
    const back = decideRoute({ route: '', canonical: true }, readPersistentState<Selected>('browse.selected', undefined), codec)
    assertEquals(back.value, undefined)
    writePersistentState('browse.selected', back.value)
    // leaving for another section and returning (a bare `#/browse`) shows the results, not a reset
    assertEquals(decideRoute({ route: '', canonical: false }, readPersistentState<Selected>('browse.selected', undefined), codec).value, undefined)
    assertEquals(
      [readPersistentState('browse.query', ''), readPersistentState('browse.kind', undefined), readPersistentState('browse.nsfw', false)],
      ['anime', 'lora', true],
    )
  } finally {
    for (const key of keys) writePersistentState(key, undefined)
    if (prev === undefined) delete (globalThis as { localStorage?: Storage }).localStorage
    else (globalThis as { localStorage?: Storage }).localStorage = prev
  }
})
