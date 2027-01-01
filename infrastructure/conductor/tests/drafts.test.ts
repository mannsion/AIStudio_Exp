import { test } from 'bun:test'
import { draftScanner } from '../server/agents/drafts.ts'

function assertEquals(actual: unknown, expected: unknown) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`)
}

const call = JSON.stringify({
  logline: 'Mara comes home.',
  entities: [{ name: 'Mara', kind: 'character', age: 32, appearances: [{ label: 'Fleece' }] }, { name: 'Hall', kind: 'place' }],
  scenes: [
    { title: 'The door', present: ['Mara'], shots: [{ seconds: 6, events: [{ subject: 'Mara', verb: 'enter', text: 'Mara comes in out of the rain.' }] }, { seconds: 4, events: [] }] },
    { title: 'The chair', shots: [{ seconds: 8, camera: { angle: 'front' }, events: [{ speaker: 'Mara', say: 'I\'m \"fine\".\nReally.' }] }] },
  ],
})

test('a streaming tool call is counted by list path, in any pieces', () => {
  for (const size of [1, 3, 17, call.length]) {
    const scanner = draftScanner('write_script')
    for (let at = 0; at < call.length; at += size) scanner.push(call.slice(at, at + size))
    const draft = scanner.view()
    assertEquals(draft.characters, call.length)
    assertEquals(draft.items, { entities: 2, 'entities[].appearances': 1, scenes: 2, 'scenes[].present': 1, 'scenes[].shots': 3, 'scenes[].shots[].events': 2 })
    assertEquals(draft.last, { key: 'say', text: 'I\'m "fine". Really.' })
    assertEquals(draft.done, false)
  }
})

test('a draft counts only what has come so far and finishes when the call is whole', () => {
  const scanner = draftScanner('')
  const half = call.slice(0, call.indexOf('The chair'))
  scanner.push(half)
  assertEquals(scanner.view().items.scenes, 2)
  assertEquals(scanner.view().items['scenes[].shots'], 2)
  scanner.rename('write_script')
  scanner.finish()
  assertEquals(scanner.view().name, 'write_script')
  assertEquals(scanner.view().done, true)
})
