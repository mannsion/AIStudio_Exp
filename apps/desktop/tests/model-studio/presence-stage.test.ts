import { test } from 'bun:test'
import { diffForge, type ForgeBeat, type ForgeStaged } from '../../src/plugins/model-studio/client/bit/diff.ts'
import { QUESTIONS, questionFor, topicOf } from '../../src/plugins/model-studio/client/bit/lock.ts'
import { Stage } from '../../src/components/bit/stage.ts'
import type { Probe } from '../../src/components/bit/guard.ts'
import type { ForgeRenderSummary, RackLora } from '../../src/plugins/model-studio/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const same = (a: unknown, b: unknown, message = 'Values differ') => assert(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`)

const lora = (sha: string, over: Partial<RackLora> = {}): RackLora => ({ lora: `${sha}.safetensors`, sha256: sha, name: sha.toUpperCase(), strength: 1, muted: false, blocks: null, components: null, ...over })
const render = (id: string, over: Partial<ForgeRenderSummary> = {}): ForgeRenderSummary =>
  ({ id, label: id, status: 'queued', image: null, tags: [], createdAt: 1, concept: null, traced: false, features: 0, loras: [], ...over })
const done = (id: string, over: Partial<ForgeRenderSummary> = {}) => render(id, { status: 'complete', image: { width: 8, height: 8 }, ...over })
const state = (over: Partial<ForgeStaged> = {}): ForgeStaged => ({ rack: [], mode: 'explore', renders: [], best: null, drafts: [], ...over })
const kinds = (beats: ForgeBeat[]) => beats.map((beat) => beat.kind)

function stage(initial: ForgeStaged, clock = { at: 0 }, options = { maxLagMs: 4000, queueMax: 12 }) {
  return { stage: new Stage(initial, diffForge, () => options, () => clock.at), clock, options }
}

test('rack: an added LoRA lands at its drop, a removed one at its toss', () => {
  const a = state({ rack: [lora('a')] })
  const added = diffForge(a, state({ rack: [lora('a'), lora('b', { strength: 0.8 })] }))
  same(kinds(added), ['lora-added'])
  assert(added[0].id === 'rack+:b')
  same(added[0].commit(a).rack.map((item) => item.sha256), ['a', 'b'])
  const removed = diffForge(a, state())
  same(kinds(removed), ['lora-removed'])
  same(removed[0].commit(a).rack, [])
})

test('rack: strength lands in increments from old to new; mute, blocks and reorder have their own beats', () => {
  const a = state({ rack: [lora('a'), lora('b')] })
  const beats = diffForge(a, state({ rack: [lora('a', { strength: 0.5 }), lora('b')] }))
  same(kinds(beats), ['strength-changed'])
  const half = beats[0].commit(a, 0.5)
  assert(half.rack[0].strength === 0.75, 'halfway')
  assert(beats[0].commit(half, 1).rack[0].strength === 0.5, 'final')
  const muted = diffForge(a, state({ rack: [lora('a', { muted: true }), lora('b', { blocks: Array.from({ length: 32 }, () => 2) })] }))
  same(kinds(muted), ['lora-muted', 'lora-blocks'])
  const reorder = diffForge(a, state({ rack: [lora('b'), lora('a')] }))
  same(kinds(reorder), ['sync'])
  same(reorder[0].commit(a).rack.map((item) => item.sha256), ['b', 'a'])
})

test('renders: queued, finished and scored are three beats; a render already scored when first seen still plays all three', () => {
  const queued = diffForge(state(), state({ renders: [render('r1')] }))
  same(kinds(queued), ['render-queued'])
  const shown = queued[0].commit(state())
  assert(shown.renders[0].status === 'queued' && shown.renders[0].image === null)
  const later = diffForge(shown, state({ renders: [done('r1')] }))
  same(kinds(later), ['render-finished'])
  const withPicture = later[0].commit(shown)
  assert(withPicture.renders[0].status === 'complete' && withPicture.renders[0].concept === null)
  const scored = diffForge(withPicture, state({ renders: [done('r1', { concept: 7.5 })] }))
  same(kinds(scored), ['render-scored'])
  assert(scored[0].commit(withPicture).renders[0].concept === 7.5)
  const all = diffForge(state(), state({ renders: [done('r2', { concept: 9 })] }))
  same(kinds(all), ['render-queued', 'render-finished', 'render-scored'])
  assert(all[0].commit(state()).renders[0].concept === null, 'the tile appears without its picture or score')
  const failed = diffForge(shown, state({ renders: [render('r1', { status: 'failed', error: 'boom' })] }))
  same(kinds(failed), ['render-failed'])
})

test('best, mode and drafts have their beats', () => {
  const a = state({ renders: [done('r1', { concept: 8 })] })
  const best = diffForge(a, state({ renders: a.renders, best: 'r1', mode: 'trace', drafts: ['d1'] }))
  same(kinds(best), ['mode-changed', 'best-changed', 'draft-added'])
  assert(best[1].commit(a).best === 'r1')
  const gone = diffForge(state({ renders: a.renders }), state())
  same(kinds(gone), ['sync'], 'a deletion just commits')
})

test('forge stage: an update with beats pending re-diffs against shown plus pending, losing and repeating nothing', () => {
  const { stage: s } = stage(state())
  s.update(state({ rack: [lora('a')] }), 'agent')
  s.update(state({ rack: [lora('a'), lora('b')] }), 'agent')
  same(s.pending.map((beat) => beat.id), ['rack+:a', 'rack+:b'], 'one beat per LoRA, no duplicate')
  s.update(state({ rack: [lora('b')] }), 'agent')
  same(s.pending.map((beat) => beat.id), ['rack+:a', 'rack+:b', 'rack-:a'], 'the removal comes after the add that is still pending')
  for (const beat of [...s.pending]) s.commit(beat)
  same(s.shown.rack.map((item) => item.sha256), ['b'])
  assert(s.shown.rack === s.target.rack || JSON.stringify(s.shown) === JSON.stringify(s.target), 'ends on the live state')
  // the same live state again changes nothing
  s.update(state({ rack: [lora('b')] }), 'agent')
  assert(s.pending.length === 0)
})

test('forge stage: a strength change commits in steps while pending, and a flush shows the live value', () => {
  const { stage: s } = stage(state({ rack: [lora('a')] }))
  s.update(state({ rack: [lora('a', { strength: 2 })] }), 'agent')
  const beat = s.pending[0]
  s.commit(beat, 0.2)
  assert(s.shown.rack[0].strength > 1 && s.shown.rack[0].strength < 2 && s.pending.length === 1)
  s.commit(beat, 0.6)
  assert(s.pending.length === 1)
  s.commit(beat, 1)
  assert(s.shown.rack[0].strength === 2 && s.pending.length === 0)
  s.update(state({ rack: [lora('a', { strength: 0.5 })] }), 'agent')
  s.flush()
  assert(s.shown.rack[0].strength === 0.5 && s.pending.length === 0)
})

test('forge stage: a deletion and a reorder land as soon as the mode press before them did', () => {
  const { stage: s } = stage(state({ renders: [done('r1')], rack: [lora('a'), lora('b')] }))
  s.update(state({ renders: [], rack: [lora('b'), lora('a')], mode: 'trace' }), 'agent')
  // the reorder and the deletion wait behind the mode press only if it is first; the order beat is a sync one at the head
  const first = s.pending.find((beat) => beat.kind === 'mode-changed')!
  s.commit(first)
  assert(s.pending.length === 0 && s.shown.renders.length === 0 && s.shown.rack[0].sha256 === 'b')
})

test('lock: the question follows what was touched and what Bit is doing', () => {
  const probe = (forge: string | null, button: { label?: string; text?: string } | null = null, aria?: string): Probe => {
    const self: Probe = {
      closest: (selector: string) => {
        if (selector === '[data-forge]') return forge ? { closest: () => null, getAttribute: () => forge, textContent: null } : null
        if (selector === 'button[aria-label^="Delete"]') return aria?.startsWith('Delete') ? self : null
        if (selector === 'button') return button ? { closest: () => null, getAttribute: () => button.label ?? null, textContent: button.text ?? null } : null
        return null
      },
      getAttribute: () => null, textContent: null,
    }
    return self
  }
  assert(topicOf(probe('rack:abc:strength')) === 'rack')
  assert(topicOf(probe('shelf:abc')) === 'shelf')
  assert(topicOf(probe('setup')) === 'concept' && topicOf(probe('concept')) === 'concept')
  assert(topicOf(probe('run')) === 'run')
  assert(topicOf(probe('render:r1')) === 'render')
  assert(topicOf(probe('render:r1', null, 'Delete r1')) === 'delete')
  assert(topicOf(probe(null, { text: 'Trace this render' })) === 'job')
  assert(topicOf(probe(null)) === 'fallback' && topicOf(null) === 'fallback')
  assert(topicOf(null, 'r') === 'run' && topicOf(null, 'T') === 'job' && topicOf(null, 'ArrowUp') === 'rack' && topicOf(null, 'q') === 'fallback')
  assert(questionFor('rack', true) !== questionFor('rack', false))
  // what a change would spoil is said only while a search runs; the rest is the same either way
  for (const topic of ['rack', 'shelf', 'concept', 'delete'] as const) assert(questionFor(topic, true) === QUESTIONS.search[topic] && questionFor(topic, false) === QUESTIONS.ask[topic])
  assert(questionFor('fallback', false) === QUESTIONS.ask.fallback && questionFor('run', true) === QUESTIONS.ask.run)
  assert(questionFor('anything else', false) === QUESTIONS.ask.fallback, 'an unknown topic gets the general question')
})
