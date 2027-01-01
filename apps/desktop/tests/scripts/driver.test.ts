import { test } from 'bun:test'
import { createScriptsDriver, BIT_TRIES, CLOSING_SENDER, SENDER, type ScriptsDriverDeps } from '../../src/plugins/video/scripts/server/driver.ts'
import { deriveScript } from '../../src/plugins/video/scripts/domain/derive.ts'
import { newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import type { ScriptsChange, ScriptsItem, ScriptsSession, ScriptsView } from '../../src/plugins/video/scripts/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

let counter = 0
const nextId = () => `id${++counter}`

const item = (id: string, over: Partial<ScriptsItem>): ScriptsItem => ({
  id, kind: 'drawing', state: 'ready', label: id, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null },
  recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...over,
})

/** June in the diner, one shot where she says a word, every drawing made, and a drive over the whole script. */
function drawnStory(): { session: ScriptsSession; items: ScriptsItem[] } {
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A woman in her thirties.' }, nextId)
  const diner = newEntity({ id: 'diner', kind: 'place', name: 'Diner', now: 1, card: 'A narrow diner.' }, nextId)
  const items: ScriptsItem[] = []
  for (const entity of [june, diner]) {
    for (const drawing of entity.appearances[0]!.drawings) {
      drawing.item = `d-${drawing.id}`
      items.push(item(drawing.item, { for: { entity: entity.id, appearance: entity.appearances[0]!.id, drawing: drawing.id, view: drawing.view, shot: null, role: null } }))
    }
  }
  const session: ScriptsSession = {
    ...newSession({ id: 's', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' }),
    story: { logline: '', premise: '', style: '', medium: 'realistic photograph' },
    entities: [june, diner], scenes: [newScene({ id: 'sc1', title: 'Night shift', now: 1, place: 'diner', present: ['june'] })],
    shots: [{ ...newShot({ id: 'sh1', scene: 'sc1', now: 1 }), model: 'references', seconds: 4, events: [{ kind: 'line', id: 'e1', speaker: 'june', text: 'Evening.', how: 'quietly' }] }],
    drive: { goal: 'make it', until: 'takes', scenes: null, startedAt: 0, halted: null },
  }
  return { session, items }
}

/** A fake service, jobs and Bit around one script: renders and films are tracked work the test finishes with `finish`. */
function harness(start: { session: ScriptsSession; items: ScriptsItem[] }, bit: (state: { session: ScriptsSession }) => void = () => {}) {
  const state = { session: start.session, items: [...start.items] }
  const calls: string[] = []
  const senders: string[] = []
  const running = new Map<string, () => void>()
  const done = new Map<string, Promise<void>>()
  const track = (id: string) => { done.set(id, new Promise<void>((resolve) => running.set(id, resolve))) }
  let ended: () => void = () => {}
  const end = new Promise<void>((resolve) => { ended = resolve })
  const change = (next: ScriptsChange) => {
    calls.push(next.type)
    if (next.type === 'drive.clear') { state.session = { ...state.session, drive: null }; ended() }
    if (next.type === 'drive.halt' && state.session.drive) { state.session = { ...state.session, drive: { ...state.session.drive, halted: next.reason } }; ended() }
  }
  const deps: ScriptsDriverDeps = {
    service: {
      view: async () => ({ session: state.session, items: state.items, jobs: [], presets: [], adultContent: false }) as ScriptsView,
      change: async (_id, next) => { change(next); return state.session },
      draw: async () => { calls.push('draw'); return item('x', {}) },
      dressLook: async () => { calls.push('look'); return item('x', {}) },
      note: async (_id, text) => { calls.push(`note: ${text}`) },
      composeFrame: async () => { calls.push('frame'); return item('x', {}) },
      render: async (_id, input) => {
        calls.push(`render ${input.shots.join()}`)
        const take = item(`t${state.items.length}`, { kind: 'take', state: 'running', key: deriveScript(state.session, state.items).get(input.shots[0]!)!.key, for: { entity: null, appearance: null, drawing: null, view: null, shot: input.shots[0]!, role: null } })
        state.items.push(take)
        track(take.id)
        return [take]
      },
      stitch: async () => {
        calls.push('stitch')
        const takes = state.session.shots.map((shot) => ({ shot: shot.id, item: shot.chosenTake!, rev: 1 }))
        const film = item('film', { kind: 'film', state: 'running', recipe: { kind: 'film', takes, skipped: [], within: 'cut', between: 'dissolve', overlapFrames: 12 } })
        state.items.push(film)
        track(film.id)
        return film
      },
    },
    jobs: { running: (id) => running.has(id), whenDone: (id) => done.get(id) ?? Promise.resolve() },
    store: { updateItem: async () => item('x', {}) },
    agent: {
      busy: async () => false,
      ask: async (_id, text, _signal, from) => { calls.push(`bit: ${text.slice(0, 60)}`); senders.push(from ?? ''); bit(state); return { status: 'done', reply: 'Done.' } },
    },
    now: () => 10_000,
    sleep: async () => { await new Promise((resolve) => setTimeout(resolve, 0)) },
  }
  /** Finishes a tracked piece of work: ready, and a take becomes its shot's take. */
  const finish = (id: string) => {
    state.items = state.items.map((one) => one.id === id ? { ...one, state: 'ready' } : one)
    const made = state.items.find((one) => one.id === id)!
    if (made.kind === 'take') state.session = { ...state.session, shots: state.session.shots.map((shot) => shot.id === made.for.shot ? { ...shot, chosenTake: id } : shot) }
    running.delete(id)
  }
  return { state, calls, senders, deps, finish, running, end, settle: (id: string) => { const resolve = running.get(id); finish(id); resolve?.() } }
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 5))

test('the driver renders the take, waits for it on its completion, stitches the film and ends the drive, with no turn of Bit\'s', async () => {
  const run = harness(drawnStory())
  const driver = createScriptsDriver(run.deps)
  driver.start('s')
  await tick()
  assert(run.calls.join() === 'render sh1', run.calls.join())
  const take = run.state.items.find((one) => one.kind === 'take')!
  await tick()
  assert(run.calls.length === 1, 'nothing more while the take renders: ' + run.calls.join())
  run.settle(take.id)
  await tick()
  assert(run.calls.join() === 'render sh1,stitch', run.calls.join())
  run.settle('film')
  await run.end
  await tick()
  assert(run.calls.slice(0, 3).join() === 'render sh1,stitch,drive.clear' && !driver.driving('s'), run.calls.join())
  assert(run.calls.length === 4 && run.calls[3]!.startsWith('bit: The drive ("make it") is finished'), 'Bit gets one closing turn: ' + run.calls.join(' | '))
})

test('stop ends the drive at once: nothing more is made after the work it waits for ends', async () => {
  const run = harness(drawnStory())
  const driver = createScriptsDriver(run.deps)
  driver.start('s')
  await tick()
  driver.stop('s')
  run.settle(run.state.items.find((one) => one.kind === 'take')!.id)
  await tick()
  assert(run.calls.join() === 'render sh1' && !driver.driving('s'), run.calls.join())
})

test('a step of Bit\'s is sent to him; a step he leaves undone is asked again, then the drive halts', async () => {
  const empty = drawnStory()
  const run = harness({ session: { ...empty.session, scenes: [], shots: [] }, items: [] })
  createScriptsDriver(run.deps).start('s')
  await run.end
  await tick()
  const asked = run.calls.filter((call) => call.startsWith('bit:'))
  assert(asked.length === BIT_TRIES + 1 && asked[0]!.includes('plan the story') && asked[BIT_TRIES]!.includes('stopped'), run.calls.join(' | '))
  assert(run.state.session.drive?.halted?.includes('plan the story'), String(run.state.session.drive?.halted))
})

test('once Bit writes the step the drive goes on to the next one', async () => {
  const empty = drawnStory()
  const run = harness({ session: { ...empty.session, scenes: [], shots: [] }, items: [] }, (state) => {
    if (!state.session.memory) state.session = { ...state.session, memory: { plan: [{ id: 'p', text: 'The World', done: false }], notes: [], outline: [{ id: 'o', title: 'Night shift', what: 'June waits.' }] } }
  })
  createScriptsDriver(run.deps).start('s')
  await run.end
  const asked = run.calls.filter((call) => call.startsWith('bit:'))
  assert(asked[0]!.includes('plan the story') && asked[1]!.includes('add scene 1 of 1'), asked.join(' | '))
})

test('every request the drive sends Bit carries a sender id the chat can show: make-it for steps, drive for the closing turn', async () => {
  const empty = drawnStory()
  const run = harness({ session: { ...empty.session, scenes: [], shots: [] }, items: [] })
  createScriptsDriver(run.deps).start('s')
  await run.end
  await tick()
  assert(run.senders.length === BIT_TRIES + 1 && run.senders.every((one) => /^[a-z][a-z0-9-]{0,63}$/.test(one)), JSON.stringify(run.senders))
  assert(run.senders.slice(0, BIT_TRIES).every((one) => one === SENDER) && run.senders.at(-1) === CLOSING_SENDER, JSON.stringify(run.senders))
})

test('a take the user stops while the drive renders it halts the drive with the reason: no new render, and Bit says nothing', async () => {
  const run = harness(drawnStory())
  createScriptsDriver(run.deps).start('s')
  await tick()
  assert(run.calls.join() === 'render sh1', run.calls.join())
  const take = run.state.items.find((one) => one.kind === 'take')!
  // the user's cancel: the jobs end the item cancelled
  run.state.items = run.state.items.map((one) => one.id === take.id ? { ...one, state: 'cancelled', updatedAt: 20_000 } : one)
  run.running.get(take.id)?.()
  run.running.delete(take.id)
  await run.end
  await tick()
  assert(run.state.session.drive?.halted === 'You stopped shot 1\'s take.', String(run.state.session.drive?.halted))
  assert(!run.calls.some((call) => call.startsWith('render') && call !== 'render sh1') && run.calls.filter((call) => call.startsWith('render')).length === 1, run.calls.join(' | '))
  assert(!run.calls.some((call) => call.startsWith('bit:')), 'no closing turn after a stop: ' + run.calls.join(' | '))
})

test('a take left over from a restart is rendered again, as before', async () => {
  const start = drawnStory()
  const key = deriveScript(start.session, start.items).get('sh1')!.key
  const lost = item('lost', { kind: 'take', state: 'failed', error: 'Interrupted: nothing is making it.', key, createdAt: 5, updatedAt: 6, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: null } })
  const run = harness({ session: start.session, items: [...start.items, lost] })
  const driver = createScriptsDriver(run.deps)
  driver.start('s')
  await tick()
  assert(run.calls.join() === 'render sh1', run.calls.join())
  driver.stop('s')
})

test('a turn of Bit\'s that was stopped ends the drive quietly: cleared, a journal line, no halt and no closing turn', async () => {
  const empty = drawnStory()
  const run = harness({ session: { ...empty.session, scenes: [], shots: [] }, items: [] })
  run.deps.agent.ask = async (_id, text) => { run.calls.push(`bit: ${text.slice(0, 60)}`); return { status: 'stopped', reply: null } }
  createScriptsDriver(run.deps).start('s')
  await run.end
  await tick()
  assert(run.state.session.drive === null, 'the drive is cleared')
  assert(run.calls.filter((call) => call.startsWith('bit:')).length === 1, 'asked once, never again: ' + run.calls.join(' | '))
  assert(!run.calls.includes('drive.halt') && run.calls.some((call) => call.startsWith('note: Bit\'s turn was stopped')), run.calls.join(' | '))
})

test('a turn of Bit\'s that really failed halts the drive, and he gets one closing turn', async () => {
  const empty = drawnStory()
  const run = harness({ session: { ...empty.session, scenes: [], shots: [] }, items: [] })
  let asked = 0
  run.deps.agent.ask = async (_id, text) => { run.calls.push(`bit: ${text.slice(0, 60)}`); return asked++ ? { status: 'done', reply: 'ok' } : { status: 'failed', reply: 'The model is unreachable.' } }
  createScriptsDriver(run.deps).start('s')
  await run.end
  await tick()
  assert(run.state.session.drive?.halted?.includes('The model is unreachable.'), String(run.state.session.drive?.halted))
  assert(run.calls.filter((call) => call.startsWith('bit:')).length === 2 && run.calls.at(-1)!.includes('stopped'), run.calls.join(' | '))
})

test('a drive stopped while it waits on Bit never asks him for a closing turn', async () => {
  const empty = drawnStory()
  const run = harness({ session: { ...empty.session, scenes: [], shots: [] }, items: [] })
  const driver = createScriptsDriver(run.deps)
  let release: (value: { status: 'done'; reply: string }) => void = () => {}
  run.deps.agent.ask = (_id, text, signal) => {
    run.calls.push(`bit: ${text.slice(0, 60)}`)
    return new Promise((resolve) => { release = resolve; signal.addEventListener('abort', () => resolve({ status: 'failed', reply: 'The drive stopped.' } as never), { once: true }) })
  }
  driver.start('s')
  await tick()
  await new Promise((resolve) => setTimeout(resolve, 20))
  driver.stop('s')
  release({ status: 'done', reply: 'ok' })
  await tick()
  assert(run.calls.filter((call) => call.startsWith('bit:')).length === 1 && !run.calls.includes('drive.halt') && !driver.driving('s'), run.calls.join(' | '))
})

test('the request for more shots is counted on the drive before it is sent', async () => {
  const start = drawnStory()
  const session = { ...start.session, memory: { plan: [], notes: [], asked: { scenes: null, shots: 4, seconds: null, words: '4 shots' } } }
  const run = harness({ session, items: start.items })
  const counted: string[] = []
  const change = run.deps.service.change
  run.deps.service.change = async (id, next, actor) => {
    if (next.type === 'drive.more') { counted.push('more'); run.state.session = { ...run.state.session, drive: { ...run.state.session.drive!, more: (run.state.session.drive!.more ?? 0) + 1 } } }
    return change(id, next, actor)
  }
  const driver = createScriptsDriver(run.deps)
  driver.start('s')
  await new Promise((resolve) => setTimeout(resolve, 40))
  driver.stop('s')
  const asks = run.calls.filter((call) => call.startsWith('bit: ') && call.includes('add shots'))
  assert(counted.length === 2 && asks.length === 2 && run.calls.includes('render sh1') && !run.calls.includes('drive.halt'), run.calls.join(' | '))
})
