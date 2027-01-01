import { test } from 'bun:test'
import type { AppCatalog } from '../../src/lib/catalog/schema.ts'
import type { ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { createScriptsService, type ScriptsDeps } from '../../src/plugins/video/scripts/server/service.ts'
import { TEST_CATALOG } from '../support/settings.ts'
import type { DrawWork } from '../../src/plugins/video/scripts/server/jobs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** An in-memory store and jobs: just the calls the service makes. */
function fakes(catalog: () => Promise<AppCatalog>) {
  const sessions = new Map<string, ScriptsSession>()
  const items = new Map<string, ScriptsItem>()
  const drawn: DrawWork[] = []
  const rendered: string[] = []
  const framed: { base: string | null }[] = []
  let counter = 0
  const store = {
    capture() { return store },
    sessions: async () => [...sessions.values()].map((session) => ({ id: session.id, name: session.name, scenes: session.scenes.length, shots: session.shots.length, poster: null, updatedAt: session.updatedAt })),
    session: async (id: string) => sessions.get(id) ?? null,
    // a script made here has its medium, as Bit sets it before anything is drawn
    create: async (made: ScriptsSession) => { const session = { ...made, story: { ...made.story, medium: 'realistic photograph' } }; sessions.set(session.id, session); return session },
    update: async (id: string, apply: (session: ScriptsSession) => ScriptsSession) => {
      const next = { ...apply(sessions.get(id)!), revision: sessions.get(id)!.revision + 1 }
      sessions.set(id, next)
      return next
    },
    remove: async (id: string) => { sessions.delete(id) },
    items: async () => [...items.values()],
    item: async (_id: string, itemId: string) => items.get(itemId) ?? null,
    createItem: async (_id: string, input: Partial<ScriptsItem> & Pick<ScriptsItem, 'kind' | 'label'>) => {
      const item: ScriptsItem = {
        id: `item-${++counter}`, state: 'queued', rev: 1, error: null, media: null, recipe: null, inputs: [], key: null, createdAt: 0, updatedAt: 0,
        for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null }, ...input,
      }
      items.set(item.id, item)
      return item
    },
    updateItem: async (_id: string, itemId: string, apply: (item: ScriptsItem) => ScriptsItem) => {
      const next = apply(items.get(itemId)!)
      items.set(itemId, next)
      return next
    },
    removeItem: async (_id: string, itemId: string) => { items.delete(itemId) },
    appendJournal: async () => {},
  }
  const jobs = {
    draw: async (_store: unknown, _id: string, work: DrawWork[]) => { drawn.push(...work) },
    render: async (_store: unknown, _id: string, work: { item: string; shot: string }[]) => { rendered.push(...work.map((entry) => entry.shot)) },
    frame: async (_store: unknown, _id: string, work: { base: string | null }[]) => { framed.push(...work) },
    list: () => [], cancel: async () => {}, cancelSession: async () => {},
    running: () => false,
  }
  let ids = 0
  const deps = { store, jobs, catalog, journal: async () => {}, now: () => 1000, id: () => `id-${++ids}` } as unknown as ScriptsDeps
  return { service: createScriptsService(deps), sessions, items, drawn, rendered, framed }
}

const noCatalog = () => Promise.reject(new Error('no catalog'))
const user = { by: 'user' as const, area: 'test' }

test('create makes a script on the fallback image engine when the catalog is missing, and view reads it back with its pool', async () => {
  const { service } = fakes(noCatalog)
  const created = await service.create({ name: '  Diner  ' }, user)
  assert(created.name === 'Diner' && created.settings.imageEngine === 'qwen-image' && created.settings.preset === '')
  const view = await service.view(created.id)
  assert(view && view.session.id === created.id && view.items.length === 0 && view.jobs.length === 0 && view.presets.length === 0)
  assert((await service.view('nope')) === null)
  assert((await service.list()).length === 1)
})

test('create prefers Krea 2 when the catalog has it', async () => {
  const catalog = async () => ({ engines: [{ id: 'krea2' }] }) as unknown as AppCatalog
  const { service } = fakes(catalog)
  assert((await service.create({ name: 'A' }, user)).settings.imageEngine === 'krea2')
})

test('change applies one change and a batch applies all or nothing', async () => {
  const { service, sessions } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  const renamed = await service.change(id, { type: 'rename', name: 'B' }, user)
  assert(renamed.name === 'B')
  const added = await service.changes(id, [
    { type: 'entity.add', entity: { kind: 'character', name: 'June' } },
    { type: 'entity.add', entity: { kind: 'place', name: 'Diner' } },
  ], user)
  assert(added.entities.length === 2)
  let failed = false
  try {
    await service.changes(id, [{ type: 'rename', name: 'C' }, { type: 'entity.add', entity: { kind: 'object', name: 'june' } }], user)
  } catch { failed = true }
  assert(failed, 'a duplicate name is refused')
  assert(sessions.get(id)!.name === 'B' && sessions.get(id)!.entities.length === 2, 'nothing of the failed batch is kept')
})

test('draw generates an unapproved drawing in its slot and queues the picture', async () => {
  const { service, sessions, items, drawn } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  const saved = await service.change(id, { type: 'entity.add', entity: { kind: 'character', name: 'June', card: 'a tall woman' } }, user)
  const june = saved.entities[0]!
  const item = await service.draw(id, { entity: june.id, appearance: june.appearances[0]!.id, view: 'front', side: null }, user)
  assert(item.kind === 'drawing' && items.has(item.id))
  assert(drawn.length === 1 && drawn[0]!.mode === 'generate' && drawn[0]!.item === item.id)
  const slot = sessions.get(id)!.entities[0]!.appearances[0]!.drawings.find((drawing) => drawing.view === 'front')!
  assert(slot.item === item.id && !slot.approved)
  assert(items.get(item.id)!.for.drawing === slot.id)
})

test('create stores the script flow, continuous by default', async () => {
  const { service } = fakes(noCatalog)
  assert((await service.create({ name: 'A', flow: 'shots' }, user)).settings.flow === 'shots')
  assert((await service.create({ name: 'B' }, user)).settings.flow === 'continuous')
})

test('draw runs the first drawing on the entity\'s own engine, and a turned view on its edit engine', async () => {
  const { service, items, drawn } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  const added = await service.change(id, { type: 'entity.add', entity: { kind: 'character', name: 'June', card: 'a tall woman' } }, user)
  const june = added.entities[0]!
  await service.change(id, { type: 'entity.update', id: june.id, patch: { engines: { draw: { engine: 'krea2' }, edit: { engine: 'flux3-klein' } } } }, user)
  const slot = { entity: june.id, appearance: june.appearances[0]!.id }
  const front = await service.draw(id, { ...slot, view: 'front', side: null }, user)
  assert(drawn[0]!.mode === 'generate' && drawn[0]!.engine === 'krea2' && !drawn[0]!.model, 'the entity\'s engine, no script model')
  items.set(front.id, { ...items.get(front.id)!, state: 'ready' })
  await service.draw(id, { ...slot, view: 'back', side: null }, user)
  assert(drawn[1]!.mode === 'edit' && drawn[1]!.engine === 'flux3-klein', 'a turned view runs on the entity\'s edit engine')
})

test('render queues a continuous script\'s shots in sequence, and refuses a continued shot with nothing before it', async () => {
  const { service, rendered } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A', flow: 'continuous' }, user)
  await service.changes(id, [
    { type: 'scene.add', scene: { id: 'one', title: 'One' } },
    { type: 'shot.add', shot: { id: 'a1', scene: 'one' } },
    { type: 'shot.add', shot: { id: 'a2', scene: 'one' } },
  ], user)
  await service.render(id, { shots: ['a2', 'a1'] }, user)
  assert(rendered.join() === 'a1,a2', 'queued in story order')
  rendered.length = 0
  // the fake store keeps one pool for every script, so the second script's shots get ids of their own
  const second = await service.create({ name: 'B', flow: 'continuous' }, user)
  await service.changes(second.id, [
    { type: 'scene.add', scene: { id: 'two', title: 'Two' } },
    { type: 'shot.add', shot: { id: 'b1', scene: 'two' } },
    { type: 'shot.add', shot: { id: 'b2', scene: 'two' } },
  ], user)
  let refused = false
  try { await service.render(second.id, { shots: ['b2'] }, user) } catch { refused = true }
  assert(refused && rendered.length === 0, 'the second shot alone has nothing to continue from')
})

test('create defaults the preset to the fast draft when the catalog has it, else take, else master, final or the first', async () => {
  const { service } = fakes(async () => TEST_CATALOG)
  const created = await service.create({ name: 'Finals' }, user)
  const ids = (await service.view(created.id))!.presets.map((one) => one.id)
  const expected = ['draft', 'take', 'master', 'final'].find((one) => ids.includes(one)) ?? ids[0] ?? ''
  assert(created.settings.preset === expected, `${created.settings.preset} vs ${ids.join(',')}`)
})

test('composeFrame for the last frame of a continued shot is drawn from the take before it and records that take as its base input', async () => {
  const { service, sessions, items, framed } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A', flow: 'continuous' }, user)
  await service.changes(id, [
    { type: 'scene.add', scene: { id: 'one', title: 'One' } },
    { type: 'shot.add', shot: { id: 'a1', scene: 'one' } },
    { type: 'shot.add', shot: { id: 'a2', scene: 'one' } },
  ], user)
  const take: ScriptsItem = {
    id: 'take-a1', kind: 'take', state: 'ready', label: 'Take', rev: 3, error: null, media: { type: 'video', ext: 'mp4', contentType: 'video/mp4', bytes: 4 } as ScriptsItem['media'],
    for: { entity: null, appearance: null, drawing: null, view: null, shot: 'a1', role: null }, recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1,
  }
  items.set(take.id, take)
  const session = sessions.get(id)!
  sessions.set(id, { ...session, shots: session.shots.map((shot) => shot.id === 'a1' ? { ...shot, chosenTake: take.id } : shot) })
  const made = await service.composeFrame(id, { shot: 'a2', role: 'last', instruction: 'June stands.' }, user)
  assert(framed.length === 1 && framed[0]!.base === 'take-a1#end', JSON.stringify(framed))
  assert(made.inputs.length === 1 && made.inputs[0]!.item === 'take-a1' && made.inputs[0]!.rev === 3 && made.inputs[0]!.as === 'base', JSON.stringify(made.inputs))
})

test('draw with a caption makes the front\'s generate work with that prompt and records it; a turned view keeps the app\'s instruction', async () => {
  const { service, items, drawn } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  const added = await service.change(id, { type: 'entity.add', entity: { kind: 'character', name: 'June', card: 'a tall woman' } }, user)
  const june = added.entities[0]!
  const slot = { entity: june.id, appearance: june.appearances[0]!.id }
  const front = await service.draw(id, { ...slot, view: 'front', side: null, caption: '  June, a tall woman, full body, plain grey background.  ' }, user)
  // the caption replaces the description, never the body: the body words and the one-person sentence are always added
  assert(drawn[0]!.mode === 'generate' && drawn[0]!.prompt.startsWith('June, a tall woman, full body, plain grey background.') && /plain fitted grey t-shirt/.test(drawn[0]!.prompt) && /One person alone/.test(drawn[0]!.prompt), drawn[0]!.prompt)
  assert(items.get(front.id)!.recipe?.caption === 'June, a tall woman, full body, plain grey background.', JSON.stringify(items.get(front.id)!.recipe))
  items.set(front.id, { ...items.get(front.id)!, state: 'ready' })
  await service.draw(id, { ...slot, view: 'back', side: null, caption: 'ignored for a turned view' }, user)
  assert(drawn[1]!.mode === 'edit' && !drawn[1]!.prompt.includes('ignored for a turned view'), drawn[1]!.prompt)
})

test('composeFrame with a caption runs it as the frame\'s whole instruction and records it', async () => {
  const { service, framed } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  await service.changes(id, [
    { type: 'scene.add', scene: { id: 'one', title: 'One' } },
    { type: 'shot.add', shot: { id: 'a1', scene: 'one' } },
  ], user)
  const made = await service.composeFrame(id, { shot: 'a1', role: 'first', caption: 'A quiet diner at dusk, June at the counter.' }, user)
  assert(framed.length === 1 && (framed[0] as unknown as { instruction: string }).instruction.includes('A quiet diner at dusk, June at the counter.'), JSON.stringify(framed))
  assert(made.recipe?.caption === 'A quiet diner at dusk, June at the counter.', JSON.stringify(made.recipe))
})

test('a character has one picture made from words: words for a front it has edit that front, redraw makes it anew, another appearance is an edit of it', async () => {
  const { service, items, drawn } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  const added = await service.change(id, { type: 'entity.add', entity: { kind: 'character', name: 'June', card: 'a tall woman' } }, user)
  const june = added.entities[0]!
  const slot = { entity: june.id, appearance: june.appearances[0]!.id }
  const front = await service.draw(id, { ...slot, view: 'front', side: null }, user)
  assert(drawn[0]!.mode === 'generate', 'the first front is made from words')
  items.set(front.id, { ...items.get(front.id)!, state: 'ready' })
  await service.draw(id, { ...slot, view: 'front', side: null, caption: 'June, a tall woman with short hair.' }, user)
  assert(drawn[1]!.mode === 'edit' && drawn[1]!.source === front.id, 'a second front from words is an edit of the first: ' + JSON.stringify(drawn[1]))
  const again = await service.draw(id, { ...slot, view: 'front', side: null, caption: 'June again.', redraw: true }, user)
  assert(drawn[2]!.mode === 'generate', 'a deliberate redraw is made from words')
  items.set(again.id, { ...items.get(again.id)!, state: 'ready' })
  const looked = await service.change(id, { type: 'appearance.add', entity: june.id, appearance: { label: 'Wet', description: 'soaked from the rain' } }, user)
  const wet = looked.entities[0]!.appearances[1]!
  await service.draw(id, { entity: june.id, appearance: wet.id, view: 'front', side: null }, user)
  assert(drawn[3]!.mode === 'edit' && drawn[3]!.source === again.id && /soaked/.test(drawn[3]!.prompt), JSON.stringify(drawn[3]))
})

test('nothing is drawn before the script has a medium', async () => {
  const { service, sessions } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  sessions.set(id, { ...sessions.get(id)!, story: { ...sessions.get(id)!.story, medium: '' } })
  const added = await service.change(id, { type: 'entity.add', entity: { kind: 'character', name: 'June', card: 'a tall woman' } }, user)
  let refused = ''
  try { await service.draw(id, { entity: added.entities[0]!.id, appearance: added.entities[0]!.appearances[0]!.id, view: 'front', side: null }, user) } catch (error) { refused = String(error) }
  assert(/no medium/.test(refused), refused)
})

test('work marked as being made that nothing makes is marked failed when the drive is cleared', async () => {
  const { service, items } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  items.set('lost', { id: 'lost', kind: 'frame', state: 'running', label: 'lost', rev: 1, error: null, media: null, for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null }, recipe: null, inputs: [], key: null, createdAt: -10_000, updatedAt: -10_000 })
  await service.change(id, { type: 'drive.start', drive: { goal: 'g', until: 'takes', scenes: null } }, user)
  await service.change(id, { type: 'drive.clear' }, user)
  assert(items.get('lost')!.state === 'failed' && /Interrupted/.test(items.get('lost')!.error ?? ''), JSON.stringify(items.get('lost')))
})

test('a read marks failed what is marked as being made with nothing making it, once past the moment its work registers', async () => {
  const { service, items } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  const at = (itemId: string, updatedAt: number): ScriptsItem => ({ id: itemId, kind: 'frame', state: 'running', label: itemId, rev: 1, error: null, media: null, for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null }, recipe: null, inputs: [], key: null, createdAt: updatedAt, updatedAt })
  items.set('old', at('old', 1000 - 40_000))
  items.set('new', at('new', 900))
  const view = await service.view(id)
  assert(view!.items.find((one) => one.id === 'old')!.state === 'failed' && items.get('old')!.state === 'failed', 'an orphan older than the grace is failed')
  assert(items.get('new')!.state === 'running', 'work just created keeps its time to register')
})

test('a caption for a stated adult\'s front still carries the underwear that covers chest and hips, for a woman, a man and a person', async () => {
  const { service, drawn } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  for (const [name, card, words] of [['Ann', 'A tall woman.', /crop top and plain briefs/], ['Sam', 'A stocky man.', /undershirt and plain boxer briefs/], ['Kai', 'A tall figure.', /crop top and plain briefs/]] as const) {
    const added = await service.change(id, { type: 'entity.add', entity: { kind: 'character', name, card, age: 30 } }, user)
    const one = added.entities.find((entity) => entity.name === name)!
    await service.draw(id, { entity: one.id, appearance: one.appearances[0]!.id, view: 'front', side: null, caption: `The image is a full-body studio photograph of ${name}, standing in trousers.` }, user)
    const job = drawn.at(-1)!
    assert(words.test(job.prompt) && /topless/.test(job.negative ?? ''), `${name}: ${job.prompt} | ${job.negative}`)
  }
})

test('create takes a chosen take preset and canvas, and refuses one the catalog or H3 does not have', async () => {
  const { service } = fakes(async () => TEST_CATALOG)
  const choices = await service.newChoices()
  assert(choices.presets.length > 0 && choices.canvas.width === 1216 && choices.canvas.height === 704 && choices.presets.some((one) => one.id === choices.preset), JSON.stringify(choices))
  const last = choices.presets.at(-1)!.id
  const made = await service.create({ name: 'A', preset: last, canvas: { width: 1344, height: 768 } }, user)
  assert(made.settings.preset === last && made.settings.canvas.width === 1344 && made.settings.canvas.height === 768, JSON.stringify(made.settings))
  let refused = 0
  await service.create({ name: 'B', preset: 'no-such-preset' }, user).catch(() => refused++)
  await service.create({ name: 'C', canvas: { width: 1920, height: 1088 } }, user).catch(() => refused++)
  await service.create({ name: 'D', canvas: { width: 1000, height: 768 } }, user).catch(() => refused++)
  assert(refused === 3, `${refused} refused`)
})

test('stopAll clears the drive first, stops Bit and the driver, cancels every queued and running item, and says how many', async () => {
  const { service, sessions, items } = fakes(noCatalog)
  const { id } = await service.create({ name: 'A' }, user)
  const order: string[] = []
  sessions.set(id, { ...sessions.get(id)!, drive: { goal: 'make it', until: 'takes', scenes: null, startedAt: 1, halted: null } })
  for (const [at, state] of (['queued', 'running', 'ready'] as const).entries()) {
    items.set(`w${at}`, { id: `w${at}`, kind: 'take', state, label: 'take', rev: 1, error: null, media: null, recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null } })
  }
  const stopped = await stopAllWith(id, sessions, items, order)
  assert(stopped.stopped === 2 && stopped.drive, JSON.stringify(stopped))
  assert(sessions.get(id)!.drive === null, 'the drive is cleared')
  assert(order.join() === 'driver.stop,agent.stop,jobs.cancelSession', order.join())
  assert(items.get('w0')!.state === 'cancelled' && items.get('w1')!.state === 'cancelled' && items.get('w2')!.state === 'ready', [...items.values()].map((one) => one.state).join())
})

/** stopAll on a service whose driver, agent and jobs record the order they were stopped in. */
async function stopAllWith(id: string, sessions: Map<string, ScriptsSession>, items: Map<string, ScriptsItem>, order: string[]) {
  const store = {
    session: async (sessionId: string) => sessions.get(sessionId) ?? null,
    update: async (sessionId: string, apply: (session: ScriptsSession) => ScriptsSession) => { const next = apply(sessions.get(sessionId)!); sessions.set(sessionId, next); return next },
    items: async () => [...items.values()],
    updateItem: async (_id: string, itemId: string, apply: (item: ScriptsItem) => ScriptsItem) => { const next = apply(items.get(itemId)!); items.set(itemId, next); return next },
  }
  const jobs = { cancelSession: async () => { order.push('jobs.cancelSession') }, cancel: async () => {}, list: () => [], running: () => false }
  const service = createScriptsService({
    store, jobs, catalog: noCatalog, journal: async () => {}, now: () => 1000, id: () => 'x',
    driver: async () => ({ start: () => {}, stop: () => { assert(sessions.get(id)!.drive === null, 'the drive is cleared before the driver stops'); order.push('driver.stop') } }),
    stopAgent: async () => { order.push('agent.stop') },
  } as unknown as ScriptsDeps)
  return await service.stopAll(id, user)
}
