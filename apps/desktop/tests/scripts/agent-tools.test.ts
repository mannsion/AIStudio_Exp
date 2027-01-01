import { test } from 'bun:test'
import * as v from 'valibot'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import { SCRIPTS_SUBJECT, SCRIPTS_TOOLS } from '../../src/plugins/video/scripts/contracts/targets.ts'
import type { ScriptsChange, ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { applyChanges } from '../../src/plugins/video/scripts/domain/changes.ts'
import { newSession } from '../../src/plugins/video/scripts/domain/defaults.ts'
import { scriptsToolsets } from '../../src/plugins/video/scripts/server/agent/toolsets.ts'
import { toolInput, withNotes } from '../../src/server/agents/tool-arguments.ts'
import { profileValues } from '../../src/plugins/video/scripts/server/agent/profile.ts'
import { scriptsInferenceConfig } from '../../src/plugins/video/scripts/server/pictures.ts'
import { editOn } from '../../src/plugins/video/scripts/domain/defaults.ts'
import { entitySetups, jobSetups } from '../../src/plugins/video/scripts/domain/pictures.ts'
import { testDocs } from '../support/agent-docs.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const sorted = (names: Iterable<string>) => [...names].sort().join(',')

/** The toolsets over a fake service that applies changes with the real reducer (the page's service does the same, plus the store). */
function toolkit() {
  const state = { session: newSession({ id: 's1', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' }) as ScriptsSession, items: [] as ScriptsItem[], sides: new Set<string>() }
  const apply = (changes: ScriptsChange[]) => {
    state.session = { ...applyChanges(state.session, changes, { now: 2, id: uuidv7 }), revision: state.session.revision + 1 }
    return state.session
  }
  const service = {
    view: async () => ({ session: state.session, items: state.items, jobs: [], presets: [{ id: 'draft', label: 'Draft' }, { id: 'final', label: 'Final' }] }),
    change: async (_id: string, change: ScriptsChange) => apply([change]),
    changes: async (_id: string, changes: ScriptsChange[]) => apply(changes),
  }
  const jobs = { running: () => false, list: () => [] }
  // the store's files: a PNG for each side or picture the test lists (`sides`: "<item id>:<side>", or "<item id>" for the picture itself)
  const PNG = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10])
  const store = {
    session: async () => state.session,
    readItemSide: async (_id: string, itemId: string, _rev: number, side: string) => state.sides.has(`${itemId}:${side}`) ? PNG : null,
    readItemMedia: async (_id: string, itemId: string) => state.sides.has(itemId) ? PNG : null,
    updateItem: async (_id: string, itemId: string, apply: (item: ScriptsItem) => ScriptsItem) => {
      const at = state.items.findIndex((item) => item.id === itemId)
      state.items[at] = apply(state.items[at]!)
      return state.items[at]!
    },
  }
  const services = { plugins: { owner: 'video', own: () => ({ scripts: { store, jobs, service } }) }, subjects: {} }
  const context = {
    subject: { kind: SCRIPTS_SUBJECT, id: 's1' }, docs: testDocs, catalog: TEST_CATALOG, policies: TEST_POLICIES, tools: new Map(), toolsets: scriptsToolsets.map((toolset) => toolset.id), images: true, services,
    request: 'Write a story.', profileId: 'video-scripts', sessionId: 'video-scripts:s1', ownerId: 's1', messageId: 'm1', model: 'test / test',
    signal: new AbortController().signal, calls: new Map(), toolCalls: 0, resultTokens: 0, runs: 0, unfinished: new Set(), imageInference: null, record: () => 'a', update: () => {},
  } as unknown as ToolsetContext
  for (const toolset of scriptsToolsets) toolset.register?.(context)
  let calls = 0
  const seen = { images: [] as unknown[] }
  // a call goes through what the dispatcher does first (names, conversions, stray fields left out with notes), then the tool
  const run = async (name: string, args: Record<string, unknown>) => {
    const tool = context.tools.get(name)!
    assert(tool, `${name} is offered`)
    const read = await toolInput(tool, args)
    if (!read.ok) throw new Error(read.error)
    const result = await tool.run({ data: v.parse(tool.input, read.data), toolCallId: `call${calls++}` })
    seen.images = result.images ?? []
    return withNotes(result.output as never, read.notes) as Record<string, unknown>
  }
  return { state, run, context, services, seen }
}

const STORY = {
  logline: 'June waits for a call.',
  entities: [
    { name: 'June', kind: 'character', age: 34, card: 'A woman in her thirties, short dark hair.', voice: 'Low and calm.' },
    { name: 'Cup', kind: 'object', card: 'A white ceramic cup.' },
    { name: 'Booth', kind: 'place', card: 'A diner booth by the window.', zones: [{ name: 'Window seat', description: 'By the window.' }, { name: 'Counter', description: 'The long counter.' }] },
  ],
  scenes: [{
    title: 'The call', place: 'Booth', time: 'night', prose: 'June waits.', present: ['June', 'Cup'],
    start: [{ entity: 'June', zone: 'Window seat', posture: 'standing' }],
    shots: [
      { name: 'Walk', seconds: 9, events: [{ subject: 'June', verb: 'walk-to', to: 'Counter' }, { speaker: 'June', say: 'Is anyone here?', how: 'quietly' }] },
      { name: 'Sit', seconds: 4, camera: { size: 'close', move: 'push-in' }, events: [{ subject: 'June', verb: 'sit', to: 'Window seat' }] },
    ],
  }],
}

type Run = (name: string, args: Record<string, unknown>) => Promise<Record<string, unknown>>

/**
 * A script built the way Bit builds it: set_story, one add_entity with every entity, then one add_scene (with its shots) per scene.
 * Returns the answer of each add_scene.
 */
async function writeStory(run: Run, story: { logline?: string; premise?: string; style?: string; style_tags?: string; entities?: unknown[]; scenes?: Record<string, unknown>[] }) {
  const { entities, scenes, ...head } = story
  if (Object.keys(head).length) {
    const set = await run('set_story', head)
    assert(set.ok === true, JSON.stringify(set))
  }
  if (entities?.length) {
    const added = await run('add_entity', { entities })
    assert(added.ok === true && !added.not_added, JSON.stringify(added))
  }
  const answers: Record<string, unknown>[] = []
  for (const scene of scenes ?? []) {
    const answer = await run('add_scene', scene)
    assert(answer.ok === true && !answer.not_added, JSON.stringify(answer))
    answers.push(answer)
  }
  return answers
}

test('the toolsets register exactly the tools the contract names, each with an Example in its words', () => {
  const { context } = toolkit()
  assert(sorted(context.tools.keys()) === sorted(Object.values(SCRIPTS_TOOLS).flat()), sorted(context.tools.keys()))
  for (const tool of context.tools.values()) assert(/Example:/.test(tool.description), `${tool.name} has an Example`)
  assert(scriptsToolsets.every((toolset) => toolset.subagents === undefined), 'Bit has no subagents')
})

test('the story tools build the World, scenes, shots and states with no rule errors, and a name the World has is updated, not added twice', async () => {
  const { state, run } = toolkit()
  const [done] = await writeStory(run, STORY)
  assert(done!.ok === true && done!.scene === 1 && !((done!.problems ?? []) as { level: string }[]).some((one) => one.level === 'error'), JSON.stringify(done))
  const { session } = state
  assert(session.entities.length === 3 && session.scenes.length === 1 && session.shots.length === 2, 'the story is in')
  assert(session.story.logline === STORY.logline, 'set_story wrote the logline')
  const june = session.entities.find((one) => one.name === 'June')!
  assert(session.scenes[0]!.start[june.id]?.where.zone === session.entities.find((one) => one.name === 'Booth')!.zones[0]!.id, 'June starts at the window seat')
  assert(session.shots[1]!.camera.framing === 'close' && session.shots[1]!.camera.move === 'push-in', 'size and move reach the camera')

  const read = await run('read_shot', { shot: 'Sit' })
  assert(read.ok === true && Array.isArray(read.ends) && String(read.ends[0]).includes('June'), JSON.stringify(read))
  const script = await run('read_script', {})
  assert(script.ok === true && JSON.stringify(script).includes('"Walk"'), JSON.stringify(script))
  // the same entities again: they are updated, not added twice
  const again = await run('add_entity', { entities: STORY.entities })
  assert(again.ok === true && (again.kept as string[]).length === 3 && state.session.entities.length === 3, JSON.stringify(again))
})

test('an impossible event is answered with its problem and fix, and an unknown name joins the World with a note', async () => {
  const { run, state } = toolkit()
  await writeStory(run, STORY)
  const refused = await run('set_events', { shot: 2, events: [{ subject: 'June', verb: 'sit', to: 'Window seat' }, { subject: 'June', verb: 'walk-to', to: 'Counter' }] })
  const problems = refused.problems as { level: string; problem: string; fix: string }[]
  assert(refused.ok === true && refused.done === false && problems.some((one) => one.level === 'error' && /sitting/.test(one.problem) && /stand/i.test(one.fix)), JSON.stringify(refused))
  const unknown = await run('set_events', { shot: 2, events: [{ subject: 'Bob', verb: 'stand' }] })
  assert(unknown.ok === true && JSON.stringify(unknown.notes ?? []).includes('Added Bob to the World') && state.session.entities.some((one) => one.name === 'Bob' && one.kind === 'character'), JSON.stringify(unknown))
})

test('scene, shot and World tools edit by number and name; the profile reads the script with the focus first', async () => {
  const { state, run, services } = toolkit()
  await writeStory(run, STORY)
  const added = await run('add_shot', { scene: 1, name: 'Look', seconds: 4, events: [{ subject: 'June', verb: 'look-at', object: 'Cup' }] })
  assert(added.ok === true && JSON.stringify(added.added) === '[3]', JSON.stringify(added))
  const longer = await run('set_shot', { shot: 'Look', seconds: 8 })
  assert(longer.ok === true && state.session.shots[2]!.seconds === 8, JSON.stringify(longer))
  const dressed = await run('add_appearance', { entity: 'June', label: 'Wet hair', description: 'Her hair is soaked.', scenes: [1] })
  assert(dressed.ok === true && state.session.entities[0]!.appearances.length === 2, JSON.stringify(dressed))
  const zone = await run('add_zone', { place: 'Booth', name: 'Door', description: 'The front door.', x: 900, y: 500 })
  assert(zone.ok === true, JSON.stringify(zone))
  const wrongKind = await run('add_zone', { place: 'June', name: 'x' })
  assert(wrongKind.ok === false && String(wrongKind.error).includes('not a place'), JSON.stringify(wrongKind))
  const removed = await run('remove_shot', { shot: 3 })
  assert(removed.ok === true && state.session.shots.length === 2, JSON.stringify(removed))
  const started = await run('drive', { goal: 'Make it', until: 'frames' })
  assert(started.ok === true && state.session.drive?.until === 'drawings', JSON.stringify(started))

  const values = profileValues(await services.plugins.own().scripts.service.view(), [], () => false, { area: 'shots', selection: [{ kind: 'shot', id: 's', label: 'Walk' }], detail: '', at: 1 })
  const rendered = testDocs.render('profiles/video-scripts', 'State', values)
  assert(rendered.startsWith('You are in Shots.') && rendered.includes('Shot 1 "Walk"') && rendered.includes('Characters (1):\n- June, 34:'), rendered)
  assert(!/\b[0-9a-f]{8}-[0-9a-f]{4}-/.test(rendered), 'no ids in what the agent reads')
  // the other two picture jobs, one line each (engine · model · LoRAs); bare_setup is empty while adult content is off
  assert('draw_setup' in values && 'bare_setup' in values, 'the profile exposes draw_setup and bare_setup')
  assert(String(values.draw_setup).startsWith('qwen-image · ') && values.bare_setup === null, JSON.stringify([values.draw_setup, values.bare_setup]))
  const view = await services.plugins.own().scripts.service.view()
  const adult = profileValues({ ...view, adultContent: true }, [], () => false)
  assert(typeof adult.bare_setup === 'string' && adult.bare_setup.includes(' · '), String(adult.bare_setup))
  // the State says the take preset in words: its steps and about how long a take runs
  const draft = profileValues({ ...view, session: { ...view.session, settings: { ...view.session.settings, preset: 'draft' } }, presets: [{ id: 'draft', label: 'Draft', steps: 8 }] }, [], () => false)
  assert(draft.take_preset === 'Draft: 8 steps, about a minute a take', String(draft.take_preset))
  const master = profileValues({ ...view, session: { ...view.session, settings: { ...view.session.settings, preset: 'master' } }, presets: [{ id: 'master', label: 'Master', steps: 40 }] }, [], () => false)
  assert(/Master: 40 steps, 15 minutes/.test(String(master.take_preset)), String(master.take_preset))
  assert((await scriptsInferenceConfig(state.session)).engine === editOn(state.session).engine, 'the image setup is the script\'s edit job')
})

test('a shot given no seconds runs what its events take in real time, answers say what they fill, and remove_shot with merge folds a shot into the one before', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  const added = await run('add_shot', { scene: 1, events: [{ subject: 'June', verb: 'stand' }, { subject: 'June', verb: 'look-at', object: 'Cup' }, { subject: 'June', verb: 'walk-to', to: 'Counter' }] })
  const shot = (added.shots as { shot: number; seconds: number; fills: number }[])[0]!
  assert(added.ok === true && shot.shot === 3 && shot.seconds === 6 && shot.fills === 5.5, JSON.stringify(added))
  const opening = await run('remove_shot', { shot: 1, merge: true })
  assert(opening.ok === false && /opens its scene/.test(String(opening.error)), JSON.stringify(opening))
  const merged = await run('remove_shot', { shot: 3, merge: true })
  assert(merged.ok === true && merged.merged === 3 && merged.into === 2 && merged.seconds === 7 && merged.fills === 7 && state.session.shots.length === 2, JSON.stringify(merged))
  assert(state.session.shots[1]!.events.length === 4 && state.session.shots[1]!.seconds === 7, JSON.stringify(state.session.shots[1]))
})

test('packed words that take a garment off by its possessive name are its take-off', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  assert((await run('add_entity', { kind: 'outfit', name: "June's steel belt", card: 'A polished steel belt with a padlock.' })).ok === true)
  assert((await run('set_start', { scene: 1, entity: 'June', wearing: ["June's steel belt"] })).ok === true)
  const added = await run('add_shot', { scene: 1, events: [{ subject: 'June', verb: 'other', text: "June springs the belt's padlock with the key and eases the steel away from her hips." }] })
  const shot = state.session.shots.at(-1)!
  assert(added.ok === true && shot.events.some((event) => event.kind === 'action' && event.verb === 'take-off'), JSON.stringify(shot.events))
})

test('a long script is written in parts: the World alone, scenes added one at a time, camera words taken, and a crowded shot is not done', async () => {
  const { state, run } = toolkit()
  await writeStory(run, { ...STORY, scenes: [] })
  assert(state.session.entities.length === 3 && !state.session.scenes.length, 'the World is written alone')
  const part = await run('add_scene', STORY.scenes[0]!)
  assert(part.ok === true && state.session.scenes.length === 1 && state.session.shots.length === 2, JSON.stringify(part))
  // camera words in their usual forms are taken
  const more = await run('add_scene', {
    title: 'The wait', place: 'Booth', prose: 'June waits on.', present: ['June'],
    shots: [{ seconds: 4, camera: { angle: 'eye level', framing: 'close-up', move: 'dolly in' }, events: [{ subject: 'June', verb: 'look-at', object: 'Cup' }] }],
  })
  assert(more.ok === true && state.session.scenes.length === 2 && state.session.shots.length === 3, JSON.stringify(more))
  const camera = state.session.shots[2]!.camera
  assert(camera.angle === 'front' && camera.framing === 'close' && camera.move === 'push-in', JSON.stringify(camera))
  // a change of the story leaves the scenes as they are
  await run('set_story', { logline: 'June waits all night.' })
  assert(state.session.scenes.length === 2 && state.session.story.logline === 'June waits all night.', 'the scenes stay')
  // a shot holding more than its seconds: not done, and the problem says so
  const scene = await run('add_scene', { title: 'The rush', place: 'Booth', prose: 'June hurries.', present: ['June'], start: [{ entity: 'June', posture: 'standing' }] })
  assert(scene.ok === true && /add_shot\(scene=3/.test(String(scene.next)), JSON.stringify(scene))
  const crowded = await run('add_shot', {
    scene: 3, seconds: 4, events: [{ subject: 'June', verb: 'walk-to', to: 'Counter' }, { subject: 'June', verb: 'pick-up', object: 'Cup', hand: 'right' }, { speaker: 'June', say: 'I will take this one with me, thank you so much for the coffee.' }],
  })
  assert(crowded.ok === true && crowded.done === false, JSON.stringify(crowded))
  assert(((crowded.shots as { problems?: { problem: string; fix: string }[] }[])[0]!.problems ?? []).some((one) => /^Rushed: /.test(one.problem) && /set_shot\(shot=4, seconds=10\)/.test(one.fix)), JSON.stringify(crowded.shots))
})

test('adult_loras refuses while the workspace\'s NSFW setting is off, saying how to turn it on', async () => {
  const { run } = toolkit()
  const refused = await run('adult_loras', { picture: [{ name: 'anything' }] })
  assert(refused.ok === false && /NSFW/.test(String(refused.error)), JSON.stringify(refused))
})

test('add_scene puts right what it can: clothes as looks are outfits worn at the start, a zone among the present is left out, stray fields go, joint actions move both', async () => {
  const { state, run } = toolkit()
  const [done] = await writeStory(run, {
    logline: 'Lena and Marco come home.',
    entities: [
      { name: 'Lena', kind: 'character', age: 29, card: 'A woman of 29, dark hair.' },
      { name: 'Marco', kind: 'character', age: 31, card: 'A man of 31, short beard.' },
      { name: 'Hallway', kind: 'place', card: 'A narrow hallway.', zones: [{ name: 'Front door' }, { name: 'Bedroom door' }, { name: 'Shoe bench' }] },
    ],
    scenes: [{
      title: 'Home', place: 'Hallway', prose: 'They come in.', present: ['Lena', 'Marco', 'Shoe bench'], present_note: 'both tired',
      appearances: [{ entity: 'Lena', label: 'Wedding dress' }, { entity: 'Marco', label: 'Charcoal suit' }],
      start: [{ entity: 'Lena', zone: 'Front door', posture: 'standing' }, { entity: 'Marco', zone: 'Front door', posture: 'standing' }],
      shots: [
        { seconds: 6, time_passed: true, camera: { angle: 'eye level', move: 'the hall light glowing at the far end' }, events: [{ subject: 'Lena and Marco', verb: 'walk-to', to: 'Bedroom door', text: 'They go down the hall together.' }] },
        { seconds: 6, events: [{ subject: 'Lena', verb: 'take-off', object: 'Charcoal suit', text: 'Lena slides the suit jacket off his shoulders.' }] },
      ],
    }],
  })
  const { session } = state
  const outfits = session.entities.filter((one) => one.kind === 'outfit').map((one) => one.name).sort()
  assert(outfits.join() === 'Charcoal suit,Wedding dress', JSON.stringify(outfits))
  assert(!session.entities.find((one) => one.name === 'Lena')!.appearances.some((look) => look.label === 'Wedding dress'), 'the dress is no look of Lena')
  const lena = session.entities.find((one) => one.name === 'Lena')!
  const marco = session.entities.find((one) => one.name === 'Marco')!
  const dress = session.entities.find((one) => one.name === 'Wedding dress')!
  const suit = session.entities.find((one) => one.name === 'Charcoal suit')!
  assert(session.scenes[0]!.start[lena.id]?.wearing?.includes(dress.id), 'Lena wears the dress at the start')
  assert(session.scenes[0]!.start[marco.id]?.wearing?.includes(suit.id), 'Marco wears the suit at the start')
  assert(!session.scenes[0]!.present.some((id) => !session.entities.some((one) => one.id === id)), 'no zone is listed as present')
  assert(session.shots[0]!.events.length === 2 && session.shots[0]!.camera.angle === 'front' && session.shots[0]!.camera.move === 'static', JSON.stringify(session.shots[0]))
  const { scriptStates } = await import('../../src/plugins/video/scripts/domain/state.ts')
  const states = scriptStates(session)
  const first = states.get(session.shots[0]!.id)!
  const bedroomDoor = session.entities.find((one) => one.name === 'Hallway')!.zones.find((zone) => zone.name === 'Bedroom door')!.id
  assert(first.end[marco.id]?.where.zone === bedroomDoor, 'both walk: Marco ends at the bedroom door too')
  const second = states.get(session.shots[1]!.id)!
  assert(!second.problems.some((one) => one.level === 'error') && !(second.end[marco.id]?.wearing ?? []).includes(suit.id), 'Lena takes the suit off Marco')
  assert(Array.isArray(done!.notes) && (done!.notes as string[]).some((note) => /outfit/.test(note)) && (done!.notes as string[]).some((note) => /zone of the place/.test(note)), JSON.stringify(done!.notes))
})

test('add_shot finds its scene from the shot it goes after, and add_appearance makes clothes an outfit', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  const added = await run('add_shot', { after: 1, seconds: 4, events: [{ subject: 'June', verb: 'look-at', object: 'Cup' }] })
  assert(added.ok === true && JSON.stringify(added.added) === '[2]' && state.session.shots[1]!.scene === state.session.scenes[0]!.id, JSON.stringify(added))
  const coat = await run('add_appearance', { entity: 'June', label: 'Green coat', description: 'A long green coat.' })
  assert(coat.ok === true && coat.outfit === 'Green coat' && state.session.entities.some((one) => one.kind === 'outfit' && one.name === 'Green coat'), JSON.stringify(coat))
})

test('a garment taken off with the free verb is its take-off, look pairs may be lists, a repeated shot is a rule problem, and an unknown person is added', async () => {
  const { state, run } = toolkit()
  const story = {
    logline: 'Lena and Marco come home.',
    entities: [
      { name: 'Lena', kind: 'character', age: 29, card: 'A woman of 29.' },
      { name: 'Marco', kind: 'character', age: 31, card: 'A man of 31.' },
      { name: "Marco's tie", kind: 'outfit', card: 'A dark silk tie.' },
      { name: 'Hall', kind: 'place', card: 'A hallway.', zones: [{ name: 'Front door' }] },
    ],
    scenes: [{
      title: 'Home', place: 'Hall', prose: 'They come in.', present: ['Lena', 'Marco'], appearances: [['Lena', 'As written']],
      start: [{ entity: 'Lena', posture: 'standing' }, { entity: 'Marco', posture: 'standing', wearing: ["Marco's tie"] }],
      shots: [
        { seconds: 6, camera: { subject: 'Front door' }, events: [{ subject: 'Lena', verb: 'other', object: "Marco's tie", text: 'Lena loosens his tie and pulls it off over his head.' }] },
        { seconds: 6, events: [{ subject: 'Marco', verb: 'other', text: 'Marco holds her close and breathes in the smell of her hair.' }] },
        { seconds: 6, events: [{ subject: 'Marco', verb: 'other', text: 'Marco holds her close and breathes in the smell of her hair.' }] },
      ],
    }],
  }
  await writeStory(run, story)
  const tie = state.session.entities.find((one) => one.name === "Marco's tie")!
  const event = state.session.shots[0]!.events[0]!
  assert(event.kind === 'action' && event.verb === 'take-off' && event.object === tie.id, JSON.stringify(event))
  const { scriptStates } = await import('../../src/plugins/video/scripts/domain/state.ts')
  const marco = state.session.entities.find((one) => one.name === 'Marco')!
  assert(!(scriptStates(state.session).get(state.session.shots[0]!.id)!.end[marco.id]?.wearing ?? []).includes(tie.id), 'the tie comes off Marco')
  const { repeatedShots } = await import('../../src/plugins/video/scripts/domain/derive.ts')
  assert(repeatedShots(state.session).some((one) => /Shot 3 tells the same action as shot 2/.test(one.message)), JSON.stringify(repeatedShots(state.session)))
  // a person nobody named is added as a character (with a note), and a shot with a bad part does not lose the others
  const bob = await run('add_shot', { scene: 1, shots: [{ seconds: 5, events: [{ subject: 'Bob', verb: 'stand' }] }] })
  assert(bob.ok === true && state.session.entities.some((one) => one.name === 'Bob' && one.kind === 'character') && (bob.notes as string[]).some((note) => /Added Bob/.test(note)), JSON.stringify(bob))
})

test('clothes named only in the words come off as take-offs, words that undress without one are a rule problem, and the script says who wears what at each scene\'s end', async () => {
  const { state, run } = toolkit()
  await writeStory(run, {
    logline: 'Lena and Marco come home.',
    entities: [
      { name: 'Lena', kind: 'character', age: 29, card: 'A woman of 29.' },
      { name: 'Marco', kind: 'character', age: 31, card: 'A man of 31.' },
      { name: "Lena's emerald evening dress", kind: 'outfit', card: 'An emerald silk dress.' },
      { name: "Lena's heels", kind: 'outfit', card: 'Strappy heels.' },
      { name: "Marco's charcoal tuxedo", kind: 'outfit', card: 'A charcoal tuxedo.' },
      { name: 'Hall', kind: 'place', card: 'A hallway.' },
    ],
    scenes: [{
      title: 'Home', place: 'Hall', prose: 'They undress.', present: ['Lena', 'Marco'],
      start: [{ entity: 'Lena', posture: 'standing', wearing: ["Lena's emerald evening dress", "Lena's heels"] }, { entity: 'Marco', posture: 'standing', wearing: ["Marco's charcoal tuxedo"] }],
      shots: [
        { seconds: 6, events: [{ subject: 'Marco', verb: 'other', text: 'Marco finds the zip at her back and takes the dress down her arms.' }] },
        { seconds: 6, events: [{ subject: 'Lena', verb: 'other', text: 'Lena kicks her heels off, one and then the other.' }] },
        { seconds: 6, events: [{ subject: 'Lena', verb: 'other', text: 'Lena strips him naked in the warm light.' }] },
      ],
    }],
  })
  const { clothesProblems, wearingAtEnds } = await import('../../src/plugins/video/scripts/domain/derive.ts')
  const [first, second] = state.session.shots
  assert(first!.events[0]!.kind === 'action' && first!.events[0]!.verb === 'take-off', JSON.stringify(first!.events))
  assert(second!.events[0]!.kind === 'action' && second!.events[0]!.verb === 'take-off', JSON.stringify(second!.events))
  assert(clothesProblems(state.session).some((one) => /Shot 3's words take off Marco's charcoal tuxedo/.test(one.message) && /take-off", object:"Marco's charcoal tuxedo"/.test(one.call ?? '')), JSON.stringify(clothesProblems(state.session)))
  assert(/Scene 1 ends: Lena wears nothing; Marco wears Marco's charcoal tuxedo/.test(String(wearingAtEnds(state.session)[0])), JSON.stringify(wearingAtEnds(state.session)))
})

test('set_flow patches the script\'s flow and read_script, read_shot and the State say it', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  assert((await run('read_script', {})).flow === 'shots', 'a new script is one scene drawing per shot')
  const set = await run('set_flow', { flow: 'continuous' })
  assert(set.ok === true && /continuous/.test(String(set.brief)) && state.session.settings.flow === 'continuous', JSON.stringify(set))
  assert((await run('read_script', {})).flow === 'continuous', 'read_script says it')
  const second = await run('read_shot', { shot: 2 })
  assert(second.flow === 'continuous' && second.continues_from === 1, JSON.stringify(second))
  assert((await run('read_shot', { shot: 1 })).continues_from === undefined, 'a scene\'s first shot continues from nothing')
  const fresh = await run('set_shot', { shot: 2, fresh: true })
  assert(fresh.ok === true && state.session.shots[1]!.fresh === true, JSON.stringify(fresh))
  const cut = await run('read_shot', { shot: 2 })
  assert(cut.fresh === true && cut.continues_from === undefined, JSON.stringify(cut))
  const added = await run('add_shot', { scene: 1, seconds: 4, fresh: true, events: [{ subject: 'June', verb: 'look-at', object: 'Cup' }] })
  assert(added.ok === true && state.session.shots[2]!.fresh === true, JSON.stringify(added))
})

test('set_engines sets the script\'s engine for a job and an entity\'s own over it, keeping its other jobs', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  const bare = await run('set_engines', { job: 'bare', engine: 'krea2' })
  assert(bare.ok === true && bare.engine === 'krea2' && jobSetups(state.session).bare?.engine === 'krea2', JSON.stringify(bare))
  const edit = await run('set_engines', { job: 'edit', engine: 'qwen-image' })
  assert(edit.ok === true && jobSetups(state.session).edit?.engine === 'qwen-image', JSON.stringify(edit))
  const draw = await run('set_engines', { job: 'draw', engine: 'flux3-klein' })
  assert(draw.ok === true && jobSetups(state.session).draw?.engine === 'flux3-klein', JSON.stringify(draw))
  const own = await run('set_engines', { entity: 'June', job: 'edit', engine: 'krea2' })
  assert(own.ok === true && own.entity === 'June' && own.engine === 'krea2', JSON.stringify(own))
  await run('set_engines', { entity: 'June', job: 'draw', engine: 'qwen-image' })
  const june = state.session.entities.find((one) => one.name === 'June')!
  assert(entitySetups(june).edit?.engine === 'krea2' && entitySetups(june).draw?.engine === 'qwen-image', JSON.stringify(june.pictures))
  assert(jobSetups(state.session).edit?.engine === 'qwen-image', 'the script\'s own choice is untouched')
  const place = await run('set_engines', { entity: 'Booth', job: 'bare', engine: 'krea2' })
  assert(place.ok === false && /character/.test(String(place.error)), JSON.stringify(place))
  const unknown = await run('set_engines', { job: 'draw', engine: 'no-such-engine' })
  assert(unknown.ok === false && /qwen-image/.test(String(unknown.error)), JSON.stringify(unknown))
})

test('set_engines video sets the preset by id or label, refuses an unknown one and keeps the video setup', async () => {
  const { state, run } = toolkit()
  const set = await run('set_engines', { job: 'video', preset: 'Final' })
  assert(set.ok === true && set.job === 'video' && set.preset === 'Final' && state.session.settings.preset === 'final', JSON.stringify(set))
  assert(state.session.settings.video?.frames === null && state.session.settings.video?.loras.length === 0, JSON.stringify(state.session.settings.video))
  const unknown = await run('set_engines', { job: 'video', preset: 'ultra' })
  assert(unknown.ok === false && /final/.test(String(unknown.error)), JSON.stringify(unknown))
  const empty = await run('set_engines', { job: 'video' })
  assert(empty.ok === false && /Nothing to change/.test(String(empty.error)), JSON.stringify(empty))
  assert(state.session.settings.preset === 'final', 'a refused call changes nothing')
})

/** A finished item of the fake store, for a shot. */
const itemFor = (kind: ScriptsItem['kind'], shot: string, label: string, extra: Partial<ScriptsItem> = {}): ScriptsItem => ({
  id: uuidv7(), kind, state: 'ready', label, rev: 1, error: null, media: null, for: { entity: null, appearance: null, drawing: null, view: null, shot, role: kind === 'frame' ? 'first' : null },
  recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...extra,
})

test('look on a shot with a chosen take gives its three frames and who should be in them; judge writes the verdict and says what to do', async () => {
  const { state, run, seen, context } = toolkit()
  await writeStory(run, STORY)
  const shot = state.session.shots[0]!
  const take = itemFor('take', shot.id, 'Shot 1 take 1', { media: { type: 'video' } as ScriptsItem['media'] })
  state.items.push(take)
  state.session = { ...state.session, shots: state.session.shots.map((one) => one.id === shot.id ? { ...one, chosenTake: take.id } : one) }
  for (const side of ['poster.jpg', 'middle.png', 'end.png']) state.sides.add(`${take.id}:${side}`)
  const looked = await run('look', { shot: 1 })
  assert(looked.ok === true && seen.images.length === 3 && Array.isArray(looked.shown) && looked.shown.length === 3, JSON.stringify(looked))
  // a take with its contact sheet shows the whole take on it and its last frame
  state.sides.add(`${take.id}:sheet.png`)
  const sheet = await run('look', { shot: 1 })
  assert(seen.images.length === 2 && /whole take/.test(String((sheet.shown as string[])[0])), JSON.stringify(sheet.shown))
  state.sides.delete(`${take.id}:sheet.png`)
  assert(looked.people === 1 && JSON.stringify(looked.who).includes('June') && Array.isArray(looked.check) && looked.check.length >= 5, JSON.stringify(looked))
  // a missing middle frame is skipped; with the first and last gone it falls back to the poster
  state.sides.delete(`${take.id}:middle.png`)
  assert((await run('look', { shot: 1 })).ok === true && seen.images.length === 2, 'a missing side is skipped')
  state.sides.clear(); state.sides.add(`${take.id}:poster.jpg`)
  await run('look', { shot: 1, what: 'take' })
  assert(seen.images.length === 1, 'the poster stands in')
  // a model that cannot see pictures gets the words and is told
  ;(context as unknown as { images: boolean }).images = false
  const blind = await run('look', { shot: 1 })
  assert(blind.ok === true && !seen.images.length && /cannot see/.test(String(blind.not_shown)) && blind.people === 1, JSON.stringify(blind))
  ;(context as unknown as { images: boolean }).images = true
  // an item by its label, a shot with nothing finished, and an unfinished item are refused with what to do
  assert((await run('look', { item: 'Shot 1 take 1' })).ok === true, 'an item by label')
  assert((await run('look', { shot: 2 })).ok === false, 'nothing finished to see')
  state.items.push(itemFor('frame', state.session.shots[1]!.id, 'Shot 2 first frame', { state: 'running' }))
  assert((await run('look', { item: 'Shot 2 first frame' })).ok === false, 'a running frame cannot be seen')

  const failed = await run('judge', { shot: 1, ok: false, problems: ['two women in the bed, the World has a man and a woman'] })
  assert(failed.ok === true && failed.verdict === 'failed' && /render\(shots=\[1\]\)/.test(String(failed.brief)) && /set_events/.test(String(failed.brief)), JSON.stringify(failed))
  const check = state.items.find((one) => one.id === take.id)!.check
  assert(check?.by === 'model' && check.ok === false && check.problems.length === 1 && check.at > 0, JSON.stringify(check))
  assert((await run('read_shot', { shot: 1 })).checked !== undefined && JSON.stringify((await run('read_shot', { shot: 1 })).checked).includes('two women'), 'read_shot reports the verdict')
  const bare = await run('judge', { shot: 1, ok: false })
  assert(bare.ok === false, 'a failure needs its problems')
  const minor = await run('judge', { shot: 1, ok: true, problems: ['June wears the uniform again; the slip is minor'], ends: 'June sits at the booth.' })
  assert(minor.ok === false && /fails/.test(String(minor.error)) && /ok=false/.test(String(minor.fix)), JSON.stringify(minor))
  const passed = await run('judge', { shot: 1, ok: true, ends: 'June sits at the booth, the cup in her right hand.' })
  assert(passed.ok === true && passed.verdict === 'passed' && state.items.find((one) => one.id === take.id)!.check?.ok === true, JSON.stringify(passed))
  assert((await run('judge', { item: 'Shot 2 first frame', ok: true })).ok === false, 'an item that is not ready is refused')
})

test('checks on, the State marks a take unchecked or failed and lists the shots still to look at; checks off, it marks none', async () => {
  const { state, run, services } = toolkit()
  await writeStory(run, STORY)
  const shot = state.session.shots[0]!
  const take = itemFor('take', shot.id, 'Shot 1 take 1')
  state.items.push(take)
  state.session = { ...state.session, shots: state.session.shots.map((one) => one.id === shot.id ? { ...one, chosenTake: take.id } : one) }
  const values = async () => profileValues(await services.plugins.own().scripts.service.view(), [], () => false, { area: 'shots', selection: [], detail: '', at: 1 }) as Record<string, string | null>
  let now = await values()
  assert(!/take unchecked/.test(String(now.scenes)) && now.unchecked === null && now.checks === null, JSON.stringify(now))
  state.session = { ...state.session, settings: { ...state.session.settings, checks: true } }
  now = await values()
  assert(now.checks === 'on')
  assert(/take unchecked/.test(String(now.scenes)) && /Shot 1 "Walk": take/.test(String(now.unchecked)) && /\[no soundscape\]/.test(String(now.scenes)), JSON.stringify(now))
  await run('judge', { shot: 1, ok: false, problems: ['a second woman'] })
  now = await values()
  assert(/take failed its check: a second woman/.test(String(now.scenes)) && now.unchecked === null, JSON.stringify(now))
  await run('judge', { shot: 1, ok: true, ends: 'June sits at the booth, the cup in her right hand.' })
  now = await values()
  assert(!/take (unchecked|failed)/.test(String(now.scenes)), String(now.scenes))
})

test('add_scene keeps a scene\'s sound and the State marks scenes without one; set_scene writes it', async () => {
  const { state, run, services } = toolkit()
  await writeStory(run, { ...STORY, scenes: [] })
  const done = await run('add_scene', { ...STORY.scenes[0]!, sound: 'Cup on saucer, then the diner hum.' })
  assert(done.ok === true && state.session.scenes[0]!.sound === 'Cup on saucer, then the diner hum.', JSON.stringify(done))
  const next = await run('add_scene', { ...STORY.scenes[0]!, title: 'The wait' })
  assert(next.ok === true && state.session.scenes.length === 2 && !state.session.scenes[1]!.sound, JSON.stringify(next))
  const values = async () => profileValues(await services.plugins.own().scripts.service.view(), [], () => false, { area: 'shots', selection: [], detail: '', at: 1 }) as Record<string, string | null>
  let now = await values()
  assert(/Scene 2 "The wait"[^\n]*\[no soundscape\]/.test(String(now.scenes)) && !/Scene 1 "The call"[^\n]*\[no soundscape\]/.test(String(now.scenes)), String(now.scenes))
  const set = await run('set_scene', { scene: 2, sound: 'Rain on glass.' })
  assert(set.ok === true && state.session.scenes[1]!.sound === 'Rain on glass.', JSON.stringify(set))
  const added = await run('add_scene', { title: 'Third', place: 'Booth', sound: 'Quiet hum.', present: ['June'] })
  assert(added.ok === true && state.session.scenes[2]!.sound === 'Quiet hum.', JSON.stringify(added))
  now = await values()
  assert(!/\[no soundscape\]/.test(String(now.scenes)), String(now.scenes))
})

test('set_events on a two-person continuous shot that names one person answers a Context problem', async () => {
  const { run } = toolkit()
  await writeStory(run, {
    logline: 'Lena and Marco.',
    entities: [
      { name: 'Lena', kind: 'character', age: 29, card: 'A woman of 29.' },
      { name: 'Marco', kind: 'character', age: 31, card: 'A man of 31.' },
      { name: 'Hall', kind: 'place', card: 'A hallway.' },
    ],
    scenes: [{
      title: 'Home', place: 'Hall', prose: 'They stand.', present: ['Lena', 'Marco'], start: [{ entity: 'Lena', posture: 'standing' }, { entity: 'Marco', posture: 'standing' }],
      shots: [{ seconds: 6, events: [{ subject: 'Lena', verb: 'other', text: 'Lena and Marco stand close.' }] }, { seconds: 6, events: [{ subject: 'Lena', verb: 'other', text: 'Lena and Marco kiss.' }] }],
    }],
  })
  await run('set_flow', { flow: 'continuous' })
  const named = await run('set_events', { shot: 2, events: [{ subject: 'Lena', verb: 'other', text: 'Lena climbs on top and kisses him.' }] })
  const problems = named.problems as { level: string; problem: string }[]
  assert(named.ok === true && problems.some((one) => one.level === 'warning' && /^Context: shot 2 names only Lena/.test(one.problem)), JSON.stringify(named))
  const both = await run('set_events', { shot: 2, events: [{ subject: 'Lena', verb: 'other', text: 'Lena lies on top of Marco, who lies on his back.' }] })
  assert(!((both.problems ?? []) as { problem: string }[]).some((one) => /^Context:/.test(one.problem)), JSON.stringify(both))
})

test('a shot\'s sound is written by add_scene, add_shot and set_shot; a shot with no sound and no lines is warned and marked in the State; voices lists each character', async () => {
  const { state, run, services } = toolkit()
  const [done] = await writeStory(run, { ...STORY, scenes: [{ ...STORY.scenes[0]!, shots: [{ ...STORY.scenes[0]!.shots[0]!, sound: 'Boots on tile, then a door chime.' }, STORY.scenes[0]!.shots[1]!] }] })
  assert(done!.ok === true && state.session.shots[0]!.sound === 'Boots on tile, then a door chime.', JSON.stringify(done))
  const { soundProblems } = await import('../../src/plugins/video/scripts/domain/derive.ts')
  const problems = soundProblems(state.session)
  assert(problems.some((one) => /^Sound: shot 2/.test(one.message)) && !problems.some((one) => /^Sound: shot 1/.test(one.message)), JSON.stringify(problems))
  const values = async () => profileValues(await services.plugins.own().scripts.service.view(), [], () => false, { area: 'shots', selection: [], detail: '', at: 1 }) as Record<string, string | null>
  let now = await values()
  assert(/Shot 2 "Sit".*\[no sound\]/.test(String(now.scenes)) && !/Shot 1 "Walk".*\[no sound\]/.test(String(now.scenes)), String(now.scenes))
  assert(/June: Low and calm\./.test(String(now.voices)), String(now.voices))
  const set = await run('set_shot', { shot: 2, sound: 'A chair scrapes, then a long exhale.' })
  assert(set.ok === true && state.session.shots[1]!.sound === 'A chair scrapes, then a long exhale.', JSON.stringify(set))
  assert(!((set.problems ?? []) as { problem: string }[]).some((one) => /^Sound:/.test(one.problem)), JSON.stringify(set))
  now = await values()
  assert(!/\[no sound\]/.test(String(now.scenes)), String(now.scenes))
  const added = await run('add_shot', { scene: 1, seconds: 4, sound: 'Rain on glass.', events: [{ subject: 'June', verb: 'look-at', object: 'Cup' }] })
  assert(added.ok === true && state.session.shots[2]!.sound === 'Rain on glass.', JSON.stringify(added))
  const shot = await run('read_shot', { shot: 3 })
  assert(shot.sound === 'Rain on glass.' && 'soundscape' in shot, JSON.stringify(shot))
})

test('plan writes steps, marks the first done and the next open one; note adds and removes; the State shows both', async () => {
  const { state, run, services } = toolkit()
  const values = async () => profileValues(await services.plugins.own().scripts.service.view(), [], () => false, { area: 'shots', selection: [], detail: '', at: 1 }) as Record<string, string | null>
  const empty = await run('plan', {})
  assert(empty.ok === true && (empty.plan as string[]).length === 0 && empty.next === null && (await values()).plan === null, JSON.stringify(empty))
  const set = await run('plan', { steps: ['Write the World', 'Write scene 1', 'Write scene 2'] })
  assert(set.ok === true && (set.plan as string[]).length === 3 && String((set.plan as string[])[0]).startsWith('1. [next]') && state.session.memory?.plan.length === 3, JSON.stringify(set))
  const marked = await run('plan', { done: [1] })
  assert(marked.ok === true && state.session.memory?.plan[0]!.done === true && !state.session.memory?.plan[1]!.done, JSON.stringify(marked))
  assert((marked.plan as string[]).join('|') === '1. [done] Write the World|2. [next] Write scene 1|3. [ ] Write scene 2' && marked.next === 'Step 2: Write scene 1', JSON.stringify(marked))
  assert((await values()).plan === (marked.plan as string[]).join('\n'), String((await values()).plan))
  const stray = await run('plan', { done: [9] })
  assert(stray.ok === true && (stray.notes as string[]).some((note) => /no step 9/.test(note)), JSON.stringify(stray))
  const added = await run('plan', { add: ['Draw the World'], remove: [3] })
  assert((added.plan as string[]).length === 3 && /Draw the World/.test(String((added.plan as string[])[2])), JSON.stringify(added))

  const one = await run('note', { text: 'June is the woman in the green coat.' })
  assert(one.ok === true && (one.notes as string[]).join('|') === '1. June is the woman in the green coat.', JSON.stringify(one))
  const two = await run('note', { notes: ['Marco is her brother.', 'Keep it to one night.'] })
  assert((two.notes as string[]).length === 3, JSON.stringify(two))
  const gone = await run('note', { remove: [2] })
  assert((gone.notes as string[]).join('|') === '1. June is the woman in the green coat.|2. Keep it to one night.', JSON.stringify(gone))
  assert((await values()).notes === (gone.notes as string[]).join('\n'), String((await values()).notes))
})

test('add_entity with several entities saves the ones that work and lists the broken one; a name the World has is updated and kept', async () => {
  const { state, run } = toolkit()
  const many = await run('add_entity', {
    entities: [
      { kind: 'character', name: 'June', age: 34, card: 'A woman in her thirties.', voice: 'Low and calm.' },
      { kind: 'wombat', name: 'Bad@Name', card: 'A name the World cannot hold.' },
      { kind: 'object', name: 'Cup', card: 'A white ceramic cup.' },
    ],
  })
  assert(many.ok === true && JSON.stringify(many.added) === '["June","Cup"]' && state.session.entities.length === 2, JSON.stringify(many))
  const broken = many.not_added as { name: string; error: string }[]
  assert(broken.length === 1 && broken[0]!.name === 'Bad@Name' && broken[0]!.error.length > 0, JSON.stringify(many.not_added))
  const again = await run('add_entity', { kind: 'character', name: 'june', card: 'A woman of 34, short dark hair.', age: 35 })
  const june = state.session.entities.find((one) => one.name === 'June')!
  assert(again.ok === true && JSON.stringify(again.kept) === '["June"]' && state.session.entities.length === 2 && june.card === 'A woman of 34, short dark hair.' && june.age === 35, JSON.stringify(again))
})

test('add_shot with shots puts them in order, clamps seconds, maps verb words and adds an unknown subject as a character', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  await run('add_scene', { title: 'The wait', place: 'Booth', prose: 'June waits.', present: ['June', 'Cup'], start: [{ entity: 'June', zone: 'Window seat', posture: 'standing' }] })
  const many = await run('add_shot', {
    scene: 2, shots: [
      { name: 'Glance', seconds: 3, events: [{ subject: 'June', verb: 'look-at', object: 'Cup' }] },
      { name: 'Settle', seconds: 30, events: [{ subject: 'June', verb: 'sits down', to: 'Window seat' }] },
      { name: 'Kiss', seconds: 3, events: [{ subject: 'June', verb: 'kisses', object: 'Cup' }] },
    ],
  })
  assert(many.ok === true && JSON.stringify(many.added) === '[3,4,5]' && Array.isArray(many.now) && state.session.shots.length === 5, JSON.stringify(many))
  assert(['Glance', 'Settle', 'Kiss'].join() === state.session.shots.slice(2).map((one) => one.name).join(), 'the shots go in order')
  const settle = state.session.shots[3]!
  assert(settle.seconds < 30 && (many.notes as string[]).some((note) => /over the longest a shot runs/.test(note)), JSON.stringify([settle.seconds, many.notes]))
  const sit = settle.events[0]!
  assert(sit.kind === 'action' && sit.verb === 'sit', JSON.stringify(sit))
  const kiss = state.session.shots[4]!.events[0]!
  assert(kiss.kind === 'action' && kiss.verb === 'other' && /kisses/.test(kiss.text) && (many.notes as string[]).some((note) => /"kisses" is read as other/.test(note)), JSON.stringify([kiss, many.notes]))
  const stranger = await run('add_shot', { scene: 2, shots: [{ seconds: 4, events: [{ subject: 'Marco', verb: 'stand' }] }] })
  assert(stranger.ok === true && state.session.entities.some((one) => one.name === 'Marco' && one.kind === 'character') && (stranger.notes as string[]).some((note) => /Added Marco/.test(note)), JSON.stringify(stranger))
})

test('a shot with nothing happening is not done, and a told posture, a garment by what it is and a camera subject are read right', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  await run('add_entity', { entities: [{ kind: 'outfit', name: "June's steel bra", card: 'A steel bra.' }, { kind: 'outfit', name: "June's steel belt", card: 'A steel belt.' }] })
  await run('add_scene', { title: 'Late', place: 'Booth', prose: 'June alone.', present: ['June'], start: [{ entity: 'June', zone: 'Window seat', posture: 'standing', wearing: ["June's steel bra", "June's steel belt"] }] })
  // shots written with sound and camera but no events are flagged, never done
  const empty = await run('add_shot', { scene: 2, shots: [{ name: 'Nothing', seconds: 4, sound: 'Rain.' }] })
  assert(empty.ok === true && empty.done === false && (empty.notes as string[]).some((note) => /nothing happening yet/.test(note)), JSON.stringify(empty))
  // the words open with the subject and say how she ends up: kneeling; the camera is never a character
  const told = await run('add_shot', { scene: 2, shots: [{ seconds: 6, events: [
    { subject: 'June', verb: 'other', text: 'June kneels on the booth seat, hands on the glass, while the rain runs down it' },
    { subject: 'Camera', verb: 'other', text: 'The camera pushes in slowly' },
  ] }] })
  const ends = (told.now as string[]).join(' ')
  assert(/June kneels/.test(ends), ends)
  assert(!state.session.entities.some((one) => one.name === 'Camera') && (told.notes as string[]).some((note) => /not someone in the scene/.test(note)), JSON.stringify(told.notes))
  // "the steel belt" is the belt only: the bra it shares a word with stays on
  await run('add_shot', { scene: 2, shots: [{ seconds: 6, events: [{ subject: 'June', verb: 'take-off', text: 'June unlocks the steel belt and lets it drop' }] }] })
  const last = state.session.shots[state.session.shots.length - 1]!
  const offs = last.events.filter((event) => event.kind === 'action' && event.verb === 'take-off').map((event) => event.kind === 'action' ? state.session.entities.find((one) => one.id === event.object)?.name : null)
  assert(JSON.stringify(offs) === JSON.stringify(["June's steel belt"]), JSON.stringify(offs))
})

test('plan and note take one text of numbered lines whole, never split at its commas', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  const planned = await run('plan', { steps: '1. The World: June, her coat, the booth\n2. Scene 1: the call, shots 1 to 4' })
  assert(planned.ok === true && state.session.memory?.plan.length === 2 && state.session.memory.plan[0]!.text === 'The World: June, her coat, the booth', JSON.stringify(state.session.memory))
  await run('note', { notes: 'June sits by the window, facing the door' })
  assert(state.session.memory?.notes.length === 1 && state.session.memory.notes[0]!.text === 'June sits by the window, facing the door', JSON.stringify(state.session.memory?.notes))
})

test('loras lists another image engine\'s installed LoRAs by engine', async () => {
  const { run } = toolkit()
  await writeStory(run, STORY)
  const wrong = await run('loras', { kind: 'picture', engine: 'no-such-engine' })
  assert(wrong.ok === false && /There is no image engine/.test(String(wrong.error)), JSON.stringify(wrong))
})

test('add_scene adds an unknown person in present as a character, and a start entry for someone not in present adds them', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  const scene = await run('add_scene', { title: 'The street', place: 'Street', present: ['June', 'Marco'], start: [{ entity: 'Ana', posture: 'standing' }] })
  assert(scene.ok === true && scene.scene === 2, JSON.stringify(scene))
  const named = (name: string) => state.session.entities.find((one) => one.name === name)
  assert(named('Marco')?.kind === 'character' && named('Ana')?.kind === 'character' && named('Street')?.kind === 'place', JSON.stringify(state.session.entities.map((one) => [one.name, one.kind])))
  const present = state.session.scenes[1]!.present
  assert(present.includes(named('Marco')!.id) && present.includes(named('Ana')!.id), 'both are present')
  const notes = scene.notes as string[]
  assert(notes.some((note) => /Added Marco/.test(note)) && notes.some((note) => /Ana is in the scene's start/.test(note)), JSON.stringify(notes))
  assert(JSON.stringify(scene.added).includes('Marco') && JSON.stringify(scene.added).includes('Ana'), JSON.stringify(scene.added))
})

test('the State world names a character\'s age and card words, and scenes has Starts and Ends lines and the shot\'s event words', async () => {
  const { run, services } = toolkit()
  await writeStory(run, STORY)
  const values = profileValues(await services.plugins.own().scripts.service.view(), [], () => false, { area: 'shots', selection: [], detail: '', at: 1 }) as Record<string, string | null>
  assert(/- June, 34: A woman in her thirties, short dark hair\./.test(String(values.world)), String(values.world))
  assert(/- Booth: A diner booth by the window\. \| zones: Window seat, Counter/.test(String(values.world)), String(values.world))
  const scenes = String(values.scenes)
  assert(/\n {2}Starts: .*June/.test(scenes) && /\n {2}Ends: .*June/.test(scenes), scenes)
  assert(/Shot 1 "Walk"/.test(scenes) && /June \(quietly\): "Is anyone here\?"/.test(scenes), scenes)
})

test('a take-off whose words only fasten the thing is told in words; a put-on whose words take it off likewise', async () => {
  const { state, run } = toolkit()
  await writeStory(run, STORY)
  assert((await run('add_entity', { kind: 'outfit', name: "June's white helmet", card: 'A white bicycle helmet.' })).ok === true)
  assert((await run('set_start', { scene: 1, entity: 'June', wearing: ["June's white helmet"] })).ok === true)
  const fastened = await run('add_shot', { scene: 1, events: [{ subject: 'June', verb: 'take-off', object: "June's white helmet", text: "June fastens the helmet's chin strap under her jaw with both hands." }] })
  const shot = state.session.shots.at(-1)!
  const event = shot.events[0]!
  assert(fastened.ok === true && event.kind === 'action' && event.verb === 'other' && JSON.stringify(fastened).includes('takes nothing off'), JSON.stringify(fastened))
  const off = await run('add_shot', { scene: 1, events: [{ subject: 'June', verb: 'put-on', object: "June's white helmet", text: 'June pulls off her helmet.' }] })
  const offEvent = state.session.shots.at(-1)!.events[0]!
  assert(off.ok === true && offEvent.kind === 'action' && offEvent.verb === 'other', JSON.stringify(state.session.shots.at(-1)!.events))
})

test('in the turn that starts a drive the making tools queue nothing', async () => {
  const { run } = toolkit()
  await writeStory(run, STORY)
  assert((await run('drive', { goal: 'Make it' })).ok === true)
  const draw = await run('draw', { entity: 'June' })
  const render = await run('render', { shots: [1] })
  assert(draw.ok === true && draw.queued === 0 && /The drive makes this/.test(String(draw.note)) && render.queued === 0, JSON.stringify([draw, render]))
})

test('set_engines video sets the canvas from H3\'s aspects or an exact size, and says takes made before are out of date', async () => {
  const { state, run } = toolkit()
  const full = await run('set_engines', { job: 'video', preset: 'final', canvas: '16:9 full' })
  assert(full.ok === true && state.session.settings.canvas.width === 1344 && state.session.settings.canvas.height === 768 && state.session.settings.preset === 'final', JSON.stringify(full))
  assert(/1344×768 \(16:9 Full\)/.test(String(full.canvas)) && /out of date/.test(String(full.brief)), JSON.stringify(full))
  const tall = await run('set_engines', { job: 'video', canvas: '9:16' })
  assert(tall.ok === true && state.session.settings.canvas.width === 704 && state.session.settings.canvas.height === 1216, JSON.stringify(state.session.settings.canvas))
  const wrong = await run('set_engines', { job: 'video', canvas: '1920x1080' })
  assert(wrong.ok === false && state.session.settings.canvas.height === 1216, JSON.stringify(wrong))
})

test('plan keeps the outline of the whole story; the size the user asked for is read in code and holds the outline to it', async () => {
  const { state, run, context, services } = toolkit()
  ;(context as { request: string }).request = 'Write a 3 scene story about June, about a minute long.'
  const short = await run('plan', { steps: ['The World', 'Scene 1'], scenes: [{ title: 'The call', what: 'June waits for a call.' }] })
  assert(short.ok === false && /3 scenes/.test(String(short.error)), JSON.stringify(short))
  const scenes = [{ title: 'The call', what: 'June waits.' }, { title: 'The street', what: 'She walks out.' }, { title: 'Dawn', what: 'She sees him.' }]
  const planned = await run('plan', { steps: ['The World', 'Scene 1'], scenes })
  assert(planned.ok === true && (planned.outline as string[]).join('|') === '1. [to write] The call: June waits.|2. [to write] The street: She walks out.|3. [to write] Dawn: She sees him.', JSON.stringify(planned))
  assert(planned.asked === 'The user asked for 3 scenes, 60 seconds.', JSON.stringify(planned))
  assert(state.session.memory?.asked?.scenes === 3 && state.session.memory.asked.seconds === 60 && state.session.memory.outline?.length === 3, JSON.stringify(state.session.memory))
  // a note keeps the outline and the size asked
  await run('note', { text: 'June is alone.' })
  assert(state.session.memory?.outline?.length === 3 && state.session.memory.asked?.scenes === 3, JSON.stringify(state.session.memory))
  const values = profileValues(await services.plugins.own().scripts.service.view(), [], () => false, { area: 'shots', selection: [], detail: '', at: 1 }) as Record<string, string | null>
  assert(values.asked === '3 scenes, 60 seconds' && String(values.outline).startsWith('1. [to write] The call'), JSON.stringify([values.asked, values.outline]))
})

test('a plan for a whole-script drive carries its outline', async () => {
  const { state, run } = toolkit()
  state.session = { ...state.session, drive: { goal: 'Make the story', until: 'takes', scenes: null, startedAt: 1, halted: null } }
  const bare = await run('plan', { steps: ['The World', 'Scene 1'] })
  assert(bare.ok === false && /outline/.test(String(bare.error)), JSON.stringify(bare))
})
