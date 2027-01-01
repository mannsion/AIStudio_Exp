import { test } from 'bun:test'
import { deepStrictEqual, equal, match, ok } from 'node:assert/strict'
import * as v from 'valibot'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import { toolInput } from '../../src/server/agents/tool-arguments.ts'
import { clearAgentFocus, setAgentFocus } from '../../src/server/agents/focus.ts'
import { CHARACTER_TOOLS, LIBRARY_SUBJECT } from '../../src/plugins/characters/contracts/targets.ts'
import { type Character, type CharacterSummary, type LiveState, type Run, STAGES, type StageId } from '../../src/plugins/characters/contracts/types.ts'
import { newCharacter, summarize } from '../../src/plugins/characters/domain/character.ts'
import { frontOf, pickCharacter, recentCharacter } from '../../src/plugins/characters/server/agent/front.ts'
import { createCharactersToolset, type ToolsService } from '../../src/plugins/characters/server/agent/tools.ts'
import { libraryValues, summaryLine } from '../../src/plugins/characters/server/agent/words.ts'
import { focusOf } from '../../src/plugins/characters/client/agent/focus.ts'
import { testDocs } from '../support/agent-docs.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

/** Bit, the one agent of Characters: what he reads, where the user is, which character a tool means, and the tool that makes one. */

const WORKSPACE = '0190a0a0-0000-7000-8000-0000000000aa'
const badges = (patch: Partial<Record<StageId, CharacterSummary['stages'][StageId]>> = {}) => ({ ...Object.fromEntries(STAGES.map((stage) => [stage, 'empty'])), ...patch }) as CharacterSummary['stages']
const summary = (name: string, updatedAt: number, patch: Partial<Record<StageId, CharacterSummary['stages'][StageId]>> = {}): CharacterSummary => ({ id: `id-${name}`, name, updatedAt, stages: badges(patch), thumbnail: null })
const idle = (id: string): LiveState => ({ characterId: id, run: null, queued: [], preview: null })

test('the State lists the characters with how far each is, where the user is, what works anywhere and the character in front', () => {
  const list = [summary('Old', 1, { design: 'done' }), summary('Sukki', 9, { design: 'done', views: 'running', sculpt: 'queued' }), summary('Grak', 5, { design: 'done', views: 'failed', skeleton: 'stale' })]
  const sukki = newCharacter('id-Sukki', 'Sukki', { description: 'a tall adult woman with silver hair' }, 9)
  const live: LiveState = { ...idle('id-Sukki'), queued: [{ runId: 'r', stage: 'sculpt' }] }
  const values = libraryValues({
    list, engines: [{ id: 'qwen-image', label: 'Qwen-Image' }, { id: 'sdxl', label: 'SDXL' }],
    front: { character: sukki, live, open: true }, busy: [{ name: 'Sukki', live }],
    focus: { area: 'studio', selection: [{ kind: 'character', id: 'id-Sukki', label: 'Sukki' }], detail: 'The Skin stage is open in Sukki\'s studio.', at: 1 },
  })
  equal(values.count, '3')
  deepStrictEqual(values.characters!.split('\n'), [
    '- Sukki: 1 of 10 stages done · working: Views · waiting: Sculpt · in front',
    '- Grak: 1 of 10 stages done · failed: Views · out of date: Skeleton',
    '- Old: 1 of 10 stages done',
  ])
  equal(values.front, 'Sukki')
  equal(values.front_open, 'yes')
  equal(values.busy, '- Sukki: waiting: Sculpt')
  match(values.page, /a character's studio\. Selected: character Sukki\./)
  equal(values.engines, '- qwen-image · Qwen-Image\n- sdxl · SDXL')
  // the profile's document reads exactly these values, for the library and for the character in front
  const state = testDocs.render('profiles/characters', 'State', values)
  match(state, /Characters in this workspace: 3\n- Sukki:/)
  match(state, /In front: "Sukki" \(the user has its studio open\)/)
  match(state, /Brief: a tall adult woman with silver hair/)
  match(state, /Working now:\n- Sukki: waiting: Sculpt/)
  match(testDocs.render('profiles/characters', 'Instructions', values), /Make Sukki/)
  // none in front: the library alone
  const home = libraryValues({ list, engines: [], front: null, busy: [], focus: null })
  const homeState = testDocs.render('profiles/characters', 'State', home)
  match(homeState, /No character is in front\./)
  match(homeState, /Nothing is selected on the page\./)
  ok(!/Stages:/.test(homeState))
  match(testDocs.render('profiles/characters', 'State', libraryValues({ list: [], engines: [], front: null, busy: [], focus: null })), /\(none yet\)/)
  equal(summaryLine(summary('New', 1)), '- New: 0 of 10 stages done')
})

test('the character in front is the open studio\'s, else the last made or spoken of; a named one wins; none or several is answered with the list', () => {
  const list = [summary('Sukki', 9), summary('Grak', 5)]
  const studio = (id: string) => ({ area: 'studio', selection: [{ kind: 'character', id, label: id }], detail: '', at: 1 })
  deepStrictEqual(frontOf(list, studio('id-Grak'), 'id-Sukki'), { id: 'id-Grak', open: true })
  deepStrictEqual(frontOf(list, { area: 'home', selection: [], detail: '', at: 1 }, 'id-Sukki'), { id: 'id-Sukki', open: false })
  deepStrictEqual(frontOf(list, null, 'id-Sukki'), { id: 'id-Sukki', open: false })
  // a studio of a deleted character, or a last one that is gone, is no front
  equal(frontOf(list, studio('id-Gone'), 'id-Gone'), null)
  equal(frontOf(list, null, null), null)
  equal(pickCharacter(list, undefined, { id: 'id-Grak', open: true }).name, 'Grak')
  equal(pickCharacter(list, ' sukki ', { id: 'id-Grak', open: true }).name, 'Sukki')
  equal(pickCharacter(list, 'id-Grak', null).name, 'Grak')
  equal(pickCharacter([list[0]!], undefined, null).name, 'Sukki')
  for (const [ref, why] of [[undefined, /No character is in front/], ['Nobody', /There is no character "Nobody"/]] as const) {
    let error: Error | null = null
    try { pickCharacter(list, ref, null) } catch (thrown) { error = thrown as Error }
    ok(error, `${ref}`)
    match(error!.message, why)
    match(error!.message, /- Sukki: 0 of 10 stages done \(id id-Sukki\)\n- Grak: 0 of 10 stages done \(id id-Grak\)/)
  }
  const twins = [summary('Twin', 1), { ...summary('Twin', 2), id: 'other' }]
  let twice: Error | null = null
  try { pickCharacter(twins, 'twin', null) } catch (thrown) { twice = thrown as Error }
  match(twice!.message, /More than one character is called "twin"/)
})

test('the page publishes where the user is: the Characters page, or a studio with the character and its stage', () => {
  deepStrictEqual(focusOf(null, undefined, null), { area: 'home', selection: [], detail: '' })
  deepStrictEqual(focusOf('c1', 'Sukki', 'skin'), { area: 'studio', selection: [{ kind: 'character', id: 'c1', label: 'Sukki' }], detail: 'The Skin stage is open in Sukki\'s studio.' })
  deepStrictEqual(focusOf('c1', undefined, null), { area: 'studio', selection: [{ kind: 'character', id: 'c1', label: 'c1' }], detail: '' })
})

/** The toolset over a fake service that keeps the characters it makes and the runs it is asked for. */
function toolkit(options: { existing?: string[]; failRun?: string; working?: boolean } = {}) {
  const made: Character[] = []
  const known = (options.existing ?? []).map((name, index) => newCharacter(`old-${index}`, name, { description: 'a tall woman' }, 1))
  const runs: { id: string; stage: StageId; through: StageId; by: string }[] = []
  const motionsAsked: Record<string, unknown>[][] = []
  const queuedMotions: Run[] = []
  const records: { kind: string; label: string; targetId?: string | null }[] = []
  const all = () => [...known, ...made]
  const service = {
    list: async () => all().map(summarize),
    get: async (id: string) => {
      const found = all().find((item) => item.id === id)!
      return queuedMotions.length ? { ...found, stages: { ...found.stages, motion: { runs: queuedMotions, picked: null } } } : found
    },
    live: async (id: string) => options.working ? { ...idle(id), queued: [{ runId: 'run-rig', stage: 'rig' as StageId }, ...queuedMotions.map((one) => ({ runId: one.id, stage: 'motion' as StageId }))] } : idle(id),
    create: async (input: { name: string; brief: Partial<Character['brief']> }, by: string) => {
      equal(by, 'bit')
      const character = newCharacter(`c${made.length + 1}`, input.name.trim(), input.brief, 10 + made.length)
      made.push(character)
      return character
    },
    run: async (id: string, stage: StageId, params: unknown, through: StageId, by: string, motions?: Record<string, unknown>[]) => {
      if (options.failRun) throw new Error(options.failRun)
      equal(params, undefined)
      runs.push({ id, stage, through, by })
      if (motions) {
        motionsAsked.push(motions)
        motions.forEach((motion, index) => queuedMotions.push({ id: `run-motion-${index + 1}`, stage: 'motion', status: 'queued', params: motion } as unknown as Run))
      }
      return { runIds: [...STAGES.slice(0, STAGES.indexOf(through) + 1).map((one) => `run-${one}`), ...(motions ?? []).map((_, index) => `run-motion-${index + 1}`)] }
    },
  } as unknown as ToolsService
  const toolset = createCharactersToolset(async () => service)
  const context = {
    subject: { kind: LIBRARY_SUBJECT, id: WORKSPACE }, docs: testDocs, catalog: TEST_CATALOG, policies: TEST_POLICIES, tools: new Map(), toolsets: [toolset.id], images: false, services: {},
    request: 'Make Sukki.', profileId: 'characters', sessionId: `characters:${WORKSPACE}`, ownerId: WORKSPACE, messageId: 'm1', model: 'test / test',
    signal: new AbortController().signal, calls: new Map(), toolCalls: 0, resultTokens: 0, runs: 0, unfinished: new Set(), imageInference: null,
    record: (activity: { kind: string; label: string }) => { records.push(activity); return 'a' }, update: () => {},
  } as unknown as ToolsetContext
  toolset.register!(context)
  recentCharacter.clear(WORKSPACE)
  clearAgentFocus(LIBRARY_SUBJECT, WORKSPACE)
  let calls = 0
  const run = async (name: string, args: Record<string, unknown>) => {
    const tool = context.tools.get(name)
    ok(tool, `${name} is offered`)
    const read = await toolInput(tool, args)
    if (!read.ok) throw new Error(read.error)
    return (await tool.run({ data: v.parse(tool.input, read.data), toolCallId: `call${calls++}` })).output as Record<string, unknown>
  }
  return { made, runs, motionsAsked, records, run, context, toolset }
}

const SUKKI = 'Sukki, a gorgeous young adult woman in her early twenties, about 20 years old. Busty and attractive with an hourglass figure: full breasts, narrow waist, wider hips, long legs. Soft oval face, large bright expressive eyes, small straight nose, full lips, smooth clear skin with a healthy glow. Long thick luxurious hair falling well past her shoulders in soft waves. Confident, warm, alluring presence. Simple fitted outfit: a dark cropped top and high-waisted shorts, small earrings. Clean simple studio background. (Added: build details.)'

test('Bit offers exactly the tools the catalog and the contract name, for the library, described by his toolset document', () => {
  const { context, toolset } = toolkit()
  deepStrictEqual([...context.tools.keys()], [...CHARACTER_TOOLS])
  const catalog = TEST_CATALOG.toolsets.find((item) => item.id === 'characters')!
  deepStrictEqual(Object.keys(catalog.tools), [...CHARACTER_TOOLS])
  deepStrictEqual(catalog.subjects, [LIBRARY_SUBJECT])
  const profile = TEST_CATALOG.agentProfiles.find((item) => item.id === 'characters')!
  equal(profile.subject, LIBRARY_SUBJECT)
  ok(!TEST_CATALOG.agentProfiles.some((item) => item.id === 'characters-home') && !TEST_CATALOG.toolsets.some((item) => item.id === 'characters-home'))
  match(context.tools.get('make_character')!.description, /design \(Design\), views \(Views\)/)
  match(context.tools.get('wait')!.description, /at most 120 seconds/)
  for (const name of CHARACTER_TOOLS.filter((one) => one !== 'make_character')) ok('character' in (context.tools.get(name)!.input as { entries: object }).entries, `${name} takes a character`)
  ok(toolset.pending && toolset.finish)
})

test('make_character makes the character from the user\'s words and runs every stage from the design through the rig', async () => {
  const { made, runs, records, run } = toolkit()
  const answer = await run('make_character', { name: ' Sukki ', description: SUKKI, style: 'clean sharp lineart, anime-styled CGI', height_cm: 170 })
  equal(answer.ok, true)
  equal(made.length, 1)
  equal(made[0]!.name, 'Sukki')
  // the brief holds the user's words as given
  const brief = made[0]!.brief
  equal(brief.description, SUKKI)
  equal(brief.style, 'clean sharp lineart, anime-styled CGI')
  equal(brief.heightCm, 170)
  equal(answer.studio, '/characters/c1')
  match(String(answer.next), /character="Sukki"/)
  // one chain, design through the rig, started by Bit
  deepStrictEqual(runs, [{ id: 'c1', stage: 'design', through: 'rig', by: 'bit' }])
  deepStrictEqual(answer.started, ['Design', 'Views', 'Sculpt', 'Skeleton', 'Muscle and fat', 'Skin', 'Paint', 'Hair', 'Rig'])
  deepStrictEqual(records.map((item) => item.kind), ['make-character', 'run-stage'])
})

test('after make_character the new character is the one in front: wait, runs and read_character follow it in the same turn, naming it', async () => {
  const world = toolkit({ existing: ['Grak'] })
  await world.run('make_character', { name: 'Sukki', description: 'A tall adult woman with silver hair' })
  const read = await world.run('read_character', {})
  equal(read.ok, true)
  equal(read.character, 'Sukki')
  const waited = await world.run('wait', {})
  equal(waited.character, 'Sukki')
  match(String(waited.note), /Nothing is waiting or working/)
  const runs = await world.run('runs', { stage: 'design' })
  equal(runs.character, 'Sukki')
  // a named character wins, and becomes the one spoken of last
  const grak = await world.run('read_character', { character: 'grak' })
  equal(grak.character, 'Grak')
  equal((await world.run('wait', {})).character, 'Grak')
  // an open studio is in front over the last spoken of; a name still wins
  setAgentFocus(LIBRARY_SUBJECT, WORKSPACE, { area: 'studio', selection: [{ kind: 'character', id: 'c1', label: 'Sukki' }], detail: '', at: Date.now() })
  equal((await world.run('read_character', {})).character, 'Sukki')
  equal((await world.run('read_character', { character: 'Grak' })).character, 'Grak')
  clearAgentFocus(LIBRARY_SUBJECT, WORKSPACE)
})

test('a tool with no character, none in front and several characters answers with the list and does nothing', async () => {
  const world = toolkit({ existing: ['Sukki', 'Grak'] })
  for (const [name, args] of [['read_character', {}], ['wait', {}], ['run_stage', { stage: 'design' }], ['set_brief', { style: 'clay' }], ['stop', {}], ['look', { stage: 'design' }]] as const) {
    const answer = await world.run(name, args)
    equal(answer.ok, false, name)
    match(String(answer.error), /No character is in front/, name)
    match(String(answer.error), /- Sukki: 0 of 10 stages done \(id old-0\)\n- Grak: 0 of 10 stages done \(id old-1\)/, name)
  }
  equal(world.runs.length, 0)
  const wrong = await world.run('read_character', { character: 'Mara' })
  equal(wrong.ok, false)
  match(String(wrong.error), /There is no character "Mara"/)
  // with one character only, it is the one meant
  const alone = toolkit({ existing: ['Sukki'] })
  equal((await alone.run('read_character', {})).character, 'Sukki')
  // with none at all
  const none = await toolkit().run('read_character', {})
  equal(none.ok, false)
  match(String(none.error), /There are no characters yet/)
})

test('a pending note keeps the turn on a character it made while its stages work, and ends with the request', async () => {
  const world = toolkit()
  equal(await world.toolset.pending!(world.context), null)
  await world.run('make_character', { name: 'Sukki', description: 'A tall adult woman with silver hair' })
  // nothing runs in the fake service: no note
  equal(await world.toolset.pending!(world.context), null)
  await world.toolset.finish!(world.context)
  equal(await world.toolset.pending!(world.context), null)
})

test('make_character stops at the stage asked for, or makes the character and runs nothing', async () => {
  const stopped = toolkit()
  const answer = await stopped.run('make_character', { name: 'Grak', description: 'A wiry green-skinned goblin man, bald, long pointed ears', through: 'Sculpt' })
  deepStrictEqual(stopped.runs, [{ id: 'c1', stage: 'design', through: 'sculpt', by: 'bit' }])
  deepStrictEqual(answer.started, ['Design', 'Views', 'Sculpt'])
  equal(answer.left_out, undefined)
  equal(answer.style_left_out, undefined)
  const quiet = toolkit()
  const none = await quiet.run('make_character', { name: 'Mara', description: 'An athletic woman with auburn hair', start: false })
  equal(none.ok, true)
  deepStrictEqual(none.started, [])
  equal(quiet.runs.length, 0)
  equal(quiet.made.length, 1)
  const wrong = await toolkit().run('make_character', { name: 'X', description: 'A tall woman', through: 'wings' })
  equal(wrong.ok, false)
  match(String(wrong.error), /There is no stage "wings"/)
  // a new character is made through the rig; Motion is given afterwards
  const moving = toolkit()
  const motion = await moving.run('make_character', { name: 'Y', description: 'A tall woman', through: 'motion' })
  equal(motion.ok, false)
  match(String(motion.error), /made through the rig/)
  equal(moving.made.length, 0)
})

test('make_character refuses before anything is made: a name taken, an empty description, an unknown engine', async () => {
  const world = toolkit({ existing: ['Sukki'] })
  const taken = await world.run('make_character', { name: 'sukki', description: 'A tall woman with red hair' })
  equal(taken.ok, false)
  match(String(taken.error), /already a character named "Sukki"/)
  for (const description of ['', '   ']) {
    const refused = await world.run('make_character', { name: 'Empty', description })
    equal(refused.ok, false, description)
    match(String(refused.error), /Describe the character/)
  }
  const engine = await world.run('make_character', { name: 'Eng', description: 'A tall woman', engine: 'not-an-engine' })
  equal(engine.ok, false)
  match(String(engine.error), /There is no image engine "not-an-engine"/)
  equal(world.made.length, 0)
  equal(world.runs.length, 0)
})

test('a character made whose stages did not start is said so, with where it is', async () => {
  const world = toolkit({ failRun: 'The engine is not set up.' })
  const answer = await world.run('make_character', { name: 'Sukki', description: 'A tall adult woman with silver hair' })
  equal(answer.ok, false)
  equal(answer.studio, '/characters/c1')
  deepStrictEqual(answer.started, [])
  match(String(answer.error), /made but its stages did not start: The engine is not set up\./)
  equal(world.made.length, 1)
})

const WALK = { words: 'walks forward and waves with the right hand', seconds: 6 }
const WAVE = { words: 'stands and waves hello with her right hand above her shoulder', seconds: 5, from: 'video-model' }

test('make_character with motions queues each after the rig in the order given, with the motion stage\'s own settings, and names them', async () => {
  const world = toolkit()
  const answer = await world.run('make_character', { name: 'Sukki', description: 'A tall adult woman with silver hair', motions: [WALK, { ...WAVE, seed: 42 }] })
  equal(answer.ok, true)
  deepStrictEqual(world.runs, [{ id: 'c1', stage: 'design', through: 'rig', by: 'bit' }])
  equal(world.motionsAsked.length, 1)
  deepStrictEqual(world.motionsAsked[0], [WALK, { ...WAVE, seed: '42' }])
  deepStrictEqual(answer.motions, [
    { run: 1, words: WALK.words, seconds: 6, from: 'kimodo' },
    { run: 2, words: WAVE.words, seconds: 5, from: 'video-model' },
  ])
  deepStrictEqual(answer.started, ['Design', 'Views', 'Sculpt', 'Skeleton', 'Muscle and fat', 'Skin', 'Paint', 'Hair', 'Rig'])
  match(String(answer.next), /then the motions in the order given/)
  match(world.records.find((item) => item.kind === 'run-stage')!.label, /and 2 motions/)
  // without motions nothing changes
  const plain = toolkit()
  const none = await plain.run('make_character', { name: 'Grak', description: 'A wiry goblin man, bald' })
  equal(none.motions, undefined)
  equal(plain.motionsAsked.length, 0)
})

test('a bad motion setting is refused before anything is made', async () => {
  const cases: [Record<string, unknown>, RegExp][] = [
    [{ motions: [WALK, { words: '' }] }, /Motion 2: Say what the character does/],
    [{ motions: [{ words: 'walks', seconds: 99 }] }, /Motion 1: Length must be between 1 and 30/],
    [{ motions: [{ words: 'walks', from: 'magic' }] }, /Motion 1: Make the motion with must be one of/],
    [{ motions: [{ words: 'walks', loop: true, from: 'video-model' }] }, /Motion 1: A seamless cycle is made by Kimodo/],
    [{ motions: [WALK], start: false }, /Motions follow the rig/],
    [{ motions: [WALK], through: 'sculpt' }, /Motions follow the rig/],
  ]
  for (const [extra, why] of cases) {
    const world = toolkit()
    const answer = await world.run('make_character', { name: 'Sukki', description: 'A tall adult woman with silver hair', ...extra })
    equal(answer.ok, false)
    match(String(answer.error), why)
    equal(world.made.length, 0)
    equal(world.runs.length, 0)
  }
  // at most six
  const world = toolkit()
  const many = await world.run('make_character', { name: 'Sukki', description: 'A tall adult woman with silver hair', motions: Array.from({ length: 7 }, () => WALK) }).catch((error: Error) => ({ ok: false, error: error.message }))
  equal(many.ok, false)
  equal(world.made.length, 0)
})

test('the pending note names the motions still to make, so Bit follows to the last', async () => {
  const world = toolkit({ working: true })
  await world.run('make_character', { name: 'Sukki', description: 'A tall adult woman with silver hair', motions: [WALK, WAVE] })
  const note = await world.toolset.pending!(world.context)
  ok(note, 'a note while the motions wait')
  match(note!, /motions to make: "walks forward and waves with the right hand" \(waiting\), "stands and waves hello with her right hand above her shoulder" \(waiting\)/)
  match(note!, /waiting: Rig, Motion, Motion/)
})
