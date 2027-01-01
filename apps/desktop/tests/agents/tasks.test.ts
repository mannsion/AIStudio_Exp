import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import * as v from 'valibot'
import { imageSession } from '../../src/plugins/image-edit/make/server/agent/tools.ts'
import { pending } from '../../src/plugins/image-edit/make/server/agent/tasks.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import type { SessionTask, TaskSetupScore } from '../../src/plugins/image-edit/make/contracts/types.ts'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import type { AgentActivity } from '../../src/lib/agents/types.ts'
import type { JsonValue } from '../../src/server/agents/tools.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { TEST_POLICIES, testWorkspaceConfiguration } from '../support/settings.ts'
import { defaultInference, testDocs } from '../support/agent-docs.ts'
import { defaultStoredPicture } from '../../src/lib/pictures/carry.ts'

/**
 * The image agent's tasks (tasks.ts): a loop or learn call toward the goal or skill its session's last task had carries
 * that task on (its images, best and scoreboard), a loop without a goal carries on the last loop's goal or else works
 * toward the request's own words (never what the session started with), and a running
 * task that the model stops early is noted firmly as unfinished.
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** Smallest complete PNG (1×1), as base64: a finished image a task can name as its best. */
const PNG_BASE64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='

const SDXL = 'sdxl'

async function fixture(concept: string) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-tasks-test-'))
  const images = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
  const session = await images.create({ name: 'Rangers', engine: SDXL, concept })
  // a finished image the tasks can name as their best or last
  const { imageId } = await images.addPicture(session.id, { png: Uint8Array.from(atob(PNG_BASE64), (c) => c.charCodeAt(0)), label: 'rated.png', picture: defaultStoredPicture('derived') })
  const activity: AgentActivity[] = []
  const services = { plugins: { owner: 'image-edit', own: () => ({ make: { images, scratchJobs: {} } }) } }
  const context = {
    sessionId: 'image-scratchpad:t', ownerId: session.id, messageId: crypto.randomUUID(), request: 'Make 4 more elf rangers.', model: 'test / vision',
    catalog: testDocs.catalog, policies: TEST_POLICIES, signal: new AbortController().signal, calls: new Map(), toolCalls: 0, resultTokens: 0, runs: 0,
    unfinished: new Set(), tools: new Map(), toolsets: ['image-session'], ask: async () => '{"score": 5}',
    record: (item: Omit<AgentActivity, 'id' | 'at'>) => { const id = crypto.randomUUID(); activity.push({ ...item, id, at: Date.now() }); return id },
    update: (id: string, patch: Partial<AgentActivity>) => { Object.assign(activity.find((item) => item.id === id)!, patch) },
    profileId: 'image-scratchpad', subject: { kind: 'image-session', id: session.id }, services,
    imageInference: defaultInference(), images: true, docs: testDocs,
  } as unknown as ToolsetContext
  imageSession.register!(context)
  let call = 0
  const tool = (name: string, data: Record<string, unknown>) => {
    const found = context.tools.get(name)!
    return found.run({ data: v.parse(found.input, data), toolCallId: `call-${++call}` }).then((result) => result.output as Record<string, JsonValue>)
  }
  return { context, images, session, imageId, tool, close: () => rm(root, { recursive: true, force: true }) }
}

const setup = (images: number, best: number): TaskSetupScore => ({ key: 'sdxl|nova', label: 'Nova', engine: 'sdxl', model: 'sdxl/nova.safetensors', images, best, mean: 7, last: 7, stale: 2 })

test('a loop toward the goal the last task had carries on: its images, best and scoreboard carry over, and a count means that many more', async () => {
  const f = await fixture('elf ranger character concepts')
  try {
    const goal = 'elf ranger character concepts'
    const last: SessionTask = {
      kind: 'loop', count: 3, done: 3, goal, rate: true, best: { score: 8, image: f.imageId }, last: { score: 7, image: f.imageId }, stale: 2,
      setups: [setup(3, 8)], startedAt: Date.now() - 1000,
    }
    // the task ended with its turn: it is kept as the session's last task
    await f.images.finishTask(f.session.id, last)
    const started = await f.tool('loop', { count: 2 })
    assert(started.ok === true && String(started.resumed).includes('Carried on from the loop toward'), JSON.stringify(started))
    const task = (await f.images.get(f.session.id))!.task
    assert(task?.kind === 'loop' && task.goal === goal, JSON.stringify(task))
    assert(task.done === 3 && task.count === 5, `two more on top of the three made: ${task.done} of ${task.count}`)
    assert(task.best?.score === 8 && task.best.image === f.imageId, 'the best image carries over')
    assert(task.setups?.length === 1 && task.setups[0].images === 3 && task.setups[0].best === 8 && task.stale === 2, JSON.stringify(task.setups))
    assert(started.count === 5, JSON.stringify(started))
  } finally { await f.close() }
})

test('a loop toward a different goal than the last task starts fresh', async () => {
  const f = await fixture('elf ranger character concepts')
  try {
    await f.images.finishTask(f.session.id, { kind: 'loop', count: 3, done: 3, goal: 'elf ranger character concepts', rate: true, best: { score: 8, image: f.imageId }, last: null, stale: 0, setups: [], startedAt: 1 })
    const started = await f.tool('loop', { count: 2, goal: 'mecha pilots in armour' })
    assert(started.ok === true && started.resumed === undefined, JSON.stringify(started))
    const task = (await f.images.get(f.session.id))!.task
    assert(task?.kind === 'loop' && task.done === 0 && task.count === 2 && task.best === null, JSON.stringify(task))
  } finally { await f.close() }
})

test('a loop without a goal works toward this request, not what the session started with', async () => {
  const f = await fixture('mecha pilots in armour, painterly')
  try {
    const started = await f.tool('loop', {})
    assert(started.ok === true && started.goal === 'Make 4 more elf rangers.' && started.count === 'endless, until the user stops it', JSON.stringify(started))
    const task = (await f.images.get(f.session.id))!.task
    assert(task?.kind === 'loop' && task.goal === 'Make 4 more elf rangers.' && task.count === null, JSON.stringify(task))
  } finally { await f.close() }
})

test('a loop with neither a goal, a last loop nor words of its request answers ok:false and starts nothing', async () => {
  const f = await fixture('mecha pilots in armour')
  try {
    ;(f.context as { request: string }).request = ' '
    const started = await f.tool('loop', { count: 2 })
    assert(started.ok === false && String(started.error).includes('Say what the loop works toward'), JSON.stringify(started))
    assert((await f.images.get(f.session.id))!.task == null, 'no task was started')
  } finally { await f.close() }
})

test('a learn call toward the skill the last task learned resumes its attempts and best', async () => {
  const f = await fixture('pilot suits')
  try {
    await f.images.finishTask(f.session.id, {
      kind: 'learn', skill: 'pilot suit', target: 8, mode: 'manual', scope: { engine: 'sdxl', families: [], subjects: [] }, attempts: 2,
      best: { score: 6, image: f.imageId }, last: { score: 5, image: f.imageId }, awaiting: null, stale: 1, setups: [setup(2, 6)], startedAt: 1,
    })
    const learning = await f.tool('learn', { skill: 'pilot suit', target: 8, mode: 'manual' })
    assert(learning.ok === true && String(learning.resumed).includes('Carried on from learning'), JSON.stringify(learning))
    const task = (await f.images.get(f.session.id))!.task
    assert(task?.kind === 'learn' && task.attempts === 2 && task.best?.score === 6 && task.stale === 1, JSON.stringify(task))
  } finally { await f.close() }
})

test('pending says a running learn task is not finished, and firmly: do not answer yet', async () => {
  const f = await fixture('pilot suits')
  try {
    await f.images.setTask(f.session.id, {
      kind: 'learn', skill: 'pilot suit', target: 8, mode: 'auto', scope: { engine: 'sdxl', families: [], subjects: [] }, attempts: 2,
      best: { score: 6, image: f.imageId }, last: { score: 5, image: f.imageId }, awaiting: null, startedAt: 1,
    })
    const note = await pending(f.context)
    assert(note?.includes('Do not answer yet') && note.includes('pilot suit') && note.includes('attempt 3'), String(note))
  } finally { await f.close() }
})

test('pending says a running loop is not finished, and firmly: do not answer yet', async () => {
  const f = await fixture('elf rangers')
  try {
    await f.tool('loop', { count: 4 })
    const note = await pending(f.context)
    assert(note?.includes('The loop is not finished: 0 of 4 made') && note.includes('Do not answer yet'), String(note))
    assert(await pending({ ...f.context, ownerId: crypto.randomUUID() } as ToolsetContext) === null, 'a session with no task has no note')
  } finally { await f.close() }
})

test('a loop is endless unless the user names a count: a count the model picks by itself is ignored', async () => {
  const f = await fixture('elf rangers')
  try {
    ;(f.context as { request: string }).request = 'loop elf rangers until I stop you'
    await f.tool('loop', { count: 10 })
    const task = (await f.images.get(f.session.id))!.task
    assert(task?.kind === 'loop' && task.count === null, JSON.stringify(task))
  } finally { await f.close() }
})
