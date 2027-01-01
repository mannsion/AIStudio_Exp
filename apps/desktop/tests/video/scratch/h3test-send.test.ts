import { test } from 'bun:test'
import { createVideoH3TestServer } from '../../../src/plugins/video/server/h3test-capability.ts'
import type { MediaItem, ScratchSession } from '../../../src/plugins/video/scratch/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** A fake service that records what the send asks of it. */
function fake(options: { failOn?: number } = {}) {
  const calls: string[] = []
  let imported = 0
  const rows: { id: string }[] = [{ id: 'r1' }]
  const service = {
    create: async (input: { name?: string; kind?: string }) => { calls.push(`create:${input.kind}:${input.name}`); return { id: 's1', rows: [{ id: 'r1' }] } as unknown as ScratchSession },
    remove: async (id: string) => { calls.push(`remove:${id}`) },
    importPictures: async (_id: string, refs: readonly { ref: string }[]) => {
      imported++
      if (imported === options.failOn) throw new Error('gone')
      return refs.map((ref) => ({ id: `m-${ref.ref}`, label: 'Same' }) as MediaItem)
    },
    change: async (_id: string, change: { kind: string; seconds?: number; recipe?: string; rowId?: string }) => {
      if (change.kind === 'addRow') rows.push({ id: `r${rows.length + 1}` })
      calls.push(`change:${change.kind}${change.seconds ? `:${change.seconds}` : ''}${change.rowId ? `:${change.rowId}` : ''}`)
      return { id: 's1', rows: [...rows] } as unknown as ScratchSession
    },
    placeInRow: async (_id: string, _row: string, input: { media: string; role: string; options?: { name?: string } }) => {
      calls.push(`place:${input.role}:${input.media}:${input.options?.name ?? ''}`)
      return {} as ScratchSession
    },
  }
  return { service, calls }
}

test('send makes an H3Test session with the pictures as references in order, never a start frame', async () => {
  const { service, calls } = fake()
  const result = await createVideoH3TestServer(service, async () => {}, async () => null).send([{ ref: { source: 'a', ref: '1' }, label: 'A' }, { ref: { source: 'a', ref: '2' }, label: 'B' }], ' Shot ')
  assert(result.sessionId === 's1')
  assert(calls.join('|') === 'create:test:Shot|change:length:15|place:picture:m-1:Same|place:picture:m-2:Same 2', calls.join('|'))
})

test('send removes the session when a picture is gone, and refuses nothing or too many', async () => {
  const { service, calls } = fake({ failOn: 2 })
  const server = createVideoH3TestServer(service, async () => {}, async () => null)
  let failed = false
  await server.send([{ ref: { source: 'a', ref: '1' }, label: 'A' }, { ref: { source: 'a', ref: '2' }, label: 'B' }], 'X').catch(() => { failed = true })
  assert(failed && calls.at(-1) === 'remove:s1', calls.join('|'))
  const none = fake()
  assert(await createVideoH3TestServer(none.service, async () => {}, async () => null).send([], 'X').then(() => false, () => true))
  const many = Array.from({ length: 10 }, (_, at) => ({ ref: { source: 'a', ref: String(at) }, label: String(at) }))
  assert(await createVideoH3TestServer(none.service, async () => {}, async () => null).send(many, 'X').then(() => false, () => true) && !none.calls.length)
})

test('a batch with Auto makes one standalone video per picture at full length and starts an originals loop of that many', async () => {
  const { service, calls } = fake()
  const started: unknown[] = []
  const pictures = Array.from({ length: 12 }, (_, at) => ({ ref: { source: 'a', ref: String(at) }, label: `P${at}` }))
  await createVideoH3TestServer(service, async (_id, plan) => { started.push(plan) }, async (picture) => `made from ${picture.label}`)
    .send(pictures, 'Batch', { auto: true, recipe: 'fastest', mode: 'continue', instructions: 'slow moves', loras: [{ name: 'x', strength: null }] })
  assert(calls.filter((call) => call.startsWith('place:picture')).length === 12 && !calls.some((call) => call.startsWith('place:first')), calls.join('|'))
  assert(calls.filter((call) => call === 'change:addRow').length === 11 && calls.includes('change:recipe') && calls.includes('change:length:15'))
  const plan = started[0] as { shots: number; mode: string; goal: string; recipe: string; notes: Record<string, string> }
  // several pictures are originals whatever was asked, one video each
  assert(started.length === 1 && plan.shots === 12 && plan.mode === 'fresh' && plan.goal === 'slow moves' && plan.recipe === 'fastest', JSON.stringify(plan))
  assert(plan.notes.r1 === 'made from P0' && plan.notes.r12 === 'made from P11')
})

test('one picture with Auto may be carried on, endless, as instructed', async () => {
  const { service } = fake()
  const started: { shots: number | null; mode: string }[] = []
  await createVideoH3TestServer(service, async (_id, plan) => { started.push(plan) }, async () => null)
    .send([{ ref: { source: 'a', ref: '1' }, label: 'A' }], 'One', { auto: true, mode: 'continue', seconds: 8 })
  assert(started[0]?.mode === 'continue' && started[0].shots === null)
})
