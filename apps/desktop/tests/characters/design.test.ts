import { test } from 'bun:test'
import { deepStrictEqual, equal, ok, rejects } from 'node:assert/strict'
import type { StageContext } from '../../src/plugins/characters/contracts/runner.ts'
import type { Run } from '../../src/plugins/characters/contracts/types.ts'
import { newCharacter } from '../../src/plugins/characters/domain/character.ts'
import { design, designBackend } from '../../src/plugins/characters/server/stages/design.ts'
import { encodeRgba } from '../../src/server/cutout/raster.ts'

/** The design stage against fakes for its engine, picture runner and vision service: how many pictures it draws, and what a missed check does. */

const png = encodeRgba({ width: 4, height: 4, data: new Uint8Array(4 * 4 * 4).fill(200) })
// vision finds no figure and no face: every check of every picture misses
const NOTHING = { people: [], faces: [], image: { width: 4, height: 4 } }
const FITTED = { style: 'prose', negative: false, label: 'Fake', edits: true }
const SETUP = {
  choice: { engine: 'fake', model: '', preset: '', loras: [] },
  body: 'bare', fitted: FITTED, hair: { bald: false, words: 'long red hair' },
  words: { prompt: 'a body', negative: '' }, portrait: 'portrait words', hairPicture: 'hair words',
}

function fakeContext(brief = { description: 'A tall adult woman, green eyes, long red hair', style: 'realistic' }) {
  const written = new Map<string, Uint8Array>()
  const steps: string[] = []
  const run: Run = { id: 'r1', stage: 'design', status: 'running', by: 'user', createdAt: 1, startedAt: 1, endedAt: null, params: {}, from: {}, steps: [], files: [], metrics: [], gates: [], error: null }
  const context = {
    character: newCharacter('c1', 'Yuki', brief, 1), run, params: {}, workspaceId: 'ws', by: 'user', signal: new AbortController().signal,
    upstream: () => { throw new Error('no upstream') },
    write: (file: { path: string }, content: Uint8Array) => { written.set(file.path, content); return Promise.resolve({ ...file, bytes: content.byteLength }) },
    writeLive: () => Promise.resolve(),
    step(label: string) {
      steps.push(label)
      return { progress: () => {}, log: () => {}, job: () => {}, preview: () => {}, done: () => {} }
    },
  } as unknown as StageContext
  return { context, written, steps }
}

async function withFakes(body: (seen: { pictures: string[]; reads: number }) => Promise<void>, picture?: () => Promise<{ png: Uint8Array; result: unknown }>) {
  const seen = { pictures: [] as string[], reads: 0 }
  const real = { ...designBackend }
  designBackend.setup = (() => Promise.resolve(SETUP)) as unknown as typeof designBackend.setup
  designBackend.picture = ((_context: unknown, label: string) => { seen.pictures.push(label); return picture ? picture() : Promise.resolve({ png, result: {} }) }) as unknown as typeof designBackend.picture
  designBackend.analyze = () => { seen.reads++; return Promise.resolve(NOTHING as never) }
  try { await body(seen) } finally { Object.assign(designBackend, real) }
}

test('the design draws the body, the portrait and the hair picture once each, even when every check of each one misses', async () => {
  const { context, written, steps } = fakeContext()
  await withFakes(async (seen) => {
    const result = await design(context)
    deepStrictEqual(seen.pictures, ['Drawing the design', 'Drawing the portrait', 'Drawing the hair picture'], 'three pictures, one drawing each')
    equal(seen.reads, 3, 'each read once')
    ok(result.gates.length > 3 && result.gates.every((gate) => !gate.ok), 'the misses are recorded, not hidden')
    for (const prefix of ['design.', 'portrait.', 'hairPicture.']) ok(result.gates.some((gate) => gate.id.startsWith(prefix) || gate.id.startsWith(prefix.slice(0, -1))), `${prefix} checks are there`)
    ok(!result.metrics.some((metric) => /tries/.test(metric.id)), 'no tries are counted: there is one drawing')
    ok(!steps.some((label) => /again|try/i.test(label)), `no step draws again: ${steps.join(' | ')}`)
    ok(['concept.png', 'portrait.png', 'hair.png'].every((path) => written.has(path)), 'every picture stands')
    ok(![...written.keys()].some((path) => path.startsWith('rejected/')), 'no rejected drawings are kept')
  })
})

test('a brief with no hair draws the body and the portrait once and no hair picture, with the checks missed and the run not stopped', async () => {
  const { context } = fakeContext({ description: 'A tall adult woman, bald, green eyes', style: 'realistic' })
  const setup = { ...SETUP, hair: { bald: true, words: '' }, hairPicture: null }
  await withFakes(async (seen) => {
    designBackend.setup = (() => Promise.resolve(setup)) as unknown as typeof designBackend.setup
    const result = await design(context)
    deepStrictEqual(seen.pictures, ['Drawing the design', 'Drawing the portrait'])
    ok(result.gates.some((gate) => !gate.ok))
  })
})

test('an exception while drawing still fails the run', async () => {
  const { context } = fakeContext()
  await withFakes(async () => {
    await rejects(design(context), /the engine is down/)
  }, () => Promise.reject(new Error('the engine is down')))
})
