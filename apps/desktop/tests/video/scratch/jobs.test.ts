import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../../support/settings.ts'
import { createDiskFileStore } from '../../../src/server/storage/file-store.ts'
import { defaultImageRunDeps } from '../../../src/server/image-runs/runner.ts'
import { createScratchStore } from '../../../src/plugins/video/scratch/server/store.ts'
import { classifyUpload, createScratchJobs, type ScratchJobDeps } from '../../../src/plugins/video/scratch/server/jobs.ts'
import { newSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { applyChange } from '../../../src/plugins/video/scratch/domain/changes.ts'
import { uuidv7 } from '../../../src/lib/ids.ts'
import type { ImageJob } from '../../../src/lib/image-runs/types.ts'
import type { ScratchCheckpoint } from '../../../src/plugins/video/scratch/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
async function rejects(operation: () => unknown | Promise<unknown>, match: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to reject')
}

/** Jobs on a temporary workspace with a fake H3 runner; the media service is not there, so posters are skipped. */
async function withJobs(runClip: ScratchJobDeps['runClip'], run: (context: { jobs: ReturnType<typeof createScratchJobs>; store: ReturnType<typeof createScratchStore>; sessionId: string; events: ImageJob[] }) => Promise<void>, extra: Partial<ScratchJobDeps> = {}) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-video-jobs-'))
  try {
    const store = createScratchStore(createDiskFileStore(root))
    const events: ImageJob[] = []
    const jobs = createScratchJobs({
      store, policies: async () => TEST_POLICIES, workspaceId: () => 'w', inference: () => { throw new Error('no images here') }, runClip, seed: () => 7,
      announce: (_workspace, job) => { events.push(job) }, runs: defaultImageRunDeps,
      media: { run: () => Promise.reject(new Error('no media service')), download: () => Promise.reject(new Error('no media service')), cleanup: async () => {} },
      ...extra,
    }, new Map(), new Map(), new Map())
    const session = await store.create(newSession({ id: uuidv7(), name: 'S', mode: 'quality', now: 1 }))
    await store.update(session.id, (current) => applyChange(current, { kind: 'words', words: { shots: [{ id: 'a', at: 0, text: 'A kite over the sea.' }] } }))
    await run({ jobs, store, sessionId: session.id, events })
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}

const done = (bytes = 3) => ({ bytes: new Uint8Array(bytes).fill(1), seconds: 5.17, recipe: { mode: 'quality', task: 'frames' as const, workflow: 'w', model: 'm.safetensors', steps: 20, sampler: 's', scheduler: 's', shift: null, loras: [] } })

test('uploads are classified by type, else by name', () => {
  assert(classifyUpload('a.PNG', '')?.kind === 'picture' && classifyUpload('a', 'video/mp4')?.ext === 'mp4' && classifyUpload('voice.m4a', 'application/octet-stream')?.type === 'audio/mp4')
  assert(classifyUpload('notes.txt', 'text/plain') === null && classifyUpload('x.mov', '')?.kind === 'video')
})

test('a picture file is refused: pictures come in through Image › Import', () => withJobs(async () => done(), async ({ jobs, store, sessionId }) => {
  await rejects(() => jobs.importFile(sessionId, { name: 'a.png', type: 'image/png', bytes: new Uint8Array(3) }), 'Image › Import')
  assert((await store.media(sessionId)).length === 0, 'a refused file leaves no item')
}))

test('a Render queues every take at once and they run in order', () => {
  const order: string[] = []
  return withJobs(async (input) => { order.push(input.prompt.slice(0, 3)); await new Promise((resolve) => setTimeout(resolve, 5)); return done() }, async ({ jobs, store, sessionId }) => {
    const takes = await jobs.render(sessionId, { variations: 3, seed: 100 })
    assert(takes.length === 3 && takes.every((take) => take.state === 'queued') && takes.map((take) => take.number).join() === '1,2,3')
    assert(takes.map((take) => take.tuning.seed).join() === '100,101,102')
    assert(jobs.list(sessionId).filter((job) => job.running).length === 3)
    await jobs.wait(sessionId, [], 5000)
    const stored = await store.takes(sessionId)
    assert(stored.every((take) => take.state === 'ready' && take.seconds === 5.17 && take.recipe?.steps === 20 && take.timings.finishedAt !== null), JSON.stringify(stored.map((take) => take.state)))
    assert(order.length === 3 && (await store.readTakeFile(sessionId, stored[0]!.id, 'clip'))!.byteLength === 3)
  })
})

test('a failed take keeps its record, a cancelled one is gone, and neither fails the next', () => {
  let calls = 0
  return withJobs(async (_input, hooks) => {
    calls++
    if (calls === 1) throw new Error('The engine ran out of memory.')
    await new Promise((resolve, reject) => { hooks.signal.addEventListener('abort', () => reject(hooks.signal.reason)); setTimeout(resolve, 200) })
    return done()
  }, async ({ jobs, store, sessionId }) => {
    const [first, second, third] = await jobs.render(sessionId, { variations: 3 })
    // the second is cancelled while it runs, the third still goes
    await new Promise((resolve) => setTimeout(resolve, 50))
    assert(await jobs.cancel(sessionId, second!.id))
    await jobs.wait(sessionId, [], 5000)
    const byId = new Map((await store.takes(sessionId)).map((take) => [take.id, take]))
    assert(byId.get(first!.id)!.state === 'failed' && byId.get(first!.id)!.error?.includes('out of memory'))
    assert(!byId.has(second!.id), 'a take the user cancelled is gone, not kept')
    assert(byId.get(third!.id)!.state === 'ready')
  })
})

test('a draft with problems or a missing part does not render', () => withJobs(async () => done(), async ({ jobs, store, sessionId }) => {
  await store.update(sessionId, (current) => applyChange(current, { kind: 'words', words: { shots: [{ id: 'a', at: 0, text: '' }] } }))
  await rejects(() => jobs.render(sessionId), 'cannot render yet')
  await store.update(sessionId, (current) => applyChange(applyChange(current, { kind: 'words', words: { shots: [{ id: 'a', at: 0, text: 'Hi' }] } }), { kind: 'parts', parts: { first: crypto.randomUUID() } }))
  await rejects(() => jobs.render(sessionId), 'no longer in the bin')
  assert((await store.takes(sessionId)).length === 0, 'a refused render leaves no take')
}))

const song = { bytes: new Uint8Array(40).fill(2), ext: 'flac', mime: 'audio/flac', recipe: { model: 'music3_int8.safetensors', steps: 40, cfg: 3, sampler: 'euler', scheduler: 'simple', encoderCfg: 2, topK: 50, seconds: 30 } }
/** A media service that knows how long any file it probes is. */
const probing = { run: async () => ({ outputs: [], probe: { durationMs: 29_540, audio: { channels: 2, sampleRate: 48_000 } } as never }), download: () => Promise.reject(new Error('nothing to download')), cleanup: async () => {} }

test('a song is an audio item of the bin: queued at once, then stored with its extension, length and what made it', () => {
  const requests: unknown[] = []
  return withJobs(async () => done(), async ({ jobs, store, sessionId }) => {
    await store.update(sessionId, (current) => applyChange(current, { kind: 'music', music: { model: 'music3_int8.safetensors', steps: 40 } }))
    const queued = await jobs.makeMusic(sessionId, { caption: 'Global Metadata: dream pop, 96 BPM. Vocal Details: breathy. Arrangement: piano intro.', lyrics: '[verse]\nrain', seconds: 30 })
    assert(queued.kind === 'audio' && queued.state === 'running' && queued.label === 'dream pop, 96 BPM. breathy. piano', queued.label)
    await jobs.wait(sessionId, [queued.id], 5000)
    const stored = await store.mediaItem(sessionId, queued.id)
    assert(stored?.state === 'ready' && stored.file?.ext === 'flac' && stored.file.type === 'audio/flac' && stored.file.seconds === 29.54 && stored.file.bytes === 40, JSON.stringify(stored))
    const origin = stored.origin
    assert(origin.by === 'music' && origin.seed === 7 && origin.seconds === 30 && origin.model === 'music3_int8.safetensors' && origin.steps === 40 && origin.lyrics === '[verse]\nrain', JSON.stringify(origin))
    // the run got the request and the session's music setup
    const input = requests[0] as { request: { caption: string; seed: number }; tuning: { model: string | null; steps: number | null } }
    assert(input.request.seed === 7 && input.tuning.model === 'music3_int8.safetensors' && input.tuning.steps === 40 && input.request.caption.startsWith('Global Metadata'))
  }, { media: probing, runSong: async (input) => { requests.push(input); return song } })
})

test('a song with a label and a seed of its own; a failed song keeps its item with the reason', () => {
  let calls = 0
  return withJobs(async () => done(), async ({ jobs, store, sessionId }) => {
    const first = await jobs.makeMusic(sessionId, { caption: 'c', lyrics: '', seconds: 20, seed: 99, label: 'Theme' })
    const second = await jobs.makeMusic(sessionId, { caption: 'c', lyrics: '', seconds: 20 })
    await jobs.wait(sessionId, [first.id, second.id], 5000)
    const a = await store.mediaItem(sessionId, first.id)
    const b = await store.mediaItem(sessionId, second.id)
    assert(a?.state === 'failed' && a.label === 'Theme' && a.error?.includes('out of memory') && a.origin.by === 'music' && a.origin.seed === 99, JSON.stringify(a))
    assert(b?.state === 'ready', JSON.stringify(b))
  }, { media: probing, runSong: async () => { if (calls++ === 0) throw new Error('The image engine ran out of memory.'); return song } })
})

test('a cancelled song leaves the bin', () => withJobs(async () => done(), async ({ jobs, store, sessionId }) => {
  const item = await jobs.makeMusic(sessionId, { caption: 'c', lyrics: '', seconds: 20 })
  await new Promise((resolve) => setTimeout(resolve, 20))
  assert(await jobs.cancel(sessionId, item.id))
  assert(await store.mediaItem(sessionId, item.id) === null)
}, { media: probing, runSong: async (_input, hooks) => { await new Promise((resolve, reject) => { hooks.signal.addEventListener('abort', () => reject(hooks.signal.reason)); setTimeout(resolve, 2000) }); return song } }))

const checkpoint = (over: Partial<ScratchCheckpoint> = {}): ScratchCheckpoint => ({ name: 'merge_bf16.safetensors', title: 'Merge', task: 'frames', format: 'bf16', converted: false, turbo: false, steps: null, nsfw: false, notes: [], ...over })
const facts = (checkpoints: ScratchCheckpoint[], lora = false) => async () => ({ checkpoints, modes: [{ id: 'quality', lora: { frames: lora, references: lora }, steps: lora ? { frames: 8, references: 8 } : { frames: 25, references: 25 } }] })

test('a take made with a checkpoint keeps it in its tuning, at the checkpoint\'s steps unless the session sets its own', () => {
  const seen: { checkpoint: string | null; steps: number | null }[] = []
  return withJobs(async (input) => { seen.push({ checkpoint: input.tuning.checkpoint, steps: input.tuning.steps }); return done() }, async ({ jobs, store, sessionId }) => {
    await store.update(sessionId, (current) => applyChange(current, { kind: 'video', video: { checkpoints: { frames: 'merge_bf16.safetensors', references: null } } }))
    await jobs.render(sessionId)
    await store.update(sessionId, (current) => applyChange(current, { kind: 'video', video: { steps: 12 } }))
    await jobs.render(sessionId)
    await jobs.wait(sessionId, [], 5000)
    assert(JSON.stringify(seen) === JSON.stringify([{ checkpoint: 'merge_bf16.safetensors', steps: 6 }, { checkpoint: 'merge_bf16.safetensors', steps: 12 }]), JSON.stringify(seen))
    assert((await store.takes(sessionId)).every((take) => take.tuning.checkpoint === 'merge_bf16.safetensors'))
  }, { checkpoints: facts([checkpoint({ steps: 6 })]) })
})

test('a draft whose checkpoint is gone, or a turbo merge under a LoRA mode, does not render; one made for the other task still does', async () => {
  const run = (list: ScratchCheckpoint[], lora: boolean, match: string | null) => withJobs(async () => done(), async ({ jobs, store, sessionId }) => {
    await store.update(sessionId, (current) => applyChange(current, { kind: 'video', video: { checkpoints: { frames: 'merge_bf16.safetensors', references: null } } }))
    if (match) await rejects(() => jobs.render(sessionId), match)
    else assert((await jobs.render(sessionId)).length === 1)
    await jobs.wait(sessionId, [], 5000)
  }, { checkpoints: facts(list, lora) })
  await run([], false, 'is not installed any more')
  await run([checkpoint({ turbo: true })], true, 'turbo merge')
  await run([checkpoint({ turbo: true })], false, null)
  await run([checkpoint({ task: 'references' })], false, null)
})
