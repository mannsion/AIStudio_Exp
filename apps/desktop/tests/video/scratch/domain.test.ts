import { test } from 'bun:test'
import { applyChange, snapSeconds } from '../../../src/plugins/video/scratch/domain/changes.ts'
import { newSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { estimateTake } from '../../../src/plugins/video/scratch/domain/eta.ts'
import { mediaUses, moveGuide, placeMedia, unplace, withoutMedia } from '../../../src/plugins/video/scratch/domain/place.ts'
import { taskLabel } from '../../../src/plugins/video/scratch/domain/view.ts'
import { emptyParts } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { blockingCheckpointProblems, checkpointProblems, checkpointSteps, checkpointTask } from '../../../src/plugins/video/scratch/domain/checkpoints.ts'
import { plannedClip, tuningOf } from '../../../src/plugins/video/scratch/domain/clip.ts'
import type { MediaItem, ScratchCheckpoint, ScratchParts, ScratchTake } from '../../../src/plugins/video/scratch/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function rejects(operation: () => unknown, match: string) {
  try { operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

const session = () => newSession({ id: 's', name: 'Scratch', mode: 'quality', now: 1 })
const item = (id: string, kind: MediaItem['kind'], over: Partial<MediaItem> = {}): MediaItem => ({
  id, kind, label: id, state: 'ready', origin: { by: 'upload', filename: null }, createdAt: 1, error: null,
  file: { ext: 'png', type: 'image/png', bytes: 1, width: 64, height: 64, seconds: kind === 'picture' ? null : 5, audio: kind === 'video' ? true : null }, ...over,
})
const placed = (parts: ScratchParts, media: MediaItem, role: Parameters<typeof placeMedia>[2], options?: Parameters<typeof placeMedia>[3]) => {
  const result = placeMedia(parts, media, role, options)
  assert('parts' in result, 'problem' in result ? result.problem : '')
  return result.parts
}

test('a new session starts on the first mode at 16:9, five seconds', () => {
  const s = session()
  // the Fast canvas: the long edge at 1216 (16:9 is 1216×704)
  assert(s.video.mode === 'quality' && s.video.aspect === '16:9' && s.video.edge === 'fast' && s.video.size.width === 1216 && s.video.size.height === 704 && s.video.seconds === 5 && s.video.variations === 1, JSON.stringify(s.video))
  assert(s.pictures.engine === 'krea2' && s.edits.engine === 'qwen-image' && s.draft.words.shots.length === 1 && s.revision === 1)
})

test('a length snaps to the frame grid and the canvas to the rules; variations stay within policy', () => {
  assert(snapSeconds(5) === 5.17 && snapSeconds(1) === snapSeconds(4) && snapSeconds(99) === snapSeconds(15))
  const next = applyChange(session(), { kind: 'video', video: { seconds: 10 } })
  assert(next.video.seconds === snapSeconds(10))
  const sized = applyChange(session(), { kind: 'video', video: { size: { width: 1000, height: 600 } } })
  assert(sized.video.aspect === 'custom' && sized.video.size.width % 32 === 0 && sized.video.size.height % 32 === 0)
  const aspect = applyChange(sized, { kind: 'video', video: { aspect: '9:16' } })
  assert(aspect.video.size.width === 704 && aspect.video.size.height === 1216, JSON.stringify(aspect.video.size))
  const full = applyChange(aspect, { kind: 'video', video: { edge: 'full' } })
  assert(full.video.size.width === 768 && full.video.size.height === 1344, 'Full is H3\'s own 1344 long edge')
  rejects(() => applyChange(session(), { kind: 'video', video: { variations: 9 } }, { variationsMax: 4 }), 'between 1 and 4')
  rejects(() => applyChange(session(), { kind: 'video', video: { steps: 0 } }), 'Steps')
  rejects(() => applyChange(session(), { kind: 'name', name: '  ' }), 'name')
})

test('a shorter clip pulls guides and the audio clip back inside it; another picture engine drops the old look', () => {
  let s = applyChange(session(), { kind: 'video', video: { seconds: 15 } })
  s = applyChange(s, { kind: 'parts', parts: { guides: [{ key: 'b', at: 14 }, { key: 'a', at: 2 }], audioAt: { key: 'c', at: 14.5 } } })
  assert(s.draft.parts.guides.map((guide) => guide.key).join() === 'a,b', 'guides sort by time')
  const short = applyChange(s, { kind: 'video', video: { seconds: 4 } })
  assert(short.draft.parts.guides.every((guide) => guide.at <= short.video.seconds) && short.draft.parts.audioAt!.at < short.video.seconds)
  const look = applyChange(applyChange(session(), { kind: 'pictures', look: { model: 'm', loras: [{ name: 'l', strength: 1 }] } }), { kind: 'pictures', look: { engine: 'sdxl' } })
  assert(look.pictures.engine === 'sdxl' && look.pictures.model === null && look.pictures.loras.length === 0)
})

test('words keep one shot, fill ids and drop duplicate embeddings', () => {
  const s = applyChange(session(), { kind: 'words', words: { shots: [], embeddings: ['minimaxh3_a', 'minimaxh3_a', ' '], raw: '  ' } })
  assert(s.draft.words.shots.length === 1 && s.draft.words.shots[0]!.id && s.draft.words.embeddings.join() === 'minimaxh3_a' && s.draft.words.raw === null)
})

test('placing checks the kind, the counts and the frame rule; unplace and uses undo it', () => {
  let parts = emptyParts()
  const refused = placeMedia(parts, item('v', 'video'), 'first')
  assert('problem' in refused && refused.problem.includes('is a video'))
  assert('problem' in placeMedia(parts, item('p', 'picture', { state: 'running', file: null }), 'first'))
  parts = placed(parts, item('p1', 'picture'), 'first')
  parts = placed(parts, item('p2', 'picture'), 'last')
  // a reference picture sits beside the start and end pictures: a row pins those as guides when it renders with references
  const mixed = placeMedia(parts, item('c1', 'picture'), 'picture', { name: 'June' })
  assert('parts' in mixed && mixed.parts.first === 'p1' && mixed.parts.pictures.length === 1, JSON.stringify(mixed))
  parts = unplace(unplace(parts, 'first'), 'last')
  parts = placed(parts, item('c1', 'picture'), 'picture', { name: 'June', notes: 'a girl' })
  const duplicate = placeMedia(parts, item('c2', 'picture'), 'picture', { name: 'june' })
  assert('problem' in duplicate && duplicate.problem.includes('already called'))
  // an end picture beside a reference is taken too (pinned as a guide when the row renders)
  const exact = placeMedia(parts, item('p3', 'picture'), 'last')
  assert('parts' in exact && exact.parts.last === 'p3', JSON.stringify(exact))
  parts = unplace(exact.parts, 'last')
  for (let index = 0; index < 8; index++) parts = placed(parts, item(`c${index + 2}`, 'picture'), 'picture', { name: `Name ${index}` })
  assert(parts.pictures.length === 9)
  const tenth = placeMedia(parts, item('x', 'picture'), 'picture', { name: 'Ten' })
  assert('problem' in tenth && tenth.problem.includes('at most 9'))
  assert(taskLabel({ parts, words: session().draft.words }).startsWith('References · 9 subjects'))
})

test('guides stay in time order; videos and audio clips are length checked; the mask needs a control video', () => {
  let parts = emptyParts()
  assert('problem' in placeMedia(parts, item('g', 'picture'), 'guide'))
  parts = placed(parts, item('g1', 'picture'), 'guide', { at: 3 })
  parts = placed(parts, item('g2', 'picture'), 'guide', { at: 1 })
  assert(parts.guides.map((guide) => guide.key).join() === 'g2,g1')
  parts = moveGuide(parts, 0, 4)
  assert(parts.guides.map((guide) => guide.key).join() === 'g1,g2' && parts.guides[1]!.at === 4)
  assert(unplace(parts, 'guide', 0).guides.length === 1 && unplace(parts, 'guide').guides.length === 0)
  const long = item('v', 'video', { file: { ext: 'mp4', type: 'video/mp4', bytes: 1, width: 1, height: 1, seconds: 30, audio: true } })
  const tooLong = placeMedia(parts, long, 'video')
  assert('problem' in tooLong && tooLong.problem.includes('2 to 15'))
  assert('problem' in placeMedia(parts, item('m', 'picture'), 'mask'))
  parts = placed(parts, item('v2', 'video'), 'control', { use: 'depth' })
  parts = placed(parts, item('m', 'picture'), 'mask')
  assert(parts.control?.type === 'inpaint' && parts.control.mask === 'm')
  assert(mediaUses(parts, 'm')[0]!.role === 'mask' && mediaUses(parts, 'v2')[0]!.role === 'control')
  assert(unplace(parts, 'mask').control?.type === 'pose')
  assert(withoutMedia(parts, 'v2').control === null && withoutMedia(parts, 'g1').guides.length === 1)
})

const finished = (number: number, steps: number, seconds: number, over: Partial<ScratchTake> = {}): ScratchTake => ({
  id: String(number), number, createdAt: 1, state: 'ready', error: null,
  clip: { task: 'frames', seconds: 5, width: 1344, height: 768, first: null, last: null, guides: [], continueFrom: null, audioAt: null, pictures: [], videos: [], audios: [], control: null },
  words: session().draft.words, prompt: 'p', tuning: { mode: 'quality', quality: 'final', steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match', loras: [], seed: 1, checkpoint: null },
  frames: 124, recipe: { mode: 'quality', task: 'frames', workflow: 'w', model: 'm.safetensors', steps, sampler: 's', scheduler: 's', shift: null, loras: [] },
  timings: { queuedAt: 0, startedAt: 1000, finishedAt: 1000 + seconds * 1000 }, seconds: 5, kept: false, judgement: null, files: { poster: true, last: false, sheet: false }, ...over,
})
const plan = { mode: 'quality', task: 'frames' as const, width: 1344, height: 768, frames: 124 }

test('the ETA comes from takes with the same mode, task, size and frames', () => {
  assert(estimateTake([], plan) === null)
  assert(estimateTake([finished(1, 20, 100)], plan) === 100)
  assert(estimateTake([finished(1, 20, 100)], { ...plan, steps: 10 }) === 50)
  assert(estimateTake([finished(1, 20, 100, { frames: 107 })], plan) === null, 'another length does not count')
  assert(estimateTake([finished(1, 20, 100, { state: 'failed' })], plan) === null)
  // two step counts make a line: 8 steps 60 s, 20 steps 120 s -> 5 s per step, 20 s overhead
  assert(estimateTake([finished(1, 8, 60), finished(2, 20, 120)], { ...plan, steps: 14 }) === 90)
})

const merge = (over: Partial<ScratchCheckpoint> = {}): ScratchCheckpoint => ({ name: 'c/merge_bf16.safetensors', title: 'Merge', task: 'frames', format: 'bf16', converted: false, turbo: false, steps: null, nsfw: false, notes: [], ...over })
const noLora = { lora: { frames: false, references: false }, steps: { frames: 25, references: 25 } }
const withLora = { lora: { frames: true, references: true }, steps: { frames: 8, references: 8 } }
/** Fast: FastH3's own distilled model makes 8 steps enough for frames; references get the turbo LoRA. */
const fast = { lora: { frames: false, references: true }, steps: { frames: 8, references: 8 } }

test('a new session has no checkpoint chosen and the engine\'s own music setup', () => {
  const s = session()
  assert(s.video.checkpoints.frames === null && s.video.checkpoints.references === null && s.music.model === null && s.music.steps === null && s.music.cfg === null)
})

test('the task a checkpoint was made for follows the words of its name or page', () => {
  assert(checkpointTask('minimax_h3_fl2va_pruned_bf16.safetensors') === 'frames' && checkpointTask('H3 FL2V merge') === 'frames' && checkpointTask('flf2v-turbo') === 'frames')
  assert(checkpointTask('h3_ref2va_full') === 'references' && checkpointTask('H3 Ref2V reference model') === 'references' && checkpointTask('H3 for reference videos') === 'references')
  assert(checkpointTask('first and last frame finetune') === 'frames' && checkpointTask('h3 i2v merge') === 'frames' && checkpointTask('First-Last-Frame merge') === 'frames')
  assert(checkpointTask('Some H3 merge') === null && checkpointTask('fl2va and ref2va together') === null && checkpointTask('preference tuned') === null)
})

test('a checkpoint\'s steps: the session\'s own, then the checkpoint\'s, then 8 for a turbo merge, else the mode\'s', () => {
  assert(checkpointSteps({ steps: 12 }, merge({ steps: 6, turbo: true })) === 12)
  assert(checkpointSteps({ steps: null }, merge({ steps: 6 })) === 6)
  assert(checkpointSteps({ steps: null }, merge({ turbo: true })) === 8)
  assert(checkpointSteps({ steps: null }, merge()) === null && checkpointSteps({ steps: null }, undefined) === null)
})

test('checkpoint problems: gone from the library, a turbo merge under a LoRA mode, made for the other task', () => {
  const input = { name: 'c/merge_bf16.safetensors', checkpoint: merge(), mode: noLora, task: 'frames' as const }
  assert(checkpointProblems({ ...input, name: null, checkpoint: undefined }).length === 0, 'the mode\'s own model has no problems')
  assert(checkpointProblems(input).length === 0)
  const gone = checkpointProblems({ ...input, checkpoint: undefined })
  assert(gone.length === 1 && gone[0]!.includes('is not installed any more: pick another checkpoint or the mode\'s own in /config.'), gone.join())
  const turbo = checkpointProblems({ ...input, checkpoint: merge({ turbo: true }), mode: withLora })
  assert(turbo.length === 1 && turbo[0]!.includes('is a turbo merge: pick the Quality mode so no turbo LoRA goes on top.'), turbo.join())
  assert(checkpointProblems({ ...input, checkpoint: merge({ turbo: true }) }).length === 0, 'a turbo merge under the Quality mode is fine')
  assert(checkpointProblems({ ...input, checkpoint: merge({ turbo: true }), mode: { lora: { frames: false, references: true }, steps: { frames: 25, references: 8 } } }).length === 0, 'the LoRA of the other task does not count')
  const other = checkpointProblems({ ...input, checkpoint: merge({ task: 'references' }) })
  assert(other.length === 1 && other[0]!.includes('was made for references (Ref2VA): it may do little on this clip.'), other.join())
  assert(blockingCheckpointProblems({ ...input, checkpoint: merge({ task: 'references' }) }).length === 0 && blockingCheckpointProblems({ ...input, checkpoint: undefined }).length === 1, 'only the first two keep a draft from rendering')
})

test('a draft with a checkpoint chosen plans its problems and its take\'s tuning', () => {
  let s = applyChange(session(), { kind: 'words', words: { shots: [{ id: 'a', at: 0, text: 'A kite over the sea.' }] } })
  s = applyChange(s, { kind: 'video', video: { checkpoints: { frames: 'c/merge_bf16.safetensors', references: 'c/ref.safetensors' } } })
  const facts = (checkpoints: ScratchCheckpoint[], lora = false) => ({ checkpoints, modes: [{ id: 'quality', lora: { frames: lora, references: lora }, steps: lora ? { frames: 8, references: 8 } : { frames: 25, references: 25 } }] })
  assert(plannedClip(s).problems.length === 0, 'without facts nothing is checked')
  assert(plannedClip(s, facts([merge()])).problems.length === 0)
  assert(plannedClip(s, facts([])).problems.some((text) => text.includes('not installed any more')))
  assert(plannedClip(s, facts([merge({ turbo: true })], true)).problems.some((text) => text.includes('turbo merge')))
  assert(plannedClip(s, facts([merge({ task: 'references' })])).warnings.length === 1)
  // the take keeps the checkpoint of its own task, at the checkpoint's steps
  const tuning = tuningOf(s.video, 5, 'frames', [merge({ steps: 6 })])
  assert(tuning.checkpoint === 'c/merge_bf16.safetensors' && tuning.steps === 6)
  assert(tuningOf(s.video, 5, 'references', []).checkpoint === 'c/ref.safetensors' && tuningOf({ ...s.video, checkpoints: { frames: null, references: null } }, 5, 'frames').checkpoint === null)
})

test('the checkpoints and the music setup are checked: a name is trimmed text, steps 1-100, cfg 0-20; null gives the engine\'s own back', () => {
  let s = applyChange(session(), { kind: 'video', video: { checkpoints: { frames: '  c/a.safetensors ', references: null } } })
  assert(s.video.checkpoints.frames === 'c/a.safetensors' && s.video.checkpoints.references === null)
  s = applyChange(s, { kind: 'video', video: { checkpoints: { frames: '', references: 'b.safetensors' } } })
  assert(s.video.checkpoints.frames === null && s.video.checkpoints.references === 'b.safetensors')
  rejects(() => applyChange(session(), { kind: 'video', video: { checkpoints: { frames: 'x'.repeat(301), references: null } } }), 'too long')
  const music = applyChange(session(), { kind: 'music', music: { model: ' music3_bf16.safetensors ', steps: 40, cfg: 3.5 } })
  assert(music.music.model === 'music3_bf16.safetensors' && music.music.steps === 40 && music.music.cfg === 3.5)
  const part = applyChange(music, { kind: 'music', music: { cfg: null } })
  assert(part.music.model === 'music3_bf16.safetensors' && part.music.steps === 40 && part.music.cfg === null, 'only what the change names moves')
  assert(applyChange(music, { kind: 'music', music: { model: null, steps: null } }).music.model === null)
  rejects(() => applyChange(session(), { kind: 'music', music: { steps: 0 } }), 'Music steps')
  rejects(() => applyChange(session(), { kind: 'music', music: { steps: 2.5 } }), 'whole number')
  rejects(() => applyChange(session(), { kind: 'music', music: { cfg: 21 } }), 'between 0 and 20')
})

test('a full-step checkpoint is refused the few steps of a mode whose speed is its own distilled model, unless steps are set', () => {
  const input = { name: 'c/base_fp8.safetensors', checkpoint: merge(), mode: fast, task: 'frames' as const }
  const refused = blockingCheckpointProblems(input)
  assert(refused.length === 1 && refused[0]!.includes('needs its full steps: this mode\'s 8 come from its own distilled model'), refused.join())
  assert(blockingCheckpointProblems({ ...input, steps: 24 }).length === 0, 'the session\'s own steps answer it')
  assert(blockingCheckpointProblems({ ...input, checkpoint: merge({ steps: 30 }) }).length === 0, 'so do the steps its page gives')
  assert(blockingCheckpointProblems({ ...input, checkpoint: merge({ turbo: true }) }).length === 0, 'a turbo merge runs at its own 8 steps')
  assert(blockingCheckpointProblems({ ...input, task: 'references' }).length === 0, 'references get the mode\'s turbo LoRA, which makes 8 steps work')
  assert(blockingCheckpointProblems({ ...input, mode: noLora }).length === 0, 'the Quality mode runs its full steps')
})

test('autoAsked records when Auto last asked for a row', () => {
  const next = applyChange(session(), { kind: 'autoAsked', at: 1234 })
  assert(next.autoAskedAt === 1234, String(next.autoAskedAt))
})
