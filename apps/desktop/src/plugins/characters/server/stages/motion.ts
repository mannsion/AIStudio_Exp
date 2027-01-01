import { uuidv7 } from '~/lib/ids'
import type { runH3Clip } from '~/server/video/h3'
import type { trackTake } from '~/server/vision/track'
import type { StageContext, StageExecutor } from '../../contracts/runner'
import type { Gate, Metric } from '../../contracts/types'
import { type FilmDoc, FILM_EVERY, FILM_MIN_SHARE, filmPoints, filmRead } from '../../domain/film'
import { runFileOf } from '../../domain/files'
import { rigHairInputs } from '../../domain/hair'
import { clipWords, engineForMotion, h3Request, H3_CANVAS, H3_REFERENCE_KEY, motionFilesFor, MOTION_VIDEO_BYTES, motionMeasures, type MotionSource, motionSource, PROTO_FILES } from '../../domain/motion'
import { ENGINE_RIG, flowhmrArgs, gemxArgs, kimodoArgs, MOTION_VIDEO, protoArgs, seedOf, STAGES } from '../gen/args'
import '../gen/params'
import { engineStep, fetchWeights, hasOutFile, inStep, outFile } from '../gen/run'
import { runGrow } from './grow'

/**
 * Motion: the rigged character is given a motion by a motion model that already exists in this repository, and the clip is added to
 * its file. Three sources (setting `from`, and `video`): words to Kimodo (engine `kimodo`, tool `motion`); words to the video model, which
 * films the character, and the film to FlowHMR (`from` = `video-model`); a video of the workspace to FlowHMR (engine `flowhmr`, tool `mocap`).
 * Every part is a step:
 *
 * 1. Reading the settings: words or a video, not both (domain/motion.ts), the seed.
 * 1b. Only the video model's: Drawing the character as the video model will see her (`grow_motion_picture`, anatomy worker, CPU: the rig's
 *    character from the front in its idle pose, whole, on plain mid-grey, at H3's 704 × 1216 canvas: `reference.png`); Making the video
 *    with MiniMax H3 (the shared H3 runner, `runH3Clip`, the reference model on the video lane, the picture as the one subject, the words
 *    and the fixed words FlowHMR needs: `h3/clip.mp4`, `h3/request.json`); FlowHMR is then run on that film with a static camera.
 * 2. Making the engines' rig from this character (`grow_motion_rig`, anatomy worker, CPU): the 52 Mixamo joints the motion models
 *    move, at the character's own joint centres in its bind pose, its skin on them (`rig.glb`, `rig.json`: which joint is which).
 * 3. Fetching the motion model's files (Weightroom), then, for a video, Gathering the video from the workspace.
 * 3b. Only the video model's: Reading the film's body points (the media service cuts every 12th frame, the vision service reads each: domain/film.ts);
 *    they are kept as `h3/points.json` and sent to the carry, which fits the motion's projected joints to them.
 * 4. Making the motion (the engine lane): the engine's own progress and log. Its `clip.glb` and `curves.json` (and its source motion)
 *    are kept in the run under `engine/`.
 * 5. Carrying the motion onto the character (`grow_motion`, anatomy worker, CPU): the engine's rotations onto the character's own
 *    skeleton, its feet planted on its own soles, the hair's spring bones simulated against it, the clip added to the rig's
 *    `character.glb`, and every check measured on the character's own body. Its numbers and checks are the run's; a missed check
 *    is shown and never fails the run.
 *
 * The rig run it reads is the picked one; the hair it moves is the hair run that rig was made from (`madeFrom`).
 */

/** The hair files the picked rig run was made with (the rig is moved with the hair it has), or none when it was made without. */
async function hairFiles(context: StageContext): Promise<{ name: string; bytes: Uint8Array }[]> {
  return await inStep(context, 'Gathering the hair', 'app', async (step) => {
    const made = context.madeFrom('rig', 'hair')
    if (!made) {
      step.log('The picked rig was made without a hair run, or that run is gone: the character is moved without its hair if it has none in its file.')
      return []
    }
    const wanted = rigHairInputs(made.run.files)
    if (!wanted.length) step.log('The hair run the rig was made from has no fitted hair: the character has none to move.')
    const out: { name: string; bytes: Uint8Array }[] = []
    for (const input of wanted) {
      const file = made.run.files.findLast((item) => item.role === input.role)!
      out.push({ name: input.name, bytes: await made.read(file.path) })
      step.log(`${input.name} from the hair run the rig was made from`)
    }
    return out
  }, (files) => files.length ? `${files.length} files` : 'No hair')
}

/** The video as bytes, for FlowHMR, with the step that fetches it. */
async function videoBytes(context: StageContext, source: Extract<MotionSource, { kind: 'video' }>): Promise<Uint8Array> {
  return await inStep(context, 'Gathering the video', 'app', async (step) => {
    const bytes = await context.workspaceFile(source.video, MOTION_VIDEO_BYTES)
    step.log(`${source.video}: ${(bytes.byteLength / 1e6).toFixed(1)} MB`)
    return bytes
  }, (bytes) => `${(bytes.byteLength / 1e6).toFixed(1)} MB`)
}

/** What the stage calls for the motion model's weights and for the engine job; the tests put fakes here (no Weightroom, no Conductor). */
export const motionBackend = {
  weights: fetchWeights,
  engine: engineStep,
  /** The shared MiniMax H3 runner (src/server/video/h3.ts), the one Video › Scratch calls; loaded when a run needs it. */
  h3: (async (...args: Parameters<typeof runH3Clip>) => (await import('~/server/video/h3')).runH3Clip(...args)) as typeof runH3Clip,
  /** The vision track of a clip (src/server/vision/track.ts: frames cut by the media service, each read by the vision service); the tests put a fake here. */
  track: (async (...args: Parameters<typeof trackTake>) => (await import('~/server/vision/track')).trackTake(...args)) as typeof trackTake,
}

/**
 * The film's body points: every FILM_EVERY-th frame of the film cut by the media service and read by the vision service (people with their body,
 * hand and foot points), put in the film's pixels (domain/film.ts). Its own step with its progress; vision being off or finding no one is said in
 * words and the motion is carried without the film's correction (the run's check for it is then missed, never silent).
 */
async function filmPointsOf(context: StageContext, film: { bytes: Uint8Array; seconds: number; frames: number }) {
  const fps = Math.round(film.frames / film.seconds)
  return await inStep(context, 'Reading the film\'s body points', 'vision', async (step) => {
    const jobId = `${context.run.id}.${uuidv7()}`
    step.job(jobId)
    step.log(`Every ${FILM_EVERY}th frame of the ${fps} a second film is read (${fps / FILM_EVERY} readings a second): the fit smooths over about half a second, and each reading is a vision analysis.`)
    const track = await motionBackend.track(film.bytes, {
      workspaceId: context.workspaceId, jobId, signal: context.signal, fps: fps / FILM_EVERY, clipFps: fps,
      progress: (done, total) => step.progress(total ? done / total : null, `Frame ${done} of ${total}`),
    })
    const unavailable = track.find((frame) => frame.vision?.state === 'unavailable')
    if (unavailable?.vision?.state === 'unavailable') step.log(unavailable.vision.reason)
    for (const frame of track) if (frame.vision?.state === 'failed') step.log(`Frame ${frame.frame}: ${frame.vision.error}`)
    const doc: FilmDoc = filmPoints(track.map((frame) => ({ frame: frame.frame, at: frame.at, result: frame.vision?.state === 'ready' ? frame.vision.result : null })),
      { width: H3_CANVAS.width, height: H3_CANVAS.height, fps })
    const read = filmRead(doc)
    step.log(read.sentence)
    if (!read.ok) step.log('Too few frames have a person: the motion is carried without the film\'s correction.')
    return { doc, read }
  }, (value) => `${value.doc.frames.length} frames`)
}

/** The film MiniMax H3 makes of the character doing what the words say (the `video-model` source): its own step, progress and log, its prompt kept. */
async function filmOf(context: StageContext, source: Extract<MotionSource, { kind: 'video-model' }>, seed: number, picture: Uint8Array) {
  const request = h3Request(source, seed)
  const made = await inStep(context, 'Making the video with MiniMax H3', 'comfyui', async (step) => {
    const jobId = `${context.run.id}.${uuidv7()}`
    step.job(jobId)
    step.log(`The prompt: ${request.prompt}`)
    step.log(`${request.frames} frames, ${request.seconds.toFixed(2)} s on a ${H3_CANVAS.width}×${H3_CANVAS.height} canvas, seed ${seed}, the character's picture as the one reference.`)
    let said = ''
    return await motionBackend.h3(
      { clip: request.clip, prompt: request.prompt, tuning: request.tuning, media: { [H3_REFERENCE_KEY]: { bytes: picture, name: 'reference.png', type: 'image/png' } } },
      {
        workspaceId: context.workspaceId, jobId, signal: context.signal,
        progress: (stage, progress) => {
          if (stage && stage !== said) { said = stage; step.log(stage) }
          step.progress(progress && progress.max > 0 ? Math.min(1, progress.value / progress.max) : null, stage)
        },
      },
    )
  }, (value) => `${value.seconds.toFixed(1)} s`)
  const keep = context.step('Keeping the video', 'app')
  for (const note of made.notes ?? []) keep.log(note)
  await context.write(runFileOf('h3/clip.mp4'), made.bytes)
  await context.write(runFileOf('h3/request.json'), new TextEncoder().encode(JSON.stringify({
    prompt: request.prompt, words: request.words, clip: request.clip, seed, frames: request.frames, seconds: made.seconds, recipe: made.recipe, notes: made.notes ?? [],
  }, null, 1)))
  keep.done(`${(made.bytes.byteLength / 1e6).toFixed(1)} MB`)
  return { bytes: made.bytes, seconds: made.seconds, steps: made.recipe.steps, frames: request.frames }
}

export const motion: StageExecutor = async (context) => {
  const source = await inStep(context, 'Reading the settings', 'app', async (step) => {
    const found = motionSource(context.params)
    step.log(found.kind === 'video' ? `Video: ${found.video}` : `Words: ${found.words}`)
    if (found.kind === 'video-model') step.log(`MiniMax H3 films her doing it, then ${found.mocap === 'gemx' ? 'GEM-X (body + fingers)' : 'FlowHMR'} reads the film: ${found.seconds} seconds asked, four to fifteen made.`)
    if (found.kind === 'words') step.log(`Kimodo is asked: ${found.prompt} ${found.loop ? `One cycle of up to ${Math.min(found.seconds, 8)} seconds, ${found.inPlace ? 'in place' : 'travelling'}.` : `${found.seconds} seconds.`}${found.physicsPolish ? ' Physics polish with ProtoMotions 3 enabled.' : ''}`)
    return found
  }, (found) => found.kind === 'words' ? (found.physicsPolish ? 'From words, Kimodo + ProtoMotions 3' : 'From words, with Kimodo') : found.kind === 'video-model' ? `From words, through a film (${found.mocap === 'gemx' ? 'GEM-X' : 'FlowHMR'})` : `From a video (${found.mocap === 'gemx' ? 'GEM-X' : 'FlowHMR'})`)
  // a seed left empty is drawn once, here, and written into the run's settings, so the run says what it was made from and the same words,
  // length, cycle and seed on the same character give the same clip (the engine is seeded; the carry draws and reads nothing)
  const seed = seedOf(context.params.seed)
  context.params.seed = String(seed)
  const hair = await hairFiles(context)

  // the video model's first two parts: the character as a picture, then the film H3 makes of her
  let film: Awaited<ReturnType<typeof filmOf>> | null = null
  let points: Uint8Array | null = null
  const extra: { metrics: Metric[]; gates: Gate[] } = { metrics: [], gates: [] }
  if (source.kind === 'video-model') {
    const picture = await runGrow(context, {
      op: 'grow_motion_picture', label: 'Drawing the character as the video model will see her', params: { width: H3_CANVAS.width, height: H3_CANVAS.height },
      inputs: [{ name: 'character.glb', stage: 'rig', role: 'character' }],
    })
    extra.metrics.push(...picture.metrics)
    extra.gates.push(...picture.gates)
    const reference = picture.files.get('reference.png')
    if (!reference) throw new Error('The picture step finished without its reference.png.')
    film = await filmOf(context, source, seed, reference)
    extra.metrics.push({ id: 'h3Frames', label: 'Frames of the film', value: film.frames, unit: '', group: 'video model' }, { id: 'h3Seconds', label: 'Length of the film', value: film.seconds, unit: 's', group: 'video model' },
      { id: 'h3Steps', label: 'Sampling steps', value: film.steps, unit: '', group: 'video model' })
    const read = await filmPointsOf(context, film)
    extra.metrics.push({ id: 'filmFramesRead', label: 'Frames of the film read for her body points', value: read.doc.frames.length, unit: '', group: 'video model' })
    extra.gates.push({
      id: 'filmBodyPoints', label: 'Her body points were read in the film', ok: read.read.ok, value: Math.round(read.read.share * 1000) / 1000, limit: FILM_MIN_SHARE, unit: 'share of the frames read', comparison: '>=',
      hint: read.read.sentence,
    })
    if (read.read.ok) {
      points = new TextEncoder().encode(JSON.stringify(read.doc))
      await context.write(runFileOf('h3/points.json'), points)
    }
  }

  const rig = await runGrow(context, {
    op: 'grow_motion_rig', label: 'Making the engines\' rig from this character', params: {},
    inputs: [{ name: 'character.glb', stage: 'rig', role: 'character' }],
  })
  const rigBytes = rig.files.get('rig.glb')
  if (!rigBytes) throw new Error('The rig step finished without its rig.glb.')

  const engine = engineForMotion(source)
  const weightStage = source.kind === 'words' ? STAGES.kimodo : source.mocap === 'gemx' ? STAGES.gemx : STAGES.flowhmr
  await motionBackend.weights(context, weightStage, 'Fetching the motion model')
  const video = film ? film.bytes : source.kind === 'video' ? await videoBytes(context, source) : null
  const engineArgs = source.kind === 'words'
    ? kimodoArgs({ prompt: source.prompt, seconds: source.seconds, seed, loop: source.loop, inPlace: source.inPlace })
    : source.mocap === 'gemx'
      ? gemxArgs(seed, source.kind === 'video-model')
      : flowhmrArgs(seed, source.kind === 'video-model')
  const outFiles = motionFilesFor(source)
  const made = await motionBackend.engine(context, {
    label: engine.label, engine: engine.engine, tool: engine.tool, card: 'fast',
    args: engineArgs,
    inputs: [{ name: ENGINE_RIG, bytes: rigBytes }, ...video ? [{ name: MOTION_VIDEO, bytes: video }] : []],
  }, async (outcome) => {
    const files: { path: string; bytes: Uint8Array }[] = []
    for (const file of outFiles) {
      if (!file.required && !await hasOutFile(outcome, file.out)) continue
      files.push({ path: file.path, bytes: await outFile(outcome, file.out) })
    }
    return { files, result: outcome.result }
  }, (value) => {
    const said = (value.result as { metrics?: { frames?: unknown; seconds?: unknown } }).metrics
    return typeof said?.frames === 'number' ? `${said.frames} frames${typeof said.seconds === 'number' ? `, ${said.seconds} s` : ''}` : 'Made'
  })

  const keep = context.step('Keeping the motion', 'app')
  for (const [index, file] of made.files.entries()) {
    await context.write(runFileOf(file.path), file.bytes)
    keep.progress((index + 1) / made.files.length, file.path)
  }
  keep.done(`${made.files.length} files`)
  const measured = motionMeasures(made.result, seed)

  let curves = made.files.find((file) => file.path === 'engine/curves.json')!
  if (source.kind === 'words' && source.physicsPolish) {
    const soma = made.files.find((file) => file.path === 'engine/soma.npz')
    if (!soma) throw new Error('Kimodo finished without soma.npz, which ProtoMotions 3 physics polish requires.')
    await motionBackend.weights(context, STAGES.proto, 'Fetching ProtoMotions 3 physics tracker')
    const polished = await motionBackend.engine(context, {
      label: 'Polishing motion physics (ProtoMotions 3)', engine: 'proto', tool: 'polish', card: 'fast',
      args: protoArgs(seed, { loop: source.loop, seconds: source.seconds, inPlace: source.inPlace }),
      inputs: [{ name: ENGINE_RIG, bytes: rigBytes }, { name: 'soma.npz', bytes: soma.bytes }],
    }, async (outcome) => {
      const files: { path: string; bytes: Uint8Array }[] = []
      for (const file of PROTO_FILES) {
        if (!file.required && !await hasOutFile(outcome, file.out)) continue
        files.push({ path: file.path, bytes: await outFile(outcome, file.out) })
      }
      return { files, result: outcome.result }
    }, (value) => {
      const m = (value.result as { metrics?: { trackingError?: unknown } }).metrics
      return typeof m?.trackingError === 'number' ? `Mean tracking error ${(m.trackingError * 100).toFixed(1)} cm` : 'Polished'
    })
    for (const file of polished.files) await context.write(runFileOf(file.path), file.bytes)
    const protoCurves = polished.files.find((file) => file.path === 'proto/curves.json')
    if (protoCurves) curves = protoCurves
    const pm = (polished.result as { metrics?: Record<string, unknown> }).metrics ?? {}
    if (typeof pm.trackingError === 'number') extra.metrics.push({ id: 'protoErrorCm', label: 'ProtoMotions tracking error', value: Math.round(pm.trackingError * 1000) / 10, unit: 'cm', group: 'physics' })
    if (typeof pm.footSkateAfter === 'number') extra.metrics.push({ id: 'protoFootSkate', label: 'ProtoMotions foot skate', value: pm.footSkateAfter, unit: 'm/s', group: 'physics' })
  }
  const loops = source.kind === 'words' && source.loop
  const carried = await runGrow(context, {
    op: 'grow_motion', label: 'Carrying the motion onto the character', inputs: [{ name: 'character.glb', stage: 'rig', role: 'character' }],
    extra: [{ name: 'curves.json', bytes: curves.bytes }, { name: ENGINE_RIG, bytes: rigBytes }, ...hair, ...points ? [{ name: 'film.json', bytes: points }] : []],
    params: {
      words: clipWords(source), source: source.kind, seed,
      ...source.kind === 'words' ? { seconds: loops ? Math.min(source.seconds, 8) : source.seconds, loop: source.loop, inPlace: loops && source.inPlace } : {},
      ...film ? { seconds: film.seconds } : {},
    },
  })
  return { metrics: [...extra.metrics, ...rig.metrics, ...measured.metrics, ...carried.metrics], gates: [...extra.gates, ...rig.gates, ...measured.gates, ...carried.gates] }
}
