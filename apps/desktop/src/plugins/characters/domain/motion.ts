import { H3_FAST_EDGE, h3Canvas, h3Frames, h3Problems, h3SecondsOf, H3_SECONDS } from '~/lib/video/h3'
import { renderH3Prompt } from '~/lib/video/h3-prompt'
import type { H3Clip, H3Tuning, H3Words } from '~/lib/video/types'
import type { Gate, Json, Metric } from '../contracts/types'

/**
 * The motion stage's rules as data (server/stages/motion.ts runs them): where the motion comes from (words for Kimodo, or a video of
 * the workspace for FlowHMR, one of the two), the prompt Kimodo is given, which videos may be named, what each engine writes and where
 * the run keeps each file, and the engine's own numbers as the run's. Pure, tested in tests/characters/motion.test.ts.
 */

/** The most words a motion may be described in. */
export const MOTION_WORDS_MAX = 600
/** The largest video that is followed: a few minutes of a phone's. */
export const MOTION_VIDEO_BYTES = 512 * 1024 ** 2

export type MocapEngine = 'gemx' | 'flowhmr'

export type MotionSource =
  | { kind: 'words'; words: string; prompt: string; seconds: number; loop: boolean; inPlace: boolean; physicsPolish: boolean }
  /** Words to MiniMax H3 (it films the character), then that film to GEM-X (body + fingers) or FlowHMR. */
  | { kind: 'video-model'; words: string; seconds: number; mocap: MocapEngine }
  | { kind: 'video'; video: string; mocap: MocapEngine }

/** The video area's files that can be followed: `video/…` as the Video plugin keeps them, an mp4, mov, webm or mkv, no folder tricks. */
const VIDEO_PATH = /^video(\/[A-Za-z0-9_][A-Za-z0-9._ -]{0,119}){1,6}\.(mp4|mov|webm|mkv)$/i
export const isVideoPath = (path: string) => VIDEO_PATH.test(path) && !path.includes('..')

/**
 * Kimodo's phrasing: it was trained on sentences that start "A person …". Words that already do keep their own; words that name the
 * motion alone ("walks forward") are given the subject; one full stop ends it.
 */
export function motionPrompt(words: string): string {
  const text = words.replace(/\s+/g, ' ').trim().replace(/[.!?\s]+$/, '')
  if (!text) return ''
  const starts = /^(a|the) (person|man|woman|character|figure)\b/i.exec(text)
  const sentence = starts ? `A person${text.slice(starts[0].length)}` : `A person ${text.charAt(0).toLowerCase()}${text.slice(1)}`
  return `${sentence}.`
}

/**
 * Where the motion comes from, from the stage's settings: the words, or the video. Neither, or both, is said in words, since the
 * motion is made from one.
 */
export function motionSource(params: Record<string, Json>): MotionSource {
  const words = typeof params.words === 'string' ? params.words.trim() : ''
  const video = typeof params.video === 'string' ? params.video.trim() : ''
  const from = params.from === 'video-model' ? 'video-model' : 'kimodo'
  const mocap: MocapEngine = params.mocap === 'flowhmr' ? 'flowhmr' : 'gemx'
  const physicsPolish = params.physicsPolish === true
  if (words && video) throw new Error('Give words or a video, not both: the motion is made from one of them. Clear the other.')
  if (!words && !video) throw new Error('Say what the character does (the Words setting, such as "walks forward and waves with the right hand"), or name a video to follow.')
  if (video && from === 'video-model') throw new Error('The video model makes its own video from the words: clear the Video setting, or make the motion with Kimodo.')
  if (from === 'video-model') {
    if (words.length > MOTION_WORDS_MAX) throw new Error(`Say the motion in at most ${MOTION_WORDS_MAX} characters.`)
    if (params.loop === true) throw new Error('A seamless cycle is made by Kimodo: the video model films one action, not a loop. Turn the cycle off, or make the motion with Kimodo.')
    if (physicsPolish) throw new Error('Physics polish (ProtoMotions 3) runs on Kimodo SOMA motions only. Turn physics polish off, or make the motion with Kimodo.')
    return { kind: 'video-model', words, seconds: typeof params.seconds === 'number' ? params.seconds : 5, mocap }
  }
  if (video) {
    if (!isVideoPath(video)) throw new Error('The video is a file in the workspace\'s video area: its path starts with video/ and ends in .mp4, .mov, .webm or .mkv.')
    if (physicsPolish) throw new Error('Physics polish (ProtoMotions 3) runs on Kimodo SOMA motions only. Turn physics polish off to follow a video.')
    return { kind: 'video', video, mocap }
  }
  if (words.length > MOTION_WORDS_MAX) throw new Error(`Say the motion in at most ${MOTION_WORDS_MAX} characters; Kimodo reads one or two sentences.`)
  const seconds = typeof params.seconds === 'number' ? params.seconds : 5
  return { kind: 'words', words, prompt: motionPrompt(words), seconds, loop: params.loop === true, inPlace: params.inPlace !== false, physicsPolish }
}

/** The words of what is wrong with the settings together, or null (registered with the stage's settings). */
export function motionProblem(params: Record<string, Json>): string | null {
  try {
    motionSource(params)
    return null
  } catch (error) {
    return error instanceof Error ? error.message : String(error)
  }
}

/** The words a clip is named from: the words asked for, else the video's file name. The anatomy op shortens and cleans it. */
export function clipWords(source: MotionSource): string {
  return source.kind === 'video' ? source.video.split('/').at(-1)?.replace(/\.[^.]+$/, '') ?? 'video' : source.words
}

/** The engine and tool each source is run by, and its weights' stage (server/gen/args.ts STAGES). */
export const MOTION_ENGINES = {
  words: { engine: 'kimodo', tool: 'motion', label: 'Making the motion from the words' },
  gemx: { engine: 'gemx', tool: 'mocap', label: 'Following the video with GEM-X (body and fingers)' },
  flowhmr: { engine: 'flowhmr', tool: 'mocap', label: 'Following the video with FlowHMR' },
  proto: { engine: 'proto', tool: 'polish', label: 'Polishing motion physics (ProtoMotions 3)' },
  video: { engine: 'gemx', tool: 'mocap', label: 'Following the video with GEM-X (body and fingers)' },
  'video-model': { engine: 'gemx', tool: 'mocap', label: 'Reading the film with GEM-X (body and fingers)' },
} as const

/** Resolve the engine descriptor for a motion source. */
export function engineForMotion(source: MotionSource) {
  if (source.kind === 'words') return MOTION_ENGINES.words
  if (source.mocap === 'flowhmr') {
    return source.kind === 'video-model'
      ? { engine: 'flowhmr' as const, tool: 'mocap' as const, label: 'Following the video the video model made (FlowHMR)' }
      : MOTION_ENGINES.flowhmr
  }
  return source.kind === 'video-model' ? MOTION_ENGINES['video-model'] : MOTION_ENGINES.gemx
}

/** What each engine writes into its `out` folder and where the run keeps each file (domain/files.ts gives their roles). */
type OutFile = { out: string; path: string; required: boolean }
const GEMX_FILES: readonly OutFile[] = [
  { out: 'clip.glb', path: 'engine/clip.glb', required: true },
  { out: 'curves.json', path: 'engine/curves.json', required: true },
]
const FLOWHMR_FILES: readonly OutFile[] = [
  { out: 'clip.glb', path: 'engine/clip.glb', required: true },
  { out: 'curves.json', path: 'engine/curves.json', required: true },
  { out: 'motion.npz', path: 'engine/motion.npz', required: false },
  { out: 'motion-original.npz', path: 'engine/motion-original.npz', required: false },
  { out: 'motion.json', path: 'engine/motion.json', required: false },
]
export const PROTO_FILES: readonly OutFile[] = [
  { out: 'clip.glb', path: 'proto/clip.glb', required: true },
  { out: 'curves.json', path: 'proto/curves.json', required: true },
]
export const MOTION_FILES: Record<MotionSource['kind'], readonly OutFile[]> = {
  words: [
    { out: 'clip.glb', path: 'engine/clip.glb', required: true },
    { out: 'curves.json', path: 'engine/curves.json', required: true },
    { out: 'soma.npz', path: 'engine/soma.npz', required: false },
  ],
  video: FLOWHMR_FILES,
  'video-model': FLOWHMR_FILES,
}
export function motionFilesFor(source: MotionSource): readonly OutFile[] {
  if (source.kind === 'words') return MOTION_FILES.words
  return source.mocap === 'gemx' ? GEMX_FILES : FLOWHMR_FILES
}

// ---- the video model: words to MiniMax H3, its film to FlowHMR -----------------------------------------------------------------

/** The reference picture's key and the name the words call it by (`{{Character}}`, which the H3 prompt writes as its subject). */
export const H3_REFERENCE_KEY = 'character'
export const H3_REFERENCE_NAME = 'Character'
/** The canvas for a standing figure: H3's 9:16 on its Fast edge (704 × 1216). */
export const H3_CANVAS = h3Canvas('9:16', null, H3_FAST_EDGE)

/**
 * What FlowHMR needs of a film, said to H3 every time after the user's words: one person, the whole body in frame the whole time (a
 * foot or a head cut off is a motion lost), a camera that never moves and sits at chest height, a plain background, real time and no
 * cuts. No speech and no music, since nothing of the sound is read.
 */
export const H3_FIXED_WORDS = 'One person only, the whole body in frame from head to feet at every moment, the camera locked at chest height and never moving, a plain mid-grey background, real time, one continuous shot with no cuts.'
export const H3_STYLE = 'Plain studio footage, live-action, even soft light, a plain mid-grey background.'
export const H3_SOUNDSCAPE = 'Quiet footsteps and room tone only, no speech.'

/** The user's words as what the person does after the subject: no leading "A person", no closing stop. */
export function h3Action(words: string): string {
  const text = words.replace(/\s+/g, ' ').trim().replace(/[.!?\s]+$/, '').replace(/^(a|the) (person|man|woman|character|figure)\s+/i, '')
  return text.charAt(0).toLowerCase() + text.slice(1)
}

/**
 * The H3 request for a `video-model` motion: the reference model (Ref2VA) with the character's picture as the one subject, the words as
 * what it does and H3_FIXED_WORDS after them, `seconds` on H3's frame grid (4 to 15 s), the Fast 9:16 canvas, the run's seed, and the
 * prompt exactly as Scratch writes one (`renderH3Prompt`). Throws in words when H3's own rules find fault with it.
 */
export function h3Request(source: Extract<MotionSource, { kind: 'video-model' }>, seed: number): {
  clip: H3Clip; words: H3Words; prompt: string; tuning: H3Tuning; frames: number; seconds: number
} {
  const seconds = Math.min(H3_SECONDS.max, Math.max(H3_SECONDS.min, source.seconds))
  const clip: H3Clip = {
    task: 'references', seconds, width: H3_CANVAS.width, height: H3_CANVAS.height, first: null, last: null, guides: [], continueFrom: null, audioAt: null,
    pictures: [{ key: H3_REFERENCE_KEY, name: H3_REFERENCE_NAME, notes: 'the person in the picture', retention: 'fully_preserved' }], videos: [], audios: [], control: null,
  }
  const words: H3Words = {
    style: H3_STYLE, shots: [{ id: 'motion', at: 0, text: `{{${H3_REFERENCE_NAME}}} ${h3Action(source.words)}. ${H3_FIXED_WORDS}` }],
    speakers: [], lines: [], soundscape: H3_SOUNDSCAPE, music: '', summary: '', embeddings: [], raw: null,
  }
  const problems = h3Problems(clip, words)
  if (problems.length) throw new Error(`MiniMax H3 cannot make this clip: ${problems.join(' ')}`)
  // the engine's first mode (its default); the reference picture enters at full detail so that she stays herself; no LoRA, the sound pass off
  const tuning: H3Tuning = {
    mode: '', quality: 'final', steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'max', loras: [], seed, checkpoint: null,
    sound: { pass: 'off', steps: 8, denoise: 0.7 },
  }
  const frames = h3Frames(seconds)
  return { clip, words, prompt: renderH3Prompt(clip, words), tuning, frames, seconds: h3SecondsOf(frames) }
}

const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null

/** The engine's rows: [result key, id, label, unit]. A number it did not give is left out. */
const ENGINE_ROWS: readonly (readonly [string, string, string, string])[] = [
  ['frames', 'engineFrames', 'Frames the motion model made', ''],
  ['seconds', 'engineSeconds', 'Length the motion model made', 's'],
  ['generateSeconds', 'engineGenerateSeconds', 'Time generating the motion', 's'],
  ['loadSeconds', 'engineLoadSeconds', 'Time loading the models', 's'],
  ['runSeconds', 'engineRunSeconds', 'Time on the card', 's'],
  ['vramPeakMiB', 'engineVramMiB', 'Card memory at its peak', 'MiB'],
  ['vramPeakGB', 'engineVramGb', 'Card memory at its peak', 'GB'],
  ['bonesDriven', 'engineBones', 'Joints the video drives', ''],
  ['footSlideBefore', 'engineSlideBefore', 'Foot slide on its own rig before it was locked', 'm'],
  ['footSlide', 'engineSlide', 'Foot slide on its own rig after the lock', 'm'],
  ['footSkateBeforeCm', 'engineSkateBefore', 'Foot skate before the lock', 'cm'],
  ['footSkateAfterCm', 'engineSkateAfter', 'Foot skate after the lock', 'cm'],
  ['armFrames', 'engineArmFrames', 'Frames with an arm inside the body, lifted clear', ''],
]

/**
 * The engine result's own numbers as the run's (group `engine`), with the seed it used, and the one check: the motion is at least half
 * a second of frames (the anatomy op measures everything else on the character's own body).
 */
export function motionMeasures(result: unknown, seed: number): { metrics: Metric[]; gates: Gate[] } {
  const said = (typeof result === 'object' && result !== null ? (result as { metrics?: unknown }).metrics : null) ?? {}
  const values = typeof said === 'object' && said !== null ? said as Record<string, unknown> : {}
  const metrics: Metric[] = [{ id: 'seed', label: 'Seed', value: seed, unit: '', group: 'engine' }]
  for (const [key, id, label, unit] of ENGINE_ROWS) {
    const value = finite(values[key])
    if (value !== null) metrics.push({ id, label, value, unit, group: 'engine' })
  }
  const frames = finite(values.frames) ?? 0
  const gates: Gate[] = [{
    id: 'engineMotion', label: 'The motion model made a motion', ok: frames >= 15, value: frames, limit: 15, unit: 'frames', comparison: '>=',
    hint: 'Under half a second of frames came back.',
  }]
  return { metrics, gates }
}
