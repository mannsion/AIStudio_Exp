import type { H3Capability, H3MediaLookup, H3Pin, H3Spec } from './types'

/**
 * What H3 and its two workflows take, as data. The validator, the token counter and the compiler
 * read the limits; the Shots help and the agent's docs read the table. Everything H3 accepts is allowed: only what the nodes or the
 * workflows cannot take is a hard limit, and the untrained (lengths past 15 s, canvases past 768×1344) is only warned about.
 */
export const H3_SPEC_LIMITS = {
  /** reference pictures, videos and audio clips, and the files of all three together */
  pictures: 9,
  videos: 3,
  audios: 3,
  files: 12,
  /** the most seconds the reference videos together, and the reference audio together, may run (MiniMax's README) */
  referenceSeconds: 15,
  /** the workflows' picture guide slots (`guide_1…8`); on the reference model the first and last frame use two of them */
  picturePins: 8,
  /** guide clip slots (`guide_clip_1…4`) */
  clipPins: 4,
  /** audio pin slots (`audio_guide`, `audio_guide_2…4`) */
  audioPins: 4,
  /** the frames H3 was trained on: 4–15 s */
  trained: { min: 107, max: 362 },
  /** the frames `MiniMaxH3ImageToVideo` takes */
  node: { min: 5, max: 3600 },
  /** the most pixels one frame had in training (768 × 1344) */
  nativeArea: 768 * 1344,
  /** canvas sides are multiples of this */
  multiple: 32,
  /** a reference clip needs at least this many frames (the tooltip says 2–15 s, which is not enforced) */
  refClipMinFrames: 5,
  /** the workflows' bounds for a canvas side and for the steps */
  side: { min: 32, max: 2048 },
  steps: { min: 2, max: 60 },
} as const

/** The picture pins and the clip pins of a spec: a pin whose media is a video pins a clip (`guide_clip_N`), any other a picture (`guide_N`). */
export function splitPins(pins: readonly H3Pin[], media: H3MediaLookup): { pictures: H3Pin[]; clips: H3Pin[] } {
  const pictures: H3Pin[] = []
  const clips: H3Pin[] = []
  for (const pin of pins) (media(pin.key)?.kind === 'video' ? clips : pictures).push(pin)
  return { pictures, clips }
}

/**
 * The reference slot each exact frame of a References shot takes, after its pictures (`ref_N`, the number `<Picture N>` names).
 * The guides at frame 0 and the last frame are invisible to the text encoder, so the frames are wired as reference
 * pictures too and the prompt names them. A number is the frame's slot; null: no such frame, not References, or the nine slots are full.
 */
export function wiredFrames(spec: Pick<H3Spec, 'task' | 'first' | 'last' | 'pictures'>): { first: number | null; last: number | null } {
  const wired: { first: number | null; last: number | null } = { first: null, last: null }
  if (spec.task !== 'references') return wired
  let next = Math.min(spec.pictures.length, H3_SPEC_LIMITS.pictures)
  if (spec.first && next < H3_SPEC_LIMITS.pictures) wired.first = ++next
  if (spec.last && next < H3_SPEC_LIMITS.pictures) wired.last = ++next
  return wired
}

/** The task a checkpoint or LoRA file is named for: `fl2v…` runs the first/last-frame model, `ref2v…` the reference model. */
export const taskOfName = (name: string) => (/ref2v/i.test(name) ? 'references' : /fl2v/i.test(name) ? 'frames' : null)

/** A model or LoRA name as a person reads it: the path's last part without its `.safetensors`. */
export const shortName = (name: string) => name.split('/').pop()!.replace(/\.safetensors$/i, '')

const BOTH = ['frames', 'references'] as const

/** Every row of the capability table, in the plan's order. */
export const H3_CAPABILITIES: readonly H3Capability[] = [
  { id: 'words-only', label: 'Words only', tasks: ['frames'], node: 'MiniMaxH3ImageToVideo, no frames', field: 'words', max: null, help: 'A shot with no pins: H3 makes the picture and the sound from the words alone (text to audio-video).' },
  { id: 'first-frame', label: 'Exact first frame', tasks: ['frames'], node: 'MiniMaxH3ImageToVideo first_frame', field: 'first', max: 1, help: 'The shot opens on this picture, stretched to the canvas (image to video).' },
  { id: 'last-frame', label: 'Exact last frame', tasks: ['frames'], node: 'MiniMaxH3ImageToVideo last_frame', field: 'last', max: 1, help: 'The shot ends on this picture, cover-cropped to the canvas.' },
  { id: 'first-last', label: 'First and last frame', tasks: ['frames'], node: 'MiniMaxH3ImageToVideo first_frame + last_frame', field: 'first', max: 2, help: 'Both pictures at once. The same picture at both ends makes a seamless loop.' },
  { id: 'first-last-references', label: 'First and last frame on a reference shot', tasks: ['references'], node: 'MiniMaxH3AddGuide at frame 0 and -1', field: 'first', max: 2, help: 'The reference model has no first or last input, so they go in as guides at frame 0 and the last frame. It holds a frame-0 guide for that frame only, then takes its own framing.' },
  { id: 'picture-pins', label: 'Pictures at any frame', tasks: [...BOTH], node: 'MiniMaxH3AddGuide(image, frame_idx), chained', field: 'pins', max: 8, help: 'Keyframe completion: pictures pinned along the shot, H3 fills in the motion between them. -1 is the last frame.' },
  { id: 'clip-pins', label: 'A clip at any frame', tasks: [...BOTH], node: 'MiniMaxH3AddGuide(image = clip of 17k+5 frames, audio, frame_idx)', field: 'pins', max: 4, help: 'A video pinned from a frame on, cut to H3\'s frame grid, with or without its own sound.' },
  { id: 'continue', label: 'Continue a take', tasks: [...BOTH], node: 'MiniMaxH3AddGuide(clip, audio) at frame 0', field: 'continueFrom', max: 1, help: 'The last frames of a take (22 by default) open this shot, with or without their sound, so motion, voices and room carry on.' },
  { id: 'audio-pins', label: 'Audio at a frame', tasks: [...BOTH], node: 'MiniMaxH3AddGuide(audio, frame_idx)', field: 'audioPins', max: 4, help: 'A line to lip-sync, a song or an effect placed at a frame; cropped to the shot.' },
  { id: 'reference-pictures', label: 'Reference pictures', tasks: ['references'], node: 'MiniMaxH3ReferenceToVideo ref_image_N', field: 'pictures', max: 9, help: 'Subjects, places, objects and looks the words point at (<Picture N>), each scaled to the canvas area (match) or kept up to a 2048 pixel short edge (max).' },
  { id: 'reference-videos', label: 'Reference videos', tasks: ['references'], node: 'MiniMaxH3ReferenceToVideo ref_video_N', field: 'videos', max: 3, help: 'A video to edit, continue, follow for motion and structure, or take something from. Cut to the 17k+5 grid, so a tail keeps the end.' },
  { id: 'reference-video-sound', label: 'A reference video\'s own sound', tasks: ['references'], node: 'MiniMaxH3ReferenceToVideo ref_video_audio_N', field: 'videos', max: 3, help: 'The video\'s soundtrack goes in beside it, kept fully, partly, as a reference or weakly.' },
  { id: 'reference-audio', label: 'Reference audio', tasks: ['references'], node: 'MiniMaxH3ReferenceToVideo ref_audio_N', field: 'audios', max: 3, help: 'A voice to speak with, music to follow, or a sound to copy.' },
  { id: 'retention', label: 'Retention per reference', tasks: ['references'], node: 'prompt retention_analysis', field: 'pictures', max: null, help: 'How much of each reference the shot keeps: fully, partially, only its look, or loosely.' },
  { id: 'video-edit', label: 'Video editing', tasks: ['references'], node: 'a reference video with use edit', field: 'videos', max: 3, help: 'Restyle, replace or change a source video: the target is an edited version of it.' },
  { id: 'motion-transfer', label: 'Motion and structure transfer', tasks: ['references'], node: 'a reference video with use structure', field: 'videos', max: 3, help: 'The shot follows the motion and structure of a video with other subjects and looks.' },
  { id: 'voice', label: 'Voice cloning and voice consistency', tasks: ['references'], node: 'a reference audio with use voice and a speaker id', field: 'audios', max: 3, help: 'A speaker speaks in the voice of a clip, shot after shot.' },
  { id: 'control', label: 'Control video', tasks: [...BOTH], node: 'ModelPatchLoader + MiniMaxH3FunControlNetApply', field: 'control', max: 1, help: 'Pose, depth, canny, HED, MLSD, scribble, layout or gray: from a source video (read per frame, or already a map) or from a keyframed pose rig; strength, start and end.' },
  { id: 'inpaint', label: 'Inpaint a region of a video', tasks: [...BOTH], node: 'Fun ControlNet inpaint: a mask over a source video', field: 'control', max: 1, help: 'The white of the mask (a picture or a video) is regenerated over the source video; the rest is kept.' },
  { id: 'blocking-layout', label: 'Blocking layout control', tasks: [...BOTH], node: 'MiniMaxH3FunControlNetApply (layout video made from the blocking track)', field: 'layout', max: 1, help: 'Each person and prop of the blocking track drawn as its own colour over the frames, so the boxes keep their places; strength, start and end (0.9, 0 to 70% of the steps by default).' },
  { id: 'blocking-depth', label: 'Depth of the set', tasks: [...BOTH], node: 'MiniMaxH3FunControlNetApply (depth of the plate or the depth video)', field: 'layout', max: 1, help: 'The set\'s depth is applied after the layout (strength 0.3 by default): a plate repeated for every frame when the camera is pinned to it, or a depth video rendered from the staged set over every frame, so the room keeps its angle and its scale.' },
  { id: 'camera-shots', label: 'Several camera shots in one clip', tasks: [...BOTH], node: 'prompt [Shot N] At MM:SS.mmm', field: 'words', max: null, help: 'Cuts inside the generation, each at a time.' },
  { id: 'dialogue', label: 'Dialogue', tasks: [...BOTH], node: 'prompt', field: 'words', max: null, help: 'Speakers with voices, lines, voiceover, <scenetrans> and <cutoff>, in 11 languages; about 2.5 words a second.' },
  { id: 'sound-words', label: 'Soundscape and music in the words', tasks: [...BOTH], node: 'prompt overall_soundscape, non_diegetic_music', field: 'words', max: null, help: 'The prompt is the only control over the sound H3 makes.' },
  { id: 'style-effects', label: 'Style effects', tasks: [...BOTH], node: 'embedding:minimaxh3_*', field: 'words', max: null, help: 'Ten style embeddings (bullet time, four seasons, spiral ascent…) written into the prompt.' },
  { id: 'own-prompt', label: 'Your own exact prompt', tasks: [...BOTH], node: 'prompt', field: 'words', max: null, help: 'Replaces the written prompt with yours, as it is.' },
  { id: 'checkpoint', label: 'Checkpoint', tasks: [...BOTH], node: 'UNETLoader', field: 'sampling', max: 1, help: 'The Comfy-Org FL2VA or Ref2VA, FastH3, a merge or an INT8 ConvRot copy of any of them.' },
  { id: 'loras', label: 'LoRAs', tasks: [...BOTH], node: 'LoraLoaderModelOnly chain', field: 'sampling', max: null, help: 'Turbo, PDMD, style, motion and character LoRAs, any number, each with its strength.' },
  { id: 'steps', label: 'Steps, sampler, scheduler, seed', tasks: [...BOTH], node: 'the sampler nodes', field: 'sampling', max: null, help: 'The base models run 20 steps with res_multistep and simple; turbo LoRAs run 4 to 12.' },
  { id: 'shifts', label: 'Video and audio flow shifts', tasks: [...BOTH], node: 'MiniMaxH3SigmaShift', field: 'sampling', max: 1, help: 'The model\'s own are 12 for video and 3 for audio; 768p turbo LoRAs train at 6 and 3, FastH3 at 10 and 3.' },
  { id: 'attention', label: 'Attention and sparse attention', tasks: [...BOTH], node: 'ModelAttentionBackend, BlockSparseAttention', field: 'sampling', max: 1, help: 'Comfy Kitchen\'s INT8 attention or PyTorch\'s; block-sparse attention (Sol-Attn, VSA for FastH3 weights, SLA) with every setting of the node.' },
  { id: 'veda', label: 'Veda sparse attention', tasks: [...BOTH], node: 'Veda Sparse Attention (MiniMax H3), predictor in models/veda', field: 'sampling', max: 1, help: 'A learned predictor of the attention blocks that matter, at a generated sparsity (90 is the trained one); reference tokens stay dense unless their sparsity is set. A take counts as sparse only when its run says the kernel ran.' },
  { id: 'files', label: 'Text encoder and VAEs', tasks: [...BOTH], node: 'the loaders', field: 'sampling', max: null, help: 'The text encoder, the video VAE and the audio VAE files; unset uses the engine\'s own.' },
  { id: 'canvas', label: 'Canvas, length and frame rate', tasks: [...BOTH], node: 'the H3 latent nodes', field: 'frames', max: null, help: 'Sides in multiples of 32, 24 fps, frames on the 17k+5 grid: 4 to 15 s (107 to 362 frames) is trained, the node takes 5 to 3600.' },
  { id: 'output', label: 'Output encoding', tasks: [...BOTH], node: 'SaveVideo', field: 'sampling', max: 1, help: 'H.264 with the crf you set (18 unset).' },
  { id: 'hosted', label: 'Not available locally', tasks: [], node: 'MiniMax\'s hosted H3-Context-IR and H3-Regenerate-2K', field: 'words', max: null, help: 'The prompt rewriter and the 2K regeneration run only on MiniMax\'s servers: the agent writes the structured prompt, and local finishing comes later.' },
]
