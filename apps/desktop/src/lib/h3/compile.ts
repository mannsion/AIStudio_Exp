import { H3_SPEC_LIMITS as LIMITS, splitPins, wiredFrames } from './capability'
import { h3SplitTurbo, h3Tuned } from '~/lib/video/h3-sampling'
import { H3_FPS, frameAtSeconds } from './grid'
import { specNotes, specWarnings } from './notes'
import { type H3Names, specPrompt } from './prompt'
import { specTokens } from './tokens'
import type { H3Compiled, H3MediaLookup, H3Spec } from './types'
import { specProblems } from './validate'
import { presetProblems } from './presets'

/**
 * A spec compiled for ComfyUI: which workflow, every workflow parameter (the uploaded files apart,
 * which come back by parameter name and media key), the stages of `models/comfyui.json` to fetch first, the exact prompt, the
 * tokens, and the problems, notes and warnings. Nothing is rewritten: a first frame beside references becomes a guide and a
 * reference picture, never a choice of another model, and a spec with problems compiles all the same (its `problems` say it
 * cannot run).
 */

/** What the compiler needs of the video engine's declaration (`VideoEngine`, src/lib/engines/types.ts). */
export type H3CompileEngine = {
  /** the stage every run needs (text encoder, VAEs) */
  support: string
  workflows: { frames?: string; generate: string }
  control?: { stage: string; patch: string } | null
  embeddings?: { stage: string } | null
}

export type H3CompileOptions = {
  engine: H3CompileEngine
  /** the facts of every media key the spec names */
  media: H3MediaLookup
  /** the pool names of media keys: a reference picture with no name of its own takes it in the prompt */
  names?: H3Names
  /**
   * The blocking track's layout, made by the caller (which this module cannot import): `track` is the
   * `LayoutTrack` as JSON (`control_layout_track`), `depthPlate` the media key of the set plate for the depth control when the
   * camera is pinned to it, `depthVideo` the media key of a per-frame depth video from the staged set (one depth map per frame, rendered
   * from the shot's own camera; the workflow scales it to the canvas). When both are given the video wins and the plate is not sent.
   * Sent when the spec has a `layout` and a `blocking` track; without this option the layout is not sent.
   */
  layout?: { track: string; depthPlate?: string | null; depthVideo?: string | null }
  /**
   * Save the take's AV latent as the run's second output (`save_latent`: the relay's save node writes it, the runner fetches it beside
   * the video and the take keeps it as its `latent.safetensors` side, which the shot that continues the take sends as `continue_latent`).
   * The caller asks for it where something will read it: the ladder's blocking and take passes and a shot a later shot continues from
   * (ops/shots.ts). Off by default: a latent nobody reads only fills the worker's output folder.
   */
  saveLatent?: boolean
}

/** The parameter each sparse attention method sets (Veda's node takes its generated sparsity as its own input). */
/** The stage of `models/comfyui.json` holding the TAEH3 decoder ComfyUI previews an H3 latent with. */
const PREVIEW_STAGE = 'minimax-h3-taeh3'
const SPARSE_PARAM = { vsa: 'sparse_vsa', 'sol-attn': 'sparse_tau', sla: 'sparse_sla', veda: 'sparse_veda' } as const
/** The control types a video is read into per frame (`control_pre`). */
const READ_FROM_VIDEO: readonly string[] = ['pose', 'depth', 'canny']

export function compileSpec(spec: H3Spec, { engine, media, names, layout: blockingLayout, saveLatent }: H3CompileOptions): H3Compiled {
  const references = spec.task === 'references'
  const workflow = (references ? engine.workflows.generate : (engine.workflows.frames ?? 'minimax-h3-fl2va')) as H3Compiled['workflow']
  const params: H3Compiled['params'] = {}
  const files: Record<string, string> = {}
  // the exact frames of a References shot are reference pictures too, in the slots after its subjects, so the prompt names them
  const wired = wiredFrames(spec)
  const prompt = specPrompt(spec, names, { first: wired.first, last: wired.last })
  // the weights in use set their own sampling (src/lib/video/h3-sampling.ts): a speed LoRA or distilled checkpoint its steps, sampler,
  // scheduler and shifts; concept LoRAs on a turbo LoRA less turbo and 12+ steps; what the user set (`fixed`) stays
  const tuned = h3Tuned(spec.sampling.model, { steps: spec.sampling.steps, sampler: spec.sampling.sampler, scheduler: spec.sampling.scheduler, shift: spec.sampling.shift, loras: spec.sampling.loras.map(({ name, strength }) => ({ name, strength })) }, spec.sampling.fixed)
  const sampling = { ...spec.sampling, steps: tuned.run.steps, sampler: tuned.run.sampler, scheduler: tuned.run.scheduler, shift: tuned.run.shift, loras: spec.sampling.loras.map((lora, index) => ({ ...lora, strength: tuned.run.loras[index]!.strength })) }

  // ---- the exact frames: inputs of the first/last-frame node; on the reference model guides at 0 and -1 (and reference pictures)
  let guide = 0
  const putGuide = (key: string, frame: number) => {
    if (guide >= LIMITS.picturePins) return
    guide += 1
    files[`guide_${guide}`] = key
    params[`guide_${guide}_frame`] = frame
  }
  if (references) {
    if (spec.first) putGuide(spec.first, 0)
    if (spec.last) putGuide(spec.last, -1)
  } else {
    if (spec.first) files.first = spec.first
    if (spec.last) files.last = spec.last
  }

  // ---- pictures and clips pinned at frames, audio pinned at frames, a continued take
  const pins = splitPins(spec.pins, media)
  for (const pin of pins.pictures) putGuide(pin.key, pin.frame)
  for (const [index, pin] of pins.clips.slice(0, LIMITS.clipPins).entries()) {
    const slot = index + 1
    files[`guide_clip_${slot}`] = pin.key
    params[`guide_clip_${slot}_frame`] = pin.frame
    params[`guide_clip_${slot}_audio`] = pin.sound && media(pin.key)?.hasAudio !== false
  }
  for (const [index, pin] of spec.audioPins.slice(0, LIMITS.audioPins).entries()) {
    const slot = index === 0 ? 'audio_guide' : `audio_guide_${index + 1}`
    files[slot] = pin.key
    params[`${slot}_frame`] = pin.frame
  }
  if (spec.continueFrom) {
    files.continue_clip = spec.continueFrom.key
    // the take's saved AV latent goes beside its clip; both are sent and the workflow prefers the latent
    if (spec.continueFrom.latent) files.continue_latent = spec.continueFrom.latent
    params.continue_audio = spec.continueFrom.sound && media(spec.continueFrom.key)?.hasAudio !== false
  }

  // ---- the reference model's inputs (the first/last-frame workflow has none; a spec that has them there carries the problem)
  if (references) {
    for (const [index, picture] of spec.pictures.slice(0, LIMITS.pictures).entries()) files[`ref_${index + 1}`] = picture.key
    if (spec.first && wired.first !== null) files[`ref_${wired.first}`] = spec.first
    if (spec.last && wired.last !== null) files[`ref_${wired.last}`] = spec.last
    for (const [index, video] of spec.videos.slice(0, LIMITS.videos).entries()) {
      files[`ref_video_${index + 1}`] = video.key
      params[`ref_video_audio_${index + 1}`] = video.audio
    }
    for (const [index, audio] of spec.audios.slice(0, LIMITS.audios).entries()) files[`ref_audio_${index + 1}`] = audio.key
    params.ref_detail = sampling.refDetail
  }

  // ---- the control: a video (read per frame, or already the map), a keyframed pose rig, a mask over a source video, and the
  // blocking track's layout with the set plate's depth; every one of them goes through the same Fun ControlNet patch
  const extra: string[] = []
  const control = spec.control
  const layout = spec.layout && spec.blocking && blockingLayout ? blockingLayout : null
  if (!engine.control) {
    if (control) extra.push('This video engine declares no Fun ControlNet patch, so the shot cannot follow a control: remove the control.')
    if (layout) extra.push('This video engine declares no Fun ControlNet patch, so the shot cannot follow its blocking layout: remove the layout.')
  } else if (control || layout) {
    params.control_patch = engine.control.patch
  }
  if (control && engine.control) {
    params.control_strength = control.strength
    params.control_start = control.start
    params.control_end = control.end
    if (control.type === 'inpaint') {
      files[media(control.mask)?.kind === 'video' ? 'control_mask_video' : 'control_mask'] = control.mask
      files.control_source = control.source.key
    } else if (control.source.kind === 'video') {
      files.control_video = control.source.key
      if (control.source.preprocess && READ_FROM_VIDEO.includes(control.type)) {
        params.control_pre = control.type
        params.control_resolution = Math.min(4096, Math.max(64, Math.round(Math.min(spec.width, spec.height) / 64) * 64))
      }
    } else {
      // the rig's poses keyed at their frames, interpolated per frame by the workflow
      const rig = control.source.rig
      const keys = rig.keys.map((key) => ({ frame: frameAtSeconds(key.at, spec.frames), pose: key.pose })).sort((a, b) => a.frame - b.frame)
      params.control_pose_track = JSON.stringify({ width: rig.width, height: rig.height, frames: spec.frames, keys })
    }
  }
  if (spec.layout && layout && engine.control) {
    params.control_layout_track = layout.track
    params.control_layout_strength = spec.layout.strength
    params.control_layout_start = spec.layout.start
    params.control_layout_end = spec.layout.end
    // the depth follows the layout: the staged set's depth video (a key of its own video, one map per frame) when the caller has one,
    // else the set plate's depth when the camera is pinned to the plate (a key of the plate's own picture); the video wins
    const depthKey = layout.depthVideo || layout.depthPlate
    if (spec.layout.depth && depthKey) {
      files[layout.depthVideo ? 'control_depth_video' : 'control_depth_plate'] = depthKey
      params.control_depth_strength = spec.layout.depth.strength
      params.control_depth_start = spec.layout.depth.start
      params.control_depth_end = spec.layout.depth.end
      // the plate's depth map is read at the canvas's short edge (the same size the control video's preprocessors use); a depth video
      // is already depth and the workflow scales it to the canvas, so it takes no part in this size
      params.control_resolution ??= Math.min(4096, Math.max(64, Math.round(Math.min(spec.width, spec.height) / 64) * 64))
    }
  }

  // ---- sampling
  if (sampling.model) params.model = sampling.model
  // the speed LoRA goes through the turbo LoRA node (bypass adapter), the rest through the LoRA chain
  const split = h3SplitTurbo(sampling.loras.map(({ name, strength }) => ({ name, strength })))
  if (split.turbo) {
    params.turbo_lora = split.turbo.name
    params.turbo_lora_strength = split.turbo.strength
  }
  params.loras = split.rest
  params.steps = sampling.steps
  params.sampler = sampling.sampler
  params.scheduler = sampling.scheduler
  if (sampling.shift) {
    params.shift_video = sampling.shift.video
    params.shift_audio = sampling.shift.audio
  }
  params.attention = sampling.attention === 'kitchen' ? 'comfy kitchen attention' : 'pytorch attention'
  const sparse = sampling.sparse
  // VSA has no input on the reference workflow (a problem the validator names)
  if (sparse && !(references && sparse.method === 'vsa')) {
    params[SPARSE_PARAM[sparse.method]] = sparse.value
    if (sparse.method === 'veda') {
      // the predictor's file; the sparsity of the reference tokens, dense (0) on a shot with references unless one is set
      if (sparse.predictor) params.veda_predictor = sparse.predictor
      const reference = sparse.referenceSparsity ?? (references ? 0 : null)
      if (reference !== null) params.veda_reference = reference
    } else {
      params.sparse_sink = sparse.sink
      params.sparse_extra = sparse.extraTokens
      params.sparse_min_tokens = sparse.minTokens
    }
    params.sparse_start = sparse.start
    params.sparse_end = sparse.end
    params.sparse_dense_blocks = sparse.denseBlocks
    params.sparse_verbose = sparse.verbose
  }
  if (sampling.files.textEncoder) params.text_encoder = sampling.files.textEncoder
  // a LightVAE file decodes only (`vae_light`, the workflow's VAEDecode): the full VAE keeps encoding the guides and references
  if (sampling.files.vae) params[/lightvae/i.test(sampling.files.vae) ? 'vae_light' : 'vae'] = sampling.files.vae
  if (sampling.files.audioVae) params.audio_vae = sampling.files.audioVae
  if (sampling.crf !== null) params.crf = sampling.crf

  // ---- the shot
  params.width = spec.width
  params.height = spec.height
  params.length = spec.frames
  params.fps = H3_FPS
  params.seed = spec.seed
  params.prompt = prompt
  // the take's AV latent as a second output when asked (`saveLatent`): always sent, so the workflow's save node is
  // dropped by its own `_when` on every other take and no latent piles up on the worker's output folder
  params.save_latent = saveLatent === true

  // ---- the files to fetch first: support, the checkpoint and the LoRAs, the control's patch, the style embeddings
  const embeddings = spec.words.embeddings.some((name) => name.trim()) || /(?:^|\s)embedding:/.test(prompt)
  if (embeddings && !engine.embeddings) extra.push('This video engine declares no style embeddings, so the shot\'s style effects cannot be loaded: remove them from the words.')
  const stages = new Set<string>()
  if (engine.support) stages.add(engine.support)
  // the TAEH3 preview decoder goes with every run: the engines run `--preview-method taesd`, and without the file ComfyUI falls back to
  // latent2rgb previews, which say little about a video latent
  stages.add(PREVIEW_STAGE)
  if (sampling.stage) stages.add(sampling.stage)
  for (const lora of sampling.loras) if (lora.stage) stages.add(lora.stage)
  for (const stage of sampling.stages ?? []) stages.add(stage)
  if ((control || layout) && engine.control) stages.add(engine.control.stage)
  if (embeddings && engine.embeddings) stages.add(engine.embeddings.stage)

  return {
    workflow,
    params,
    files,
    stages: [...stages],
    prompt,
    tokens: specTokens(spec, media),
    problems: [...specProblems(spec, media), ...extra],
    notes: specNotes(spec, media),
    // the LoRA and checkpoint rules are advice: the run goes as it is set
    warnings: [...specWarnings(spec), ...presetProblems(spec.sampling, spec.task), ...references && sparse?.method === 'vsa' ? ['VSA has no input on the reference workflow: this shot runs dense attention.'] : [], ...tuned.notes],
  }
}
