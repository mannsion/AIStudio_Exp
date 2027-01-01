import { engineRegistry, type PromptStyle } from '~/lib/engines'
import { enginePrompting, presetFor } from '~/lib/image-inference/prompting'
import { flattenLoras } from '~/lib/image-inference/loras'
import { resolveSetup, type PictureSetupValues } from '~/lib/picture-setup'
import type { VisionResult } from '~/lib/vision/types'
import { pngSize } from '~/server/image-runs/png'
import type { EditJob, GenerateJob } from '~/server/picture-jobs'
import type { StageExecutor } from '../../contracts/runner'
import type { Gate, Metric } from '../../contracts/types'
import { bodyOf, designWords, editWordsOf, hairOf, headTraits, portraitWords } from '../../domain/words'
import { seedOf } from '../gen/args'
import '../gen/params'
import { inStep, pictureStep } from '../gen/run'
import { HAIR_CUT, HEAD_CUT, hairPictureGates, headBox, type PortraitReading, portraitGates, portraitMetrics, readPortrait } from '../gen/portrait'
import { hairShownGates, hairSigns, readScalp, type ScalpReading, scalpGates, scalpMetrics } from '../gen/scalp'
import { DESIGN_ASPECT, poseGates, poseMetrics, readPose } from '../gen/tpose'

/**
 * Design: the character as one picture, from the brief. The whole body standing in a T pose (arms straight out, fingers apart, feet
 * apart, barefoot, neutral face, the head bald: hair is the hair model's, never drawn on the body), front view, long lens, plain
 * background; always an adult; bare where
 * the workspace allows adult content, else in plain underwear (domain/words.ts). Drawn on the brief's image engine, else the
 * workspace's default, with the workspace's picture setup for that engine (model, LoRAs, sampling), at the model's own size in a
 * square (gen/tpose.ts `DESIGN_ASPECT`: a T pose is as wide as it is tall; 2048×2048 on MiniMax H3 Image).
 * The picture is read by the vision service and must show one figure in a T pose with arms of full length (gen/tpose.ts: the span
 * from fingertip to fingertip at least 0.92 of the height) and a bare head (gen/scalp.ts: the scalp measured against the cheeks'
 * skin, in colour and in smoothness); these are measurements: the picture is drawn once, and a missed check is shown, never a reason to
 * draw again or to stop.
 * When the engine edits from a reference picture (instruction edits with references), two close-ups are drawn
 * in the same run with the same seed, each edited on the engine's edit workflow from a cut of the body picture enlarged
 * (gen/portrait.ts: the whole picture's face is too small for an edit to keep), square at the model's own size:
 * - the portrait, from the head (`HEAD_CUT`): the same bald head, so the face, the ears, the skull and the neck have the pixels the
 *   head's views, the face's texture and its shapes need (the views stage draws the head ring from it; the skeleton, the skin and
 *   the paint read its face). It must show one face, at least 35% of the picture's width, its eyes within 6° of level, and a bare
 *   head (gen/scalp.ts);
 * - the hair picture, from the head and shoulders (`HAIR_CUT`), when the brief describes hair: the same head with that hair, shown
 *   whole, which the hair stage's hair model alone reads. It must show one face, at least 20% of the width, level, and hair on the
 *   head (gen/scalp.ts `hairSigns`). A brief with a bald head or no hair said draws none: the character is bald.
 * Each is drawn once and read by the vision service as the body picture is; its checks are measurements.
 *
 * Params (gen/params.ts): `seed` (empty: new),
 * `prompt` (empty: the brief's description; set, it replaces the description words,
 * the adult, T pose, body and background words are still added in code). The whole prompt sent is in the first step's log and in
 * `words.json`.
 * Files: `concept.png` (role `concept`, image), `concept.vision.json` (role `design-points`, data), `head.png` (role
 * `portrait-source`, image: the head the portrait is drawn from), `portrait.png` (role `portrait`, image), `portrait.vision.json`
 * (role `portrait-points`, data), `head.wide.png` (role `hair-picture-source`, image), `hair.png` (role `hair-picture`, image),
 * `hair.vision.json` (role `hair-picture-points`, data), `words.json` (role `words`, data: every picture's words).
 */

/** The engine the design is drawn on and its workspace picture setup: the brief's engine, else the workspace's default engine. */
async function engineChoice(briefEngine: string): Promise<PictureSetupValues> {
  const { workspacePictureLevels } = await import('~/server/picture-setup/workspace')
  const workspaceDefault = resolveSetup(await workspacePictureLevels(null).catch(() => [])).values.engine
  const engine = briefEngine.trim() || workspaceDefault
  const values = resolveSetup(await workspacePictureLevels(engine).catch(() => [])).values
  // the workspace's setup belongs to another engine: the brief's engine runs with its own defaults
  return values.engine === engine ? values : resolveSetup([{ ref: { kind: 'workspace', id: engine, label: engine }, set: { engine } }]).values
}

/** How the engine wants its prompt written (its preset for the model's family) and whether its generation takes a negative prompt. */
async function engineWords(choice: PictureSetupValues): Promise<{ style: PromptStyle; negative: boolean; label: string; edits: boolean }> {
  const [{ agentDocStore }, { imageModelCatalog }, { readCatalog }, { loadWorkflow }] = await Promise.all([
    import('~/server/agent-docs/store'), import('~/server/image-inference/catalog'), import('~/server/catalog/store'), import('~/server/comfy/workflows'),
  ])
  const registry = engineRegistry(await readCatalog())
  if (!registry.image.some((engine) => engine.id === choice.engine)) throw new Error(`The image engine "${choice.engine}" is not installed. Pick another engine in the brief.`)
  const definition = registry.imageEngine(choice.engine)
  const [docs, catalog, workflow] = await Promise.all([agentDocStore.load(), imageModelCatalog(choice.engine).catch(() => null), loadWorkflow(definition.workflows.generate)])
  const { presets } = enginePrompting(docs.prompting, choice.engine)
  const named = choice.preset ? presets.find((preset) => preset.id === choice.preset) : undefined
  const modelName = choice.model || catalog?.defaultModel || null
  const model = modelName ? catalog?.models.find((option) => option.name === modelName) : undefined
  const style = (named ?? presetFor(presets, model?.lineage ?? [])).style
  // the portrait is an edit from the body picture: only an engine whose edits take an instruction and reference pictures draws one
  const edits = definition.editing.mode === 'instruction' && definition.editing.references && Boolean(definition.workflows.edit)
  return { style, negative: definition.guidance || Object.hasOwn(workflow.parameters, 'negative'), label: definition.label, edits }
}

/** What the design reaches out for: the engine and the words, the picture runner and the vision service (the tests swap them for fakes). */
export const designBackend = {
  /** The engine the design is drawn on and every picture's words, from the brief's engine, its cleaned description and its cleaned style. */
  async setup(input: { engine: string; description: string; style: string }) {
    const choice = await engineChoice(input.engine)
    const { modelPolicy } = await import('~/server/models-policy/policy')
    const adultContent = await modelPolicy().then((policy) => policy.nsfwAllowed, () => false)
    const body = bodyOf(adultContent)
    const fitted = await engineWords(choice)
    const words = designWords({ description: input.description, style: input.style, body }, fitted)
    // the body picture and the portrait are bald (the hair is the hair model's); only the hair picture wears the brief's hair
    const hair = hairOf(input.description)
    const edit = editWordsOf(choice.engine, fitted.style)
    const portrait = fitted.edits ? portraitWords(edit, undefined, headTraits(input.description), input.style) : null
    const hairPicture = fitted.edits && !hair.bald && hair.words ? portraitWords(edit, hair, headTraits(input.description), input.style, 'hair') : null
    return { choice, body, fitted, words, hair, portrait, hairPicture }
  },
  picture: pictureStep,
  async analyze(png: Uint8Array, signal: AbortSignal): Promise<VisionResult> {
    const { analyzePicture } = await import('~/server/vision')
    return await analyzePicture(png, { contentType: 'image/png', signal })
  },
}

export const design: StageExecutor = async (context) => {
  const { brief } = context.character
  const seed = seedOf(context.params.seed)
  const own = typeof context.params.prompt === 'string' ? context.params.prompt.trim() : ''
  const description = own || brief.description
  const styled = brief.style
  if (!description.trim()) throw new Error('Describe the character.')

  const setup = await inStep(context, 'Choosing the engine and the words', 'app', async (step) => {
    const chosen = await designBackend.setup({ engine: brief.engine, description, style: styled })
    const { choice, body, fitted, words, hair, portrait, hairPicture } = chosen
    step.log(`Engine: ${fitted.label}${choice.model ? ` · ${choice.model}` : ''}`)
    step.log(`Prompt style: ${fitted.style}${fitted.negative ? ', with a negative prompt' : ', no negative prompt'}`)
    step.log(body === 'bare' ? 'Bare: this workspace allows adult content.' : 'Plain underwear: this workspace does not allow adult content.')
    step.log(own ? 'Words: your own, in place of the brief\'s description.' : 'Words: the brief\'s description.')
    step.log(`Prompt: ${words.prompt}`)
    if (words.negative) step.log(`Negative: ${words.negative}`)
    step.log('The body and the portrait are drawn bald: hair is made by the hair model, from the hair picture alone.')
    step.log(portrait ? `Portrait prompt: ${portrait}` : `No portrait: ${fitted.label} cannot edit from a reference picture.`)
    if (portrait) step.log(hairPicture ? `Hair picture prompt: ${hairPicture}` : hair.bald || !hair.words ? 'No hair picture: the brief describes no hair (a bald head, or none said), so the character has none.' : 'No hair picture.')
    return chosen
  }, (value) => `${value.fitted.label}, ${value.body === 'bare' ? 'bare' : 'plain underwear'}`)
  const { choice, words } = setup
  await context.write({ path: 'words.json', kind: 'data', role: 'words', label: 'The words it was drawn from', layer: null, view: null },
    new TextEncoder().encode(JSON.stringify({ engine: choice.engine, model: choice.model, style: setup.fitted.style, body: setup.body, seed, ownWords: own || null, ...words, portrait: setup.portrait, hairPicture: setup.hairPicture }, null, 1)))

  const job: GenerateJob = {
    op: 'generate', engine: choice.engine, preset: choice.preset, model: choice.model || null, loras: choice.loras,
    prompt: words.prompt, ...words.negative ? { negative: words.negative } : {}, seed, aspect: DESIGN_ASPECT,
    steps: choice.steps, sampler: choice.sampler, scheduler: choice.scheduler, cfg: choice.cfg, vae: choice.vae, textEncoder: choice.textEncoder,
  }
  /** A picture's head measured for hair, as its own step: its scalp against its cheeks (gen/scalp.ts). */
  const bareHead = (png: Uint8Array, result: VisionResult, label: string) => inStep(context, label, 'app', async (step) => {
    const { decodeRgba } = await import('~/server/cutout')
    const picture = decodeRgba(png)
    const reading: ScalpReading = picture ? readScalp(picture, result) : { pixels: 0, hairShare: null, texture: null }
    if (reading.hairShare === null) step.log('The head could not be measured: no face with both eyes was found, or the head is cut off.')
    else step.log(`${reading.pixels} scalp pixels: ${(reading.hairShare * 100).toFixed(1)} % not skin-coloured, ${reading.texture} times as rough as the cheeks.`)
    return reading
  }, (value) => value.hairShare === null ? 'Not measured' : `${(value.hairShare * 100).toFixed(1)} % hair-coloured, roughness ${value.texture}×`)

  // the body picture: drawn once and read by the vision service (where the figure's body points are, so its pose is measured)
  const drawn = await designBackend.picture(context, 'Drawing the design', job, `${context.run.id}.concept`)
  const read = await inStep(context, 'Reading the pose', 'vision', async (step) => {
    try {
      const result = await designBackend.analyze(drawn.png, context.signal)
      return { result, reading: readPose(result) }
    } catch (error) {
      if (context.signal.aborted) throw error
      step.log(`The vision service could not read it: ${error instanceof Error ? error.message : String(error)}`)
      return null
    }
  }, (value) => value ? `${value.reading.people} ${value.reading.people === 1 ? 'figure' : 'figures'} found` : 'Not read')
  // the head is bare: measured on the picture's own pixels against the cheeks' skin (gen/scalp.ts)
  const bodyScalp = read ? await bareHead(drawn.png, read.result, 'Checking the head is bare') : null
  // a picture vision could not read has its pose unmeasured, which is shown as a missed check
  const gates: Gate[] = read && bodyScalp ? [...poseGates(read.reading), ...scalpGates(bodyScalp, 'design', 'design')] : [{ id: 'poseRead', label: 'Pose measured', ok: false, value: 0, limit: 1, unit: '', comparison: '>=', hint: 'The vision service could not read the picture. Check that vision is on and running.' }]
  const size = pngSize(drawn.png)
  await context.write({ path: 'concept.png', kind: 'image', role: 'concept', label: 'Design', layer: null, view: null }, drawn.png)
  if (read) {
    await context.write({ path: 'concept.vision.json', kind: 'data', role: 'design-points', label: 'What vision found in the design', layer: null, view: null },
      new TextEncoder().encode(JSON.stringify(read.result)))
  }
  const metrics: Metric[] = [
    { id: 'seed', label: 'Seed', value: seed, unit: '', group: 'Design' },
    { id: 'width', label: 'Width', value: size.width, unit: 'px', group: 'Design' },
    { id: 'height', label: 'Height', value: size.height, unit: 'px', group: 'Design' },
  ]
  if (read) metrics.push(...poseMetrics(read.reading, 'Pose'))
  if (bodyScalp) metrics.push(...scalpMetrics(bodyScalp, 'design', 'Design'))
  // the close-ups: the same character up close, each edited from a cut of the body picture
  const portraitPrompt = setup.portrait
  if (!portraitPrompt) {
    await inStep(context, 'Drawing the portrait', 'app', async () => {}, () => `Skipped: ${setup.fitted.label} cannot edit from a reference picture, so this design has no portrait.`)
    return { metrics, gates }
  }
  const body = drawn.png
  const figure = read?.result ?? null
  /** A square of the body picture about the figure's face, enlarged and kept beside the picture drawn from it; null when no face was found. */
  const cutOut = (label: string, cut: { widths: number; above: number; edge: number }, file: { path: string; role: string; label: string }) => inStep(context, label, 'app', async (step) => {
    const { cropRgba, decodeRgba, encodeRgba, resizeRgba } = await import('~/server/cutout')
    const box = figure ? headBox(figure, cut) : null
    const picture = box ? decodeRgba(body) : null
    if (!box || !picture) {
      step.log('No face was found on the figure, so the whole body picture is used.')
      return null
    }
    const edge = Math.max(box.width, cut.edge)
    const png = encodeRgba(resizeRgba(cropRgba(picture, box), edge, edge))
    step.log(`${box.width} px square at ${box.x}, ${box.y} of the body picture, enlarged to ${edge} px.`)
    await context.write({ path: file.path, kind: 'image', role: file.role, label: file.label, layer: null, view: null }, png)
    return png
  }, (value) => value ? 'Cut out' : 'Not found: the whole picture is used')

  /** One close-up: drawn once from its cut and read by the vision service; its checks are measurements. */
  const closeUp = async (what: {
    name: string; title: string; stem: string; reading: string; instruction: string; source: Uint8Array | null; sourceName: string; gatesOf: (reading: PortraitReading) => Gate[]
    /** What its head must be: `bald` (the portrait) or `hair` (the hair picture), measured on the picture (gen/scalp.ts). */
    head: 'bald' | 'hair'
  }) => {
    const edit: EditJob = {
      op: 'edit', engine: choice.engine, model: choice.model || null, loras: flattenLoras(choice.loras), textEncoder: choice.textEncoder,
      instruction: what.instruction, seed, image: what.source ? { name: what.sourceName, bytes: what.source } : { name: 'body.png', bytes: body }, size: '1:1', fit: 'reframe',
      steps: choice.steps, sampler: choice.sampler, scheduler: choice.scheduler, cfg: choice.cfg,
    }
    const made = await designBackend.picture(context, `Drawing the ${what.name}`, edit, `${context.run.id}.${what.stem}`)
    const face = await inStep(context, what.reading, 'vision', async (step) => {
      try {
        const result = await designBackend.analyze(made.png, context.signal)
        return { result, reading: readPortrait(result) }
      } catch (error) {
        if (context.signal.aborted) throw error
        step.log(`The vision service could not read it: ${error instanceof Error ? error.message : String(error)}`)
        return null
      }
    }, (value) => value ? `${value.reading.faces} ${value.reading.faces === 1 ? 'face' : 'faces'} found` : 'Not read')
    const scalp = face ? await bareHead(made.png, face.result, what.head === 'bald' ? 'Checking the head is bare' : 'Checking the hair is there') : null
    const checks: Gate[] = face && scalp ? [...what.gatesOf(face.reading), ...what.head === 'bald' ? scalpGates(scalp, what.stem, what.name) : hairShownGates(scalp, what.stem === 'hair' ? 'hairPicture' : what.stem, what.name)] : [{ id: `${what.stem}.read`, label: `${what.title} measured`, ok: false, value: 0, limit: 1, unit: '', comparison: '>=' as const, hint: `The vision service could not read the ${what.name}. Check that vision is on and running.` }]
    return { png: made.png, face, scalp, gates: checks }
  }

  // the portrait: the head as the body picture has it, large
  const head = await cutOut('Cutting the head out for the portrait', HEAD_CUT, { path: 'head.png', role: 'portrait-source', label: 'The head the portrait is drawn from' })
  const portrait = await closeUp({ name: 'portrait', title: 'Portrait', stem: 'portrait', reading: 'Reading the face', instruction: portraitPrompt, source: head, sourceName: 'head.png', gatesOf: portraitGates, head: 'bald' })
  const portraitSize = pngSize(portrait.png)
  await context.write({ path: 'portrait.png', kind: 'image', role: 'portrait', label: 'Portrait', layer: null, view: null }, portrait.png)
  if (portrait.face) {
    await context.write({ path: 'portrait.vision.json', kind: 'data', role: 'portrait-points', label: 'What vision found in the portrait', layer: null, view: null },
      new TextEncoder().encode(JSON.stringify(portrait.face.result)))
  }
  metrics.push(
    { id: 'portrait.width', label: 'Width', value: portraitSize.width, unit: 'px', group: 'Portrait' },
    { id: 'portrait.height', label: 'Height', value: portraitSize.height, unit: 'px', group: 'Portrait' },
  )
  if (portrait.face) metrics.push(...portraitMetrics(portrait.face.reading))
  if (portrait.scalp) metrics.push(...scalpMetrics(portrait.scalp, 'portrait', 'Portrait'))
  gates.push(...portrait.gates)

  // the hair picture: the hair the brief describes, worn down and whole, for the hair model
  const hairPrompt = setup.hairPicture
  if (!hairPrompt) {
    await inStep(context, 'Drawing the hair picture', 'app', async () => {}, () => 'Skipped: the brief describes no hair (a bald head, or none said), so the character has none.')
    return { metrics, gates }
  }
  const wide = await cutOut('Cutting the head and shoulders out for the hair picture', HAIR_CUT, { path: 'head.wide.png', role: 'hair-picture-source', label: 'The head and shoulders the hair picture is drawn from' })
  const hair = await closeUp({ name: 'hair picture', title: 'Hair picture', stem: 'hair', reading: 'Reading the hair picture', instruction: hairPrompt, source: wide, sourceName: 'head.wide.png', gatesOf: hairPictureGates, head: 'hair' })
  await context.write({ path: 'hair.png', kind: 'image', role: 'hair-picture', label: 'Hair picture', layer: null, view: null }, hair.png)
  if (hair.face) {
    await context.write({ path: 'hair.vision.json', kind: 'data', role: 'hair-picture-points', label: 'What vision found in the hair picture', layer: null, view: null },
      new TextEncoder().encode(JSON.stringify(hair.face.result)))
  }
  if (hair.scalp) metrics.push({ id: 'hairPicture.hairSigns', label: 'Signs of hair on the head (1 or more: hair)', value: hairSigns(hair.scalp), unit: '', group: 'Hair picture' })
  if (hair.face) metrics.push(...portraitMetrics(hair.face.reading, 'Hair picture', 'hairPicture'))
  gates.push(...hair.gates)
  return { metrics, gates }
}
