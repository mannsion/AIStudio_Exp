import type { StageContext, StageExecutor, StageResult } from '../../contracts/runner'
import type { Gate, Metric } from '../../contracts/types'
import { CAMERAS, SIDE_ELEVATION, VIEW_SIZE, bodyToBustPixel, cameraRecords, faceDepth, type BustFrame, type CameraId } from '../../domain/cameras'
import { HEAD_RING_ROLES, headRingPath, pointsFile } from '../../domain/files'
import {
  BACK_VIEWS, eyeCheck, eyesOf, facesSeen, headViewGates, matteViews, viewGates, type BackReading,
} from '../gen/gates'
import {
  STAGES, bustMatteArgs, guessArgs, guidesArgs, heroFrameArgs, matteArgs, portraitFrameArgs, seedOf, viewEdit,
} from '../gen/args'
import '../gen/params'
import { engineStep, fetchWeights, inStep, outFile, pictureStep } from '../gen/run'
import { runGrow } from './grow'

/**
 * Views: the design drawn again from the ten known cameras (domain/cameras.ts), the way the People flow drew them
 * (backup/people-pipeline-2026-11-11, server/steps.ts `guidedViews`, engine `qwen-views`):
 *
 * 1. `comfy hero-frame`: the design cut out and framed as the rig's front camera sees it.
 * 2. `espalier shape` single view: Pixal3D builds the framed design into a quick painted 3D guess, held to its pixels.
 * 3. `blender guides`: the guess rendered from the ten cameras, in depth (the guides) and in its own colours (the renders).
 * 4. Nine views (every camera but the front, which is the design itself): Qwen-Image 2.1 Edit with the AnyAngle LoRA redraws the
 *    framed design from each camera's render, no words about the person, each its own step with its sampler preview.
 * 5. `comfy view-matte`: every view cut out, set onto its guide (height and feet), what lies outside the guide cut away, kept in its
 *    own colours at 2048 (`references/`, what the skeleton and the paint read) and brought to 1024 with its dark hair and eyes lifted
 *    for the sculptor (`views/`); the overlap with the guide and the share drawn outside it are measured there.
 * 6. Every view is drawn once: a view that strays from its guide is measured and shown as missed, never drawn again.
 *
 * 7. The head ring (setting `headRing`, on by default; skipped in a step that says so when the design has no portrait), the head drawn again as a figure of its own so the sculptor reads the face about five times
 *    larger: `grow_bust` on the anatomy worker cuts the bust (head, neck, the shoulders' tops) out of the guess and sets it as the
 *    generator's unit figure, coloured from the guess (`bust.glb`, `bust.json`); `blender guides` renders it from the same ten
 *    cameras (its frame kept: `aligned` with no front outline); `comfy portrait-frame` lays the design's portrait on its front guide
 *    by the outlines above the neck (the front view of the ring); the design's eyes, read by the vision service in the framed design
 *    and carried into the bust's front view, are set against the portrait's as a cross-check, reported only; nine views are drawn
 *    from the framed portrait over the bust's renders as the body's are; `comfy view-matte` (`bust`) sets each onto its guide by its
 *    head and measures it above the neck; the three back views are read by the vision service, and one showing a face misses its check; each
 *    view is drawn once. Its files are under `bust/` with roles of their own
 *    (domain/files.ts `HEAD_RING_ROLES`), its numbers in the group "Head ring".
 *
 * Gates: each view's overlap with its guide at least 0.72 and at most 4% of it outside (measurements, none of which fails the run); the head ring's
 * (gen/gates.ts `headViewGates`, and the bust's own).
 * Files: `views/view0N_….png` (role `view`, with its camera id), `references/…` (role `reference`, 2048), `guides/<id>.png` (role
 * `guide`), `renders/<id>.png` (role `render`), `drawn/<id>.png` (role `drawn`), `framed.png`, `guess.glb`, `sheet.png` and
 * `cameras.json` (role `cameras`: `{ id, file, azimuthDeg, elevationDeg, fovDeg, distance, width, height }` per view, `file` the
 * view's flat name, in the generator's frame as anatomy/grow/paint_views.py reads it; domain/cameras.ts says the convention).
 */

const encode = (value: unknown) => new TextEncoder().encode(JSON.stringify(value, null, 1))

const HEAD = 'Head ring'

export const views: StageExecutor = async (context) => {
  const design = context.upstream('design')
  const hero = await design.read(design.file('concept').path)
  const seed = seedOf(context.params.seed)
  const drawnIds = CAMERAS.filter((camera) => camera.id !== 'front').map((camera) => camera.id)

  await fetchWeights(context, [...STAGES.frame, ...STAGES.guess, ...STAGES.views])

  // 1. the design framed as the front camera sees it
  const framed = await engineStep(context, { label: 'Framing the design', engine: 'comfy', tool: 'hero-frame', card: 'other', args: heroFrameArgs(), inputs: [{ name: 'hero.png', bytes: hero }] }, async (outcome) => ({
    front: await outFile(outcome, 'front.png'), alpha: await outFile(outcome, 'front_alpha.png'), small: await outFile(outcome, 'view.png'),
  }))
  await context.write({ path: 'framed.png', kind: 'image', role: 'framed', label: 'The design framed by the front camera', layer: null, view: 'front' }, framed.front)

  // 2. a quick 3D guess of the framed design, held to its pixels
  const guess = await engineStep(context, { label: 'Building a quick 3D guess', engine: 'espalier', tool: 'shape', card: 'fast', args: guessArgs(seed), inputs: [{ name: 'views/view00_azim000.png', bytes: framed.small }] }, (outcome) => outFile(outcome, 'mesh.glb'))
  await context.write({ path: 'guess.glb', kind: 'mesh', role: 'guess', label: 'The quick 3D guess the views are drawn over', layer: null, view: null }, guess)

  // 3. the guess from every camera: depth guides and colour renders
  const guides = await engineStep(context, {
    label: 'Rendering the guess from the ten cameras', engine: 'blender', tool: 'guides', card: 'cpu', args: guidesArgs(SIDE_ELEVATION),
    inputs: [{ name: 'mesh.glb', bytes: guess }, { name: 'front_alpha.png', bytes: framed.alpha }],
  }, async (outcome) => {
    const out: Record<string, { guide: Uint8Array; render: Uint8Array }> = {}
    for (const camera of CAMERAS) out[camera.id] = { guide: await outFile(outcome, `guide_${camera.id}.png`), render: await outFile(outcome, `color_${camera.id}.png`) }
    return out
  })
  for (const camera of CAMERAS) {
    await context.write({ path: `guides/${camera.id}.png`, kind: 'image', role: 'guide', label: `${camera.label} guide`, layer: null, view: camera.id }, guides[camera.id]!.guide)
    await context.write({ path: `renders/${camera.id}.png`, kind: 'image', role: 'render', label: `${camera.label} render of the guess`, layer: null, view: camera.id }, guides[camera.id]!.render)
  }

  // 4. each view drawn once from its camera's render, one at a time
  const drawn: Partial<Record<CameraId, Uint8Array>> = {}
  for (const id of drawnIds) {
    const camera = CAMERAS.find((item) => item.id === id)!
    const job = viewEdit({ hero: { name: 'hero.png', bytes: framed.front }, render: { name: 'render.png', bytes: guides[id]!.render }, seed })
    const { png } = await pictureStep(context, `The ${camera.label.toLowerCase()} view`, job, `${context.run.id}.view-${id}`)
    drawn[id] = png
    await context.write({ path: `drawn/${id}.png`, kind: 'image', role: 'drawn', label: `${camera.label} as drawn`, layer: null, view: id }, png)
  }

  // 5. cut out, set onto their guides and measured
  const matte = await engineStep(context, {
    label: 'Cutting out the views', engine: 'comfy', tool: 'view-matte', card: 'other', args: matteArgs(),
    inputs: [
      { name: 'front.png', bytes: framed.front }, { name: 'front_alpha.png', bytes: framed.alpha },
      ...CAMERAS.map((camera) => ({ name: `guide_${camera.id}.png`, bytes: guides[camera.id]!.guide })),
      ...drawnIds.map((id) => ({ name: `${id}.png`, bytes: drawn[id]! })),
    ],
  }, async (outcome) => {
    const files: Record<string, { view: Uint8Array; reference: Uint8Array }> = {}
    for (const camera of CAMERAS) files[camera.id] = { view: await outFile(outcome, `views/${camera.file}`), reference: await outFile(outcome, `references/${camera.file}`) }
    return { files, sheet: await outFile(outcome, 'sheet.png'), metrics: (outcome.result as { metrics?: unknown }).metrics ?? null }
  })

  await inStep(context, 'Keeping the views', 'app', async (step) => {
    for (const camera of CAMERAS) {
      await context.write({ path: `views/${camera.file}`, kind: 'image', role: 'view', label: camera.label, layer: null, view: camera.id }, matte.files[camera.id]!.view)
      await context.write({ path: `references/${camera.file}`, kind: 'image', role: 'reference', label: `${camera.label} at 2048`, layer: null, view: camera.id }, matte.files[camera.id]!.reference)
    }
    await context.write({ path: 'sheet.png', kind: 'image', role: 'sheet', label: 'All ten views', layer: null, view: null }, matte.sheet)
    await context.write({ path: 'cameras.json', kind: 'data', role: 'cameras', label: 'The cameras of the views', layer: null, view: null }, encode(cameraRecords(CAMERAS.map((camera) => camera.id), VIEW_SIZE)))
    step.log(`${CAMERAS.length} views kept with their cameras`)
  })

  const measured = matteViews(matte.metrics)
  const gates = viewGates(measured)
  const metrics: Metric[] = measured.flatMap((view) => [
    { id: `overlap.${view.label}`, label: 'Overlap with its guide', value: view.guideOverlap, unit: '', group: CAMERAS.find((camera) => camera.id === view.label)?.label ?? view.label },
    { id: `stray.${view.label}`, label: 'Drawn outside its guide', value: view.strayShare, unit: 'share', group: CAMERAS.find((camera) => camera.id === view.label)?.label ?? view.label },
  ])
  const agreement = (matte.metrics as { heightAgreement?: unknown } | null)?.heightAgreement
  if (typeof agreement === 'number') metrics.push({ id: 'heightAgreement', label: 'Height agreement across views', value: agreement, unit: '', group: 'Views' })
  metrics.push({ id: 'seed', label: 'Seed', value: seed, unit: '', group: 'Views' })

  if (context.params.headRing === false) return { metrics, gates }
  const head = await headRing(context, { seed, guess, framed: framed.front })
  return { metrics: [...metrics, ...head.metrics], gates: [...gates, ...head.gates] }
}

/** The bust's own numbers and checks as the views run shows them: ids under `head.`, in the group "Head ring", labels saying they are the head's. */
const headOwn = (result: StageResult): StageResult => ({
  metrics: result.metrics.map((metric) => ({ ...metric, id: `head.${metric.id}`, group: HEAD })),
  gates: result.gates.map((gate) => ({ ...gate, id: `head.${gate.id}`, label: `Head: ${gate.label.charAt(0).toLowerCase()}${gate.label.slice(1)}` })),
})

/** The head ring (step 7 above). Returns its numbers and checks. */
async function headRing(context: StageContext, input: { seed: number; guess: Uint8Array; framed: Uint8Array }): Promise<StageResult> {
  const { seed } = input
  const design = context.upstream('design')
  const portraitFile = design.run.files.findLast((file) => file.role === 'portrait' && file.kind === 'image')
  if (!portraitFile) {
    await inStep(context, 'The head ring', 'app', async () => {}, () => 'Skipped: the design has no portrait to draw the head from.')
    return { metrics: [], gates: [] }
  }
  const portrait = await design.read(portraitFile.path)
  const write = (path: string, role: keyof typeof HEAD_RING_ROLES, label: string, view: CameraId | null, bytes: Uint8Array, kind: 'image' | 'data' = 'image') =>
    context.write({ path: headRingPath(path), kind, role: HEAD_RING_ROLES[role], label, layer: null, view }, bytes)

  // 1. the bust cut out of the guess and set as a figure of its own, coloured from the guess
  const cut = await runGrow(context, { op: 'grow_bust', label: 'Cutting the head out of the guess', inputs: [], extra: [{ name: 'guess.glb', bytes: input.guess }], params: {} })
  const own = headOwn(cut)
  const bust = cut.files.get('bust.glb'), facts = cut.files.get('bust.json')
  if (!bust || !facts) throw new Error('The anatomy worker wrote no bust, so the head cannot be drawn.')
  const frame = JSON.parse(new TextDecoder().decode(facts)) as BustFrame

  // 2. the bust from the ten cameras: its frame is the op's (no front outline is sent, so nothing is cut to one)
  const guides = await engineStep(context, {
    label: 'Rendering the head from the ten cameras', engine: 'blender', tool: 'guides', card: 'cpu', args: guidesArgs(SIDE_ELEVATION), inputs: [{ name: 'mesh.glb', bytes: bust }],
  }, async (outcome) => {
    const out: Record<string, { guide: Uint8Array; render: Uint8Array }> = {}
    for (const camera of CAMERAS) out[camera.id] = { guide: await outFile(outcome, `guide_${camera.id}.png`), render: await outFile(outcome, `color_${camera.id}.png`) }
    return out
  })
  for (const camera of CAMERAS) {
    await write(`guides/${camera.id}.png`, 'guide', `Head, ${camera.label.toLowerCase()} guide`, camera.id, guides[camera.id]!.guide)
    await write(`renders/${camera.id}.png`, 'render', `Head, ${camera.label.toLowerCase()} render of the bust`, camera.id, guides[camera.id]!.render)
  }

  // 3. the portrait laid on the bust's front guide by the outlines above the neck: the ring's front view and every view's hero
  const placed = await engineStep(context, {
    label: 'Laying the portrait on the bust', engine: 'comfy', tool: 'portrait-frame', card: 'other', args: portraitFrameArgs(),
    inputs: [{ name: 'portrait.png', bytes: portrait }, { name: 'guide_front.png', bytes: guides.front!.guide }, { name: 'color_front.png', bytes: guides.front!.render }, { name: 'bust.json', bytes: facts }],
  }, async (outcome) => ({
    front: await outFile(outcome, 'front.png'), alpha: await outFile(outcome, 'front_alpha.png'), fitPicture: await outFile(outcome, 'fit.png'),
    fit: ((outcome.result as { metrics?: { fit?: { scale?: number; shift?: [number, number]; overlap?: number; covered?: number; size?: number } } }).metrics?.fit) ?? null,
  }), (value) => value.fit?.overlap !== undefined ? `Above the neck the portrait overlaps the bust ${value.fit.overlap.toFixed(3)}` : 'Laid on the bust')
  await write('framed.png', 'framed', 'The portrait laid on the bust\'s front guide', 'front', placed.front)
  await write('fit.png', 'fit', 'How the portrait was fitted: the bust\'s outline (blue) and the portrait\'s (orange) above the neck (red)', 'front', placed.fitPicture)
  const metrics: Metric[] = [...own.metrics]
  const fit = placed.fit && typeof placed.fit.overlap === 'number' && typeof placed.fit.scale === 'number' && Array.isArray(placed.fit.shift) ? placed.fit as { scale: number; shift: [number, number]; overlap: number; covered?: number; size?: number } : null
  if (fit) {
    metrics.push({ id: 'head.fitOverlap', label: 'Portrait on the bust: overlap above the neck', value: fit.overlap, unit: '', group: HEAD })
    if (typeof fit.covered === 'number') metrics.push({ id: 'head.fitCovered', label: 'Portrait on the bust: share of the bust\'s head covered', value: fit.covered, unit: 'share', group: HEAD })
    metrics.push({ id: 'head.fitScale', label: 'Portrait on the bust: scale', value: fit.scale, unit: '×', group: HEAD })
  }

  // 4. the cross-check, reported only: the portrait's eyes as the fit placed them against the design's eyes carried into the bust's front view
  await inStep(context, 'Reading the design\'s eyes to check the fit', 'vision', async (step) => {
    const record = pointsFile(design.run.files, 'portrait')
    const portraitEyes = record ? eyesOf(JSON.parse(new TextDecoder().decode(await design.read(record.path)))) : null
    if (!portraitEyes || !fit) { step.log(fit ? 'The portrait\'s vision record has no eyes: nothing to check against.' : 'The portrait was not fitted.'); return null }
    const { analyzePicture } = await import('~/server/vision')
    let designEyes
    try {
      designEyes = eyesOf(await analyzePicture(input.framed, { contentType: 'image/png', signal: context.signal }))
    } catch (error) {
      if (context.signal.aborted) throw error
      step.log(`The vision service could not read the framed design: ${error instanceof Error ? error.message : String(error)}`)
      return null
    }
    if (!designEyes) { step.log('No eyes were found in the framed design.'); return null }
    const size = fit.size ?? 2048
    const seen = designEyes.map((eye) => bodyToBustPixel(eye, frame, faceDepth(frame), size)) as [[number, number], [number, number]]
    const check = eyeCheck(portraitEyes, seen, fit)
    step.log(`The eyes' middles lie ${(check.apart * 100).toFixed(0)}% of the eye span apart; the portrait's eye span is ${check.span.toFixed(2)} of the design's`)
    metrics.push(
      { id: 'head.eyesApart', label: 'Eyes, portrait against design: middles apart, over the eye span', value: check.apart, unit: 'share', group: HEAD },
      { id: 'head.eyeSpan', label: 'Eyes, portrait against design: span ratio', value: check.span, unit: '×', group: HEAD },
    )
    return check
  }, (value) => value ? `Eyes ${(value.apart * 100).toFixed(0)}% of their span apart` : 'Not checked')

  // 5. the nine head views, drawn as the body's are, from the framed portrait over the bust's renders
  const drawnIds = CAMERAS.filter((camera) => camera.id !== 'front').map((camera) => camera.id)
  const drawn: Partial<Record<CameraId, Uint8Array>> = {}
  for (const id of drawnIds) {
    const camera = CAMERAS.find((item) => item.id === id)!
    const job = viewEdit({ hero: { name: 'hero.png', bytes: placed.front }, render: { name: 'render.png', bytes: guides[id]!.render }, seed })
    const { png } = await pictureStep(context, `The head's ${camera.label.toLowerCase()} view`, job, `${context.run.id}.head-${id}`)
    drawn[id] = png
    await write(`drawn/${id}.png`, 'drawn', `Head, ${camera.label.toLowerCase()} as drawn`, id, png)
  }

  // 6. cut out and set onto their guides by the head; 7. the back views read for a face
  const cutOut = await engineStep(context, {
    label: 'Cutting out the head\'s views', engine: 'comfy', tool: 'view-matte', card: 'other',
    args: bustMatteArgs(SIDE_ELEVATION),
    inputs: [
      { name: 'front.png', bytes: placed.front }, { name: 'front_alpha.png', bytes: placed.alpha }, { name: 'bust.json', bytes: facts },
      ...CAMERAS.map((camera) => ({ name: `guide_${camera.id}.png`, bytes: guides[camera.id]!.guide })),
      ...drawnIds.map((id) => ({ name: `${id}.png`, bytes: drawn[id]! })),
    ],
  }, async (outcome) => {
    const files: Record<string, { view: Uint8Array; reference: Uint8Array }> = {}
    for (const camera of CAMERAS) files[camera.id] = { view: await outFile(outcome, `views/${camera.file}`), reference: await outFile(outcome, `references/${camera.file}`) }
    return { files, sheet: await outFile(outcome, 'sheet.png'), metrics: (outcome.result as { metrics?: unknown }).metrics ?? null }
  })
  const backFaces = (files: Record<string, { reference: Uint8Array }>, ids: readonly CameraId[]) =>
    inStep(context, 'Looking for a face on the back of the head', 'vision', async (step) => {
      const { analyzePicture } = await import('~/server/vision')
      const seen: BackReading = {}
      for (const [index, id] of ids.entries()) {
        step.progress(index / ids.length, CAMERAS.find((camera) => camera.id === id)!.label)
        try {
          seen[id] = facesSeen(await analyzePicture(files[id]!.reference, { contentType: 'image/png', signal: context.signal }))
        } catch (error) {
          if (context.signal.aborted) throw error
          step.log(`The vision service could not read the ${id} view: ${error instanceof Error ? error.message : String(error)}`)
          seen[id] = null
        }
        if (seen[id]) step.log(`A face was found on the head's ${CAMERAS.find((camera) => camera.id === id)!.label.toLowerCase()} view`)
      }
      return seen
    }, (seen) => {
      const faced = ids.filter((id) => (seen[id] ?? 0) > 0).length, unread = ids.filter((id) => seen[id] === null).length
      return faced ? `A face on ${faced} back view${faced === 1 ? '' : 's'}` : unread ? `${unread} not read` : 'No face on the back'
    })
  const back: BackReading = await backFaces(cutOut.files, BACK_VIEWS)

  // 8. kept beside the body's, under bust/
  await inStep(context, 'Keeping the head\'s views', 'app', async (step) => {
    for (const camera of CAMERAS) {
      await write(`views/${camera.file}`, 'view', `Head, ${camera.label.toLowerCase()}`, camera.id, cutOut.files[camera.id]!.view)
      await write(`references/${camera.file}`, 'reference', `Head, ${camera.label.toLowerCase()} at 2048`, camera.id, cutOut.files[camera.id]!.reference)
    }
    await write('sheet.png', 'sheet', 'All ten views of the head', null, cutOut.sheet)
    await write('cameras.json', 'cameras', 'The cameras of the head\'s views (in the bust\'s unit frame)', null, encode(cameraRecords(CAMERAS.map((camera) => camera.id), VIEW_SIZE)), 'data')
    step.log(`${CAMERAS.length} views of the head kept with their cameras`)
  })

  const measured = matteViews(cutOut.metrics)
  for (const view of measured) {
    const name = CAMERAS.find((camera) => camera.id === view.label)?.label ?? view.label
    metrics.push(
      { id: `head.overlap.${view.label}`, label: `${name}: overlap with its guide above the neck`, value: view.guideOverlap, unit: '', group: HEAD },
      { id: `head.stray.${view.label}`, label: `${name}: drawn outside its guide above the neck`, value: view.strayShare, unit: 'share', group: HEAD },
    )
  }
  const gates: Gate[] = [...own.gates, ...headViewGates(measured, back, fit)]
  return { metrics, gates }
}
