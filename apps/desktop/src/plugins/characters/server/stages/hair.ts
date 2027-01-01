import type { StageContext, StageExecutor } from '../../contracts/runner'
import { runFileOf } from '../../domain/files'
import { HAIR_FIT_FILES, HAIR_FIT_INPUTS, HAIRDECK_FILES, hairMeasures, hairPicture, NO_DESIGN_NOTE } from '../../domain/hair'
import { HAIR_REFERENCE, STAGES, hairArgs, seedOf } from '../gen/args'
import '../gen/params'
import { engineStep, fetchWeights, hasOutFile, inStep, outFile } from '../gen/run'
import { runGrow } from './grow'

/**
 * Hair: the hair model (HairDeck, engine `hair` on Conductor's `engine` lane) reads the design's hair picture and draws hair cards
 * and spring-bone chains on its own head; the run keeps what it drew under `hairdeck/` (domain/files.ts). Every part is a step:
 *
 * 1. Gathering the picture: the design's hair picture (domain/hair.ts `hairPicture`), the only picture with hair: the body, the
 *    portrait, the views, the sculpt and the skin are bald. A design with no hair picture (its brief describes no hair) is a bald
 *    character: the run ends here, done, with nothing made and no engine job, saying so. A character with no design (a brought-in
 *    sculpt) has no picture either and ends the same way.
 * 2. Fetching the hair model's files (Weightroom stage `people-hair`), then Drawing the hair: the engine's own progress, log and
 *    its `prep.png` shown live.
 * 3. Keeping the hair: the engine's files into the run. Its numbers become the run's; one check: at least one card drawn.
 * 4. Fitting the hair to the head: `grow_hair` on the anatomy worker (CPU) takes the drawn cards, chains and the hair model's own
 *    head, the solved skin (a bare head) and the skeleton's joints, puts the hair on this character's head and writes
 *    `hair.cards.glb` (the viewer's hair, a wearable on its own), `hair.rig.json`, its numbers and checks and a contact sheet;
 *    the rig takes those two files (domain/hair.ts `rigHairInputs`). A missed check (no card drawn) does not stop it.
 *
 * Params (gen/params.ts): `seed` (empty: new), `steps` (10 to 100), `cfg` (1 to 6).
 */

const empty = { metrics: [], gates: [] }

/** The hair picture, said in its step, or null when the character has none (a bald brief) or no design at all. */
type Named = { name: string; bytes: Uint8Array }
async function gatherPicture(context: StageContext): Promise<{ bytes: Uint8Array; points: Uint8Array | null; portrait: Named[] } | null> {
  const found = await inStep(context, 'Gathering the picture', 'app', async (step) => {
    let design: ReturnType<StageContext['upstream']>
    try {
      design = context.upstream('design')
    } catch {
      return { bytes: null, points: null, portrait: [], note: NO_DESIGN_NOTE }
    }
    const chosen = hairPicture(design.run.files)
    if (!chosen.file) return { bytes: null, points: null, portrait: [], note: chosen.note }
    step.log(`${chosen.file.path} from the picked design run`)
    // what vision found in the hair picture places it on the head: the fit cuts the hair to the picture with it
    const points = design.run.files.findLast((item) => item.role === 'hair-picture-points') ?? null
    if (points) step.log(`${points.path} from the picked design run`)
    // the bald portrait is the same face: the fit places the hair picture by it when vision found no face in the hair picture
    const portrait: Named[] = []
    for (const [role, name] of [['portrait', 'portrait.png'], ['portrait-points', 'portrait.vision.json']] as const) {
      const file = design.run.files.findLast((item) => item.role === role)
      if (file) portrait.push({ name, bytes: await design.read(file.path) })
    }
    return { bytes: await design.read(chosen.file.path), points: points ? await design.read(points.path) : null, portrait, note: chosen.note }
  }, (value) => value.note)
  return found.bytes ? { bytes: found.bytes, points: found.points, portrait: found.portrait } : null
}

export const hair: StageExecutor = async (context) => {
  const gathered = await gatherPicture(context)
  if (!gathered) return empty
  const picture = gathered.bytes

  const seed = seedOf(context.params.seed)
  const steps = Number(context.params.steps)
  const cfg = Number(context.params.cfg)
  await fetchWeights(context, STAGES.hair, 'Fetching the hair model')

  const drawn = await engineStep(context, {
    label: 'Drawing the hair', engine: 'hair', tool: 'hair', card: 'fast', args: hairArgs(seed, steps, cfg), inputs: [{ name: HAIR_REFERENCE, bytes: picture }],
  }, async (outcome) => {
    const files: { path: string; bytes: Uint8Array }[] = []
    for (const file of HAIRDECK_FILES) {
      if (!file.required && !await hasOutFile(outcome, file.out)) continue
      files.push({ path: file.path, bytes: await outFile(outcome, file.out) })
    }
    return { files, result: outcome.result }
  }, (value) => {
    const said = (value.result as { metrics?: { cards?: unknown; chains?: unknown } }).metrics
    return typeof said?.cards === 'number' ? `${said.cards} cards, ${typeof said.chains === 'number' ? said.chains : 'no'} spring chains` : 'Drawn'
  })

  const keep = context.step('Keeping the hair', 'app')
  for (const [index, file] of drawn.files.entries()) {
    await context.write(runFileOf(file.path), file.bytes)
    keep.progress((index + 1) / drawn.files.length, file.path)
  }
  keep.done(`${drawn.files.length} files`)
  const drawing = hairMeasures(drawn.result, seed)

  const own = HAIR_FIT_FILES.map((file) => {
    const found = drawn.files.find((item) => item.path === file.path)
    if (!found) throw new Error(`The hair model did not return ${file.path}: there is nothing to fit.`)
    return { name: file.name, bytes: found.bytes }
  })
  const pictured = [{ name: 'hair-picture.png', bytes: picture }, ...gathered.points ? [{ name: 'hair-picture.vision.json', bytes: gathered.points }] : []]
  const fitted = await runGrow(context, { op: 'grow_hair', label: 'Fitting the hair to the head', params: {}, extra: [...own, ...pictured, ...gathered.portrait], inputs: HAIR_FIT_INPUTS })
  return { metrics: [...drawing.metrics, ...fitted.metrics], gates: [...drawing.gates, ...fitted.gates] }
}
