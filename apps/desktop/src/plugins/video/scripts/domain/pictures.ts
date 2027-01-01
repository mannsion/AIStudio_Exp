import { flattenLoras, type LoraStep } from '~/lib/image-inference/loras'
import { type PictureSetup, type PictureSetupValues, type ResolvedSetup, type SetupLevel, type SetupLevelRef, SETUP_BUILT_IN, resolveSetup } from '~/lib/picture-setup'
import type { EngineChoice, Entity, EntityEngines, JobSetups, LoraChoice, PictureJob, ScriptsSettings, ScriptsSession } from '../contracts/types'

/**
 * The pictures of a script are three jobs, each resolved from one chain of the shared picture-setup levels (lib/picture-setup), top
 * first: the workspace's picture defaults for the engine the chain picks (`workspacePictureLevels`, passed in), the script's own
 * setup for the job (/config), then the one character, outfit, object or place's own (`Entity.pictures`). Each level sets only what
 * it changes, and a level that picks another engine starts the engine-bound fields over, so a model or a LoRA never crosses into an
 * engine that cannot run it. The bare-reference job inherits the drawing job (the script's drawing setup sits under its bare one),
 * since a bare front is the first drawing of a character. Bit never chooses any of this: he reads what the chain resolves to and
 * changes it only when the user says so (`set_engines`). Pure: the server, the editors and the agent resolve the same chain.
 */

export const PICTURE_JOBS: readonly PictureJob[] = ['draw', 'edit', 'bare']
export const JOB_LABEL: Record<PictureJob, string> = { draw: 'Drawing', edit: 'Editing', bare: 'Bare references' }
/** One line on what each job makes, for the editors and the agent's State. */
export const JOB_HELP: Record<PictureJob, string> = {
  draw: 'The first drawing of each character, outfit, object and place: a front, a wide plate.',
  edit: 'The other views of a front, the edits asked for, and every scene drawing (the frames takes start and end on).',
  bare: 'A stated adult\'s (18 or over) bare front, while the script\'s adult content is on. Inherits the drawing job.',
}

/** The engine the editing job runs on when no level picks one: Qwen-Image 2.1 (its edit workflow). */
export const DEFAULT_EDIT_ENGINE = 'qwen-image'

/** The value of every field no level sets for a job: the shared built-ins on the job's starting engine; edits run with the generation setup. */
export function builtInFor(settings: Pick<ScriptsSettings, 'imageEngine'>, job: PictureJob): PictureSetupValues {
  return { ...structuredClone(SETUP_BUILT_IN), engine: job === 'edit' ? DEFAULT_EDIT_ENGINE : settings.imageEngine, edit: { use: 'generation' } }
}

const steps = (loras: readonly LoraChoice[] | undefined): LoraStep[] => (loras ?? []).map((one) => ({ kind: 'base', name: one.name, strength: one.strength }))

/** The setups an older script's fields amount to, so a script written before `pictures` resolves exactly as it did. */
export function legacyJobSetups(settings: ScriptsSettings): JobSetups {
  const draw: PictureSetup = {
    ...settings.imageModel ? { model: settings.imageModel } : {},
    ...settings.imageLoras?.length ? { loras: structuredClone(settings.imageLoras) } : {},
    ...settings.textEncoder ? { textEncoder: settings.textEncoder } : {},
  }
  const edit: PictureSetup = {
    ...settings.editEngine && settings.editEngine !== DEFAULT_EDIT_ENGINE ? { engine: settings.editEngine } : {},
    ...settings.editModel ? { model: settings.editModel } : {},
    ...settings.editLoras?.length ? { loras: steps(settings.editLoras) } : {},
    ...settings.textEncoder && (settings.editEngine ?? DEFAULT_EDIT_ENGINE) === settings.imageEngine ? { textEncoder: settings.textEncoder } : {},
  }
  const adult = settings.adultDrawing
  const bare: PictureSetup = adult ? { engine: adult.engine, ...adult.model ? { model: adult.model } : {}, ...adult.loras?.length ? { loras: steps(adult.loras) } : {} } : {}
  const own = (set: PictureSetup): PictureSetup | null => Object.keys(set).length ? set : null
  return { draw: own(draw), edit: own(edit), bare: own(bare) }
}

/** An older entity's `engines` as its setups. */
export function legacyEntitySetups(engines: EntityEngines | undefined): JobSetups {
  const of = (choice: Partial<EngineChoice> | null | undefined): PictureSetup | null => {
    if (!choice) return null
    const set: PictureSetup = {
      ...choice.engine ? { engine: choice.engine } : {},
      ...choice.model ? { model: choice.model } : {},
      ...choice.loras?.length ? { loras: steps(choice.loras) } : {},
      ...choice.textEncoder ? { textEncoder: choice.textEncoder } : {},
    }
    return Object.keys(set).length ? set : null
  }
  return { draw: of(engines?.draw), edit: of(engines?.edit), bare: of(engines?.bare) }
}

/** The script's own setups by job: `pictures`, else what its older fields amount to. */
export const jobSetups = (session: Pick<ScriptsSession, 'settings'>): JobSetups => session.settings.pictures ?? legacyJobSetups(session.settings)
/** An entity's own setups by job: `pictures`, else what its older `engines` amount to. */
export const entitySetups = (entity: Pick<Entity, 'pictures' | 'engines'> | null | undefined): JobSetups => entity ? entity.pictures ?? legacyEntitySetups(entity.engines) : {}
/** Whether an entity sets anything of its own for any job. */
export const hasOwnPictures = (entity: Pick<Entity, 'pictures' | 'engines'>): boolean => PICTURE_JOBS.some((job) => entitySetups(entity)[job])

const scriptRef = (session: Pick<ScriptsSession, 'id'>, job: PictureJob): SetupLevelRef => ({ kind: 'session', id: `${session.id}:${job}`, label: `the script's ${JOB_LABEL[job]}` })
const entityRef = (entity: Pick<Entity, 'id' | 'name'>, job: PictureJob): SetupLevelRef => ({ kind: 'item', id: `${entity.id}:${job}`, label: `${entity.name}'s ${JOB_LABEL[job]}` })

/** The level an editor sets for a job: the script's, or one entity's. */
export function levelRef(session: Pick<ScriptsSession, 'id'>, job: PictureJob, entity?: Pick<Entity, 'id' | 'name'> | null): SetupLevelRef {
  return entity ? entityRef(entity, job) : scriptRef(session, job)
}

/**
 * The levels a job's pictures (for this entity) are made with, top first: the workspace's picture defaults (for the engine the chain
 * picks), the script's setup for the job (for `bare`: its drawing setup first), then the entity's own for the job.
 */
export function jobLevels(session: Pick<ScriptsSession, 'id' | 'settings'>, workspace: readonly SetupLevel[], job: PictureJob, entity?: Pick<Entity, 'id' | 'name' | 'pictures' | 'engines'> | null): SetupLevel[] {
  const script = jobSetups(session)
  const own = entitySetups(entity)
  return [
    ...workspace,
    ...job === 'bare' ? [{ ref: scriptRef(session, 'draw'), set: script.draw }] : [],
    { ref: scriptRef(session, job), set: script[job] },
    ...entity ? [{ ref: entityRef(entity, job), set: own[job] }] : [],
  ]
}

/** What a job's pictures (for this entity) are made with, every field, and the level each comes from. */
export function resolveJob(session: Pick<ScriptsSession, 'id' | 'settings'>, workspace: readonly SetupLevel[], job: PictureJob, entity?: Pick<Entity, 'id' | 'name' | 'pictures' | 'engines'> | null): ResolvedSetup {
  return resolveSetup(jobLevels(session, workspace, job, entity), builtInFor(session.settings, job))
}

/** A resolved setup as the drawing pipeline takes it: the engine, its model (null: the default), the LoRAs flat, the text encoder, and the steps, VAE, passes and sampling the setup set. */
/** `follow` gives a LoRA's page strength for a step left on it (null); without it such a step runs at 1. */
export function choiceOf(values: PictureSetupValues, follow?: (name: string) => number | null | undefined): EngineChoice {
  return { engine: values.engine, model: values.model || null, loras: flattenLoras(values.loras, 1, follow).map(({ name, strength }) => ({ name, strength })), textEncoder: values.textEncoder || null,
    steps: values.steps, vae: values.vae, refine: values.refine, face: values.face, sampler: values.sampler, scheduler: values.scheduler, cfg: values.cfg, negative: values.negative }
}

/**
 * A level's own setup for a job with a change applied the way a user or Bit states it: another engine drops the model, LoRAs and
 * text encoder that belonged to the engine before (unless the change gives them); null when nothing is left set.
 */
export function withJobChange(own: PictureSetup | null | undefined, change: { engine?: string; model?: string | null; loras?: readonly LoraChoice[]; textEncoder?: string | null }): PictureSetup | null {
  const next: PictureSetup = { ...own ?? {} }
  if (change.engine !== undefined && change.engine !== own?.engine) {
    delete next.model; delete next.loras; delete next.textEncoder; delete next.preset; delete next.vae; delete next.steps; delete next.clipSkip; delete next.refine; delete next.face; delete next.params
    next.engine = change.engine
  }
  if (change.model !== undefined) { if (change.model) next.model = change.model; else delete next.model }
  if (change.loras !== undefined) { if (change.loras.length) next.loras = steps(change.loras); else delete next.loras }
  if (change.textEncoder !== undefined) { if (change.textEncoder) next.textEncoder = change.textEncoder; else delete next.textEncoder }
  return Object.keys(next).length ? next : null
}
