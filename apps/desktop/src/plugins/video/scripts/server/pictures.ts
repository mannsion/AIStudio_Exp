import { type PictureSetupValues, type ResolvedSetup, inferenceConfigOf } from '~/lib/picture-setup'
import type { ImageInferenceConfig } from '~/lib/image-inference/config'
import type { PromptStyle } from '~/lib/engines'
import { enginePrompting, presetFor } from '~/lib/image-inference/prompting'
import { workspacePictureLevels } from '~/server/picture-setup/workspace'
import type { EngineChoice, Entity, PictureJob, ScriptsSession } from '../contracts/types'
import { choiceOf, resolveJob } from '../domain/pictures'

/**
 * A script's picture jobs resolved with the workspace's picture defaults under them (domain/pictures.ts): the engine the script's
 * and the entity's levels pick decides which workspace level applies, then the whole chain resolves. What every drawing, edit and
 * scene drawing runs on, and what Bit's engine guide is written for.
 */

type Who = Pick<Entity, 'id' | 'name' | 'pictures' | 'engines'> | null | undefined

export async function resolveJobFor(session: Pick<ScriptsSession, 'id' | 'settings'>, job: PictureJob, entity?: Who): Promise<ResolvedSetup> {
  const engine = resolveJob(session, [], job, entity).values.engine
  // workspace defaults that cannot be read (no workspace open, as in tests) are none
  const workspace = await workspacePictureLevels(engine).catch(() => [])
  const resolved = resolveJob(session, workspace, job, entity)
  // a model set without its engine (a Qwen model under a Klein script) runs on the engine that has it, never fails for a size later
  const owner = await engineOfModel(resolved.values.engine, resolved.values.model)
  return owner && owner !== resolved.values.engine ? { ...resolved, values: { ...resolved.values, engine: owner } } : resolved
}

/** The image engine whose catalog holds `model`: `engine` itself when it does (or nothing is named, or nothing can be read), else the first that does. */
async function engineOfModel(engine: string, model: string | null | undefined): Promise<string | null> {
  if (!model) return null
  try {
    const [{ imageModelCatalog }, { readCatalog }, { engineRegistry }] = await Promise.all([import('~/server/image-inference/catalog'), import('~/server/catalog/store'), import('~/lib/engines')])
    const has = async (id: string) => (await imageModelCatalog(id).catch(() => null))?.models.some((one) => one.name === model) ?? false
    if (await has(engine)) return null
    for (const one of engineRegistry(await readCatalog()).image) if (one.id !== engine && await has(one.id)) return one.id
  } catch { /* no catalog: the setup runs as it is */ }
  return null
}

/** The engine, model, LoRAs and text encoder a job's pictures (for this entity) run on. */
export async function jobChoice(session: Pick<ScriptsSession, 'id' | 'settings'>, job: PictureJob, entity?: Who): Promise<EngineChoice> {
  const values = (await resolveJobFor(session, job, entity)).values
  return choiceOf(values, await pageStrengths(values.engine))
}

/** A LoRA's strength as its page recommends (Weightroom), for a LoRA step left to follow it; none when the library cannot be read. */
async function pageStrengths(engine: string): Promise<((name: string) => number | undefined) | undefined> {
  try {
    const { imageModelCatalog } = await import('~/server/image-inference/catalog')
    const pages = new Map((await imageModelCatalog(engine)).loras.map((option) => [option.name, option.strength?.recommended ?? null]))
    return (name) => { const value = pages.get(name); return typeof value === 'number' && Number.isFinite(value) ? Math.min(2, Math.max(-2, value)) : undefined }
  } catch {
    return undefined
  }
}

/** Every value of a job's setup (steps, size, passes too), for the agent's guide. */
export async function jobValues(session: Pick<ScriptsSession, 'id' | 'settings'>, job: PictureJob, entity?: Who): Promise<PictureSetupValues> {
  return (await resolveJobFor(session, job, entity)).values
}

/** The script's editing job as the agent's image setup: the engine whose guide, rules, model page and LoRA pages Bit reads to write captions. */
export async function scriptsInferenceConfig(session: Pick<ScriptsSession, 'id' | 'settings'>): Promise<ImageInferenceConfig> {
  return inferenceConfigOf(await jobValues(session, 'edit'))
}

/** The prompt style the drawing engine's preset for the model wants (the model's family picks the preset, as the runs do): 'tags' for the SDXL tag lines; 'prose' on any failure. */
export async function drawPromptStyle(choice: Pick<EngineChoice, 'engine' | 'model'>): Promise<PromptStyle> {
  try {
    const [{ agentDocStore }, { imageModelCatalog }] = await Promise.all([import('~/server/agent-docs/store'), import('~/server/image-inference/catalog')])
    const [docs, catalog] = await Promise.all([agentDocStore.load(), imageModelCatalog(choice.engine)])
    const { presets } = enginePrompting(docs.prompting, choice.engine)
    const name = choice.model || catalog?.defaultModel || null
    const model = name ? catalog?.models.find((option) => option.name === name) : undefined
    return presetFor(presets, model?.lineage ?? []).style
  } catch {
    return 'prose'
  }
}
