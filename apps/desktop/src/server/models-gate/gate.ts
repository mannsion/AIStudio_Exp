import type { GateGroup, GateModel, ModelState, ModelsStatus } from '../../lib/models-gate/types'
import { posix } from 'node:path'
import { readCatalog } from '../catalog/store'
import { readPolicies } from '../policies/store'
import { weightroom, type EnsureItem, type Job, type WeightroomClient } from '../weightroom/client'
import { comfyStageRequirements, repositoryGatePaths, type GatePaths, type Requirement } from './requirements'
import { nextWeightroomChange } from '../events/weightroom'
import { activeVisionEngine, engineRegistry, type EngineRegistry } from '../../lib/engines'
import { CONTROL_PREPROCESSORS_STAGE } from '../../lib/image-inference/control-plan'

/** The model groups a caller asks about: plugins' image and video groups, and the app's own `vision` group (the boot gate). */
export type GateRequirementSet = { groups: GateGroup[] }
export type GateConfiguration = { revision: string }
export type ModelPreparationOptions = { expectedRevision?: string }
export type GateDeps = {
  paths(): GatePaths
  weightroom: WeightroomClient
  configuration(): Promise<GateConfiguration>
  catalog: typeof readCatalog
  policies: typeof readPolicies
}
/** The manifest stages of a plugin's model group when it is not one stage of its own name: Video's H3 (encoder and VAEs, the DiT, the turbo LoRA). */
/**
 * What setup's video group fetches, from the engine declarations: each core video engine's support files, its standard model
 * and the models and LoRAs of its default mode (the first); another mode's files download on that mode's first take.
 */
function videoGroupStages(registry: EngineRegistry): string[] {
  const stages = new Set<string>()
  for (const engine of registry.video.filter((engine) => engine.origin === 'core')) {
    stages.add(engine.supportStage)
    if (engine.modelStage) stages.add(engine.modelStage)
    const mode = engine.modes?.[0]
    for (const setup of mode ? [mode.frames, mode.references] : []) {
      stages.add(setup.stage)
      if (setup.lora) stages.add(setup.lora.stage)
    }
  }
  return [...stages]
}
/** What the `vision` group fetches: the weights stage of the active vision engine (none declared: nothing). */
function visionGroupStages(registry: EngineRegistry): string[] {
  const engine = activeVisionEngine(registry)
  return engine ? [engine.stage] : []
}
const runningStates: Record<string, ModelState> = { running: 'downloading', queued: 'waiting', paused: 'paused' }
const message = (error: unknown) => error instanceof Error ? error.message : String(error)
const linkPath = (link: EnsureItem['link']) => `${link.folder}/${link.name}`
function sameJob(job: Job, item: EnsureItem) {
  const value = job.params as { ref?: string; link?: EnsureItem['link'] }
  return value.ref === item.ref && value.link?.view === item.link.view && linkPath(value.link) === linkPath(item.link)
}
function row(requirement: Requirement, state: ModelState, job?: Job, error: string | null = null): GateModel {
  const progress = job ? { bytesDone: job.progress.bytesDone, bytesTotal: job.progress.bytesTotal, speed: job.progress.speed, eta: job.progress.eta, stage: job.progress.stage } : null
  return { key: requirement.key, group: requirement.group, title: requirement.title, state, progress, error, ...(job ? { jobId: job.id } : {}) }
}
/** One acquisition engine serves the plugins' explicit model groups. */
export function createModelsGate(deps: GateDeps) {
  const admissions = new Map<string, Promise<ModelsStatus>>()
  let admissionTail: Promise<unknown> = Promise.resolve()
  let disposed = false

  async function evaluate(requirements: Requirement[]) {
    if (!requirements.length) return { models: [] as GateModel[], incomplete: new Set<string>() }
    const [ensured, jobs] = await Promise.all([
      deps.weightroom.ensure(requirements.map((item) => item.ensure), { dryRun: true }),
      deps.weightroom.jobs({ type: 'download' }),
    ])
    const incomplete = new Set<string>()
    const models = await Promise.all(requirements.map(async (requirement): Promise<GateModel> => {
      const result = ensured.items[requirements.indexOf(requirement)]
      let present = result?.state === 'present' || result?.state === 'linked'
      if (present && requirement.hashes) {
        const record = result.modelId ? (await deps.weightroom.model(result.modelId)).record : null
        present = Boolean(record && Object.entries(requirement.hashes).every(([path, hash]) => record.files.some((file) => file.sha256?.toLowerCase() === hash.toLowerCase() && (file.remotePath === path || file.name === posix.basename(path)))))
        if (!present) incomplete.add(requirement.key)
      }
      if (present) return row(requirement, 'present')
      const matching = jobs.filter((job) => job.type === 'download' && sameJob(job, requirement.ensure)).sort((a, b) => b.createdAt.localeCompare(a.createdAt))
      const active = matching.find((job) => Object.hasOwn(runningStates, job.state))
      if (active) return row(requirement, runningStates[active.state], active)
      const latest = matching[0]
      if (latest?.state === 'failed' || latest?.state === 'cancelled') return row(requirement, 'failed', latest, latest.state === 'cancelled' ? 'The download was cancelled.' : latest.error?.trim() || 'The download failed.')
      if (incomplete.has(requirement.key)) return row(requirement, 'missing', undefined, 'The installed record does not contain every selected model file. Start preparation to download the complete selection.')
      return row(requirement, result?.state === 'queued' ? 'waiting' : 'missing')
    }))
    return { models, incomplete }
  }

  async function weightroomState(): Promise<ModelsStatus['weightroom']> {
    try { await deps.weightroom.jobs({ type: 'download', state: ['running'] }); return { ok: true } }
    catch (error) { return { ok: false, error: message(error) } }
  }
  async function stillCurrent(config: GateConfiguration) {
    if (disposed || (await deps.configuration()).revision !== config.revision) throw new Error('Runtime configuration changed. Review the current selection before starting it.')
  }
  async function plan(requested: GateRequirementSet) {
    const requirements: Requirement[] = []
    const problems: string[] = []
    for (const group of new Set(requested.groups)) {
      try {
        const stages = group === 'video' ? videoGroupStages(engineRegistry(await deps.catalog())) : group === 'vision' ? visionGroupStages(engineRegistry(await deps.catalog())) : [group]
        for (const stage of stages) requirements.push(...await comfyStageRequirements(deps.paths(), stage, group))
      }
      catch (error) { problems.push(message(error)) }
    }
    if (requested.groups.includes('image')) {
      for (const engine of engineRegistry(await deps.catalog()).image.filter((engine) => engine.supportStage)) {
        try {
          const installed = await deps.weightroom.models({ target: engine.target, kind: engine.model.kind, view: 'comfyui', limit: 1 })
          if (installed.items.length) requirements.push(...await comfyStageRequirements(deps.paths(), engine.supportStage!, 'image'))
        } catch (error) { problems.push(message(error)) }
      }
    }
    if (requested.groups.includes('video')) {
      // a further video engine's own support files, while any of its models is installed
      for (const engine of engineRegistry(await deps.catalog()).video.filter((engine) => engine.origin !== 'core')) {
        try {
          const installed = await deps.weightroom.models({ target: engine.target, kind: engine.model.kind, view: 'comfyui', limit: 1 })
          if (installed.items.length) requirements.push(...await comfyStageRequirements(deps.paths(), engine.supportStage, 'video'))
        } catch (error) { problems.push(message(error)) }
      }
    }
    return { requirements: [...new Map(requirements.map((item) => [item.key, item])).values()], problems }
  }

  async function inspect(requested: GateRequirementSet): Promise<ModelsStatus> {
    let reachable = await weightroomState()
    const planned = await plan(requested)
    let models = planned.requirements.map((item) => row(item, 'unknown'))
    if (reachable.ok) {
      try { models = (await evaluate(planned.requirements)).models }
      catch (error) { reachable = { ok: false, error: message(error) } }
    }
    return { weightroom: reachable, models, problems: planned.problems, ready: reachable.ok && !planned.problems.length && models.every((item) => item.state === 'present') }
  }

  async function beginStart(requested: GateRequirementSet, options: ModelPreparationOptions): Promise<ModelsStatus> {
    const config = await deps.configuration()
    if (options.expectedRevision !== undefined && config.revision !== options.expectedRevision) throw new Error('Runtime settings changed. Review the current configuration and restart preparation.')
    const planned = await plan(requested)
    if (planned.problems.length) return inspect(requested)
    const current = await evaluate(planned.requirements)
    await stillCurrent(config)
    for (const requirement of planned.requirements) {
      const state = current.models.find((item) => item.key === requirement.key)!
      if (!requirement.ensure?.ref || state.state === 'present' || ['downloading', 'waiting', 'paused'].includes(state.state)) continue
      await stillCurrent(config)
      if (current.incomplete.has(requirement.key)) await deps.weightroom.download({ ...requirement.ensure, ref: requirement.ensure.ref })
      else await deps.weightroom.ensure([requirement.ensure])
    }
    return inspect(requested)
  }
  function start(requested: GateRequirementSet, options: ModelPreparationOptions = {}): Promise<ModelsStatus> {
    if (disposed) return Promise.reject(new Error('Model preparation has stopped.'))
    const selection = { groups: [...new Set(requested.groups)].sort() }
    const key = JSON.stringify({ ...selection, expectedRevision: options.expectedRevision })
    const existing = admissions.get(key)
    if (existing) return existing
    const pending = admissionTail.then(() => beginStart(selection, options)).finally(() => { if (admissions.get(key) === pending) admissions.delete(key) })
    admissions.set(key, pending)
    admissionTail = pending.catch(() => {})
    return pending
  }
  async function stage(name: string, start: boolean): Promise<GateModel[]> {
    const requirements = await comfyStageRequirements(deps.paths(), name, 'image')
    if (start) await deps.weightroom.ensure(requirements.map((requirement) => requirement.ensure))
    return (await evaluate(requirements)).models
  }
  /** An engine's control stage plus the shared preprocessor stage (`control`), as one list; `start` has Weightroom download what is missing. */
  async function controlStages(engineStage: string, start: boolean): Promise<GateModel[]> {
    const groups = await Promise.all([engineStage, CONTROL_PREPROCESSORS_STAGE].map((name) => stage(name, start)))
    return [...new Map(groups.flat().map((item) => [item.key, item])).values()]
  }
  return { status: (requested: GateRequirementSet) => inspect(requested), start, stage, controlStages,
    idle: async () => { await admissionTail },
    dispose: async () => { disposed = true; await admissionTail },
  }
}

export type ModelsGate = ReturnType<typeof createModelsGate>
let shared: ModelsGate | null = null

export function modelsGate(): ModelsGate {
  return shared ??= createModelsGate({
    paths: repositoryGatePaths, weightroom: weightroom(), catalog: readCatalog, policies: readPolicies,
    configuration: async () => (await import('../settings-engine/service')).settingsEngine.readGlobalWithFiles(async (documents) => {
      const startup = documents.find((document) => document.id === 'app/startup')!
      const services = documents.find((document) => document.id === 'app/services')!
      return { revision: `${startup.source}\n${services.source}` }
    }),
  })
}
