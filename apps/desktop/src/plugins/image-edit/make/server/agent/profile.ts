import { makeBackend } from '../context'
import { modelPolicy } from '~/server/models-policy/policy'
import { scopeView, sessionInference, setupDepsOf } from '../session-setup'
import { builtInOn, pinnedLevels, resolveSetup } from '~/lib/picture-setup'
import type { ImageSession, KnowledgeEntry } from '~/plugins/image-edit/make/contracts/types'
import { editsSeparately, engineSummary } from '~/lib/image-inference/instructions'
import { inferenceProblem, generationSizes, resolveImageSize } from '~/lib/image-inference/config'
import { runSteps } from '~/lib/image-inference/plan'
import { outputSize } from '~/lib/image-inference/refine'
import { treeLabel } from '~/lib/image-inference/loras'
import { enginePrompting } from '~/lib/image-inference/prompting'
import { engineRegistry } from '~/lib/engines'
import { excerpt } from '~/server/agents/tools'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { applicable, appliedKnowledge } from './knowledge'
import { describeTask } from './tasks'
import { learningTask } from './engine-tools'

/** The image agent: makes and edits any image in one Make session (agent doc profiles/image-scratchpad). */
export const imageScratchpad: AgentProfileAdapter = {
  // `/sysprompt` and `/tools`: what this session overrides, read when each turn is prepared
  sessionOverrides: async (services, subjectId) => (await makeBackend(services).images.get(subjectId))?.overrides ?? {},
  saveSessionOverrides: async (services, subjectId, next) => { await makeBackend(services).images.setOverrides(subjectId, next) },
  // the session's image setup, resolved on the engine in effect (session-setup.ts): what every generation of this turn runs on
  imageInference: async (services, subjectId, docs) => {
    const deps = setupDepsOf(services)
    if (!deps) throw new Error('The image agent needs the image model library to resolve its session setup.')
    return sessionInference(makeBackend(services).images, subjectId, docs, deps)
  },
  values: async (subject, services) => {
    const policies = await services.policies()
    const docs = await services.docs()
    const adult = await modelPolicy().then((policy) => policy.nsfwAllowed).catch(() => false)
    const session = subject as unknown as ImageSession
    const store = makeBackend(services).images
    const catalog = await store.catalog(session.id)
    const finished = catalog.filter((image) => image.status === 'complete')
    const current = finished.find((image) => image.id === session.currentImageId)
    const deps = setupDepsOf(services)
    const inference = deps ? await sessionInference(store, session.id, docs, deps).catch(() => null) : null
    // the session's setup and rules as they resolve through its folders and the workspace's presets
    const view = await scopeView(store, { kind: 'session', id: session.id })
    const registry = engineRegistry(await services.catalog())
    const engineItem = inference ? registry.image.find((item) => item.id === inference.engine) : null

    // every installed image engine: what it is, its models installed, the workspace's preset for it (one settings read, no
    // resolution: the preset is read as set, with the catalogs cached) and what this session last used on it (from the index)
    const catalogOf = services.imageCatalog ? (engine: string) => services.imageCatalog!(engine) : null
    const workspace = await (await import('~/server/picture-setup/workspace')).workspacePictureLevelsAll().catch(() => null)
    const fileName = (name: string) => name.split('/').pop() ?? name
    const newestOn = new Map<string, string>()
    for (const image of finished) if (image.operation === 'generate' && image.engine && (newestOn.get(image.engine) ?? '') < image.id) newestOn.set(image.engine, image.id)
    const engineLines = await Promise.all(registry.image.map(async (item) => {
      let about = ''
      try { about = enginePrompting(docs.prompting, item.id).description.split(/(?<=[.!?])\s/)[0]?.trim() ?? '' } catch { /* no agent docs for it */ }
      let installed = 'unknown'
      if (catalogOf) { try { installed = String((await catalogOf(item.id)).models.length) } catch { /* unreadable library */ } }
      // the preset: the workspace's levels as they apply to this engine, over the built-in values
      let preset = 'engine default'
      if (workspace) {
        const levels = [workspace.all, ...(workspace.engines[item.id] ? [workspace.engines[item.id]!] : [])]
        const values = resolveSetup(pinnedLevels(levels, item.id), builtInOn(item.id)).values
        preset = [values.model ? `model ${fileName(values.model)}` : 'engine default', values.loras.length ? treeLabel(values.loras) : '', values.steps != null ? `${values.steps} steps` : ''].filter(Boolean).join(' + ')
      }
      let last = 'never'
      const newest = newestOn.get(item.id)
      if (newest) {
        const meta = await store.metadata(session.id, newest).catch(() => null)
        const model = typeof meta?.parameters.model === 'string' && meta.parameters.model ? fileName(meta.parameters.model) : typeof meta?.parameters.model_gguf === 'string' ? fileName(meta.parameters.model_gguf) : ''
        last = [model, meta?.loraTree?.length ? treeLabel(meta.loraTree) : ''].filter(Boolean).join(' + ') || 'never'
      }
      return `- ${item.id} · ${item.label}: ${about}; models installed: ${installed}; preset: ${preset}; last used here: ${last}`
    }))

    const { phrases } = policies.images.knowledge
    const knowledgeLine = (entry: KnowledgeEntry) => {
      const scope = [entry.scope.engine, ...entry.scope.families, ...entry.scope.subjects].filter(Boolean).join(', ')
      const setup = entry.setup ? ` · ${entry.setup.model ?? 'any model'}${entry.setup.loras.length ? ` + ${treeLabel(entry.setup.loras)}` : ''}` : ''
      return `- [${entry.status}] ${entry.skill}${scope ? ` (${scope})` : ''}${setup}: ${entry.evidence.score}/10${entry.evidence.target !== null ? ` (target ${entry.evidence.target})` : ''}${entry.prompt.use.length ? ` · use: ${entry.prompt.use.slice(0, phrases).join(', ')}` : ''}${entry.prompt.avoid.length ? ` · avoid: ${entry.prompt.avoid.slice(0, phrases).join(', ')}` : ''}`
    }

    // what applies to the newest request: every entry of the session's engine (entries without subjects apply to every
    // request); nothing applies while a task learns (its images are the experiment)
    const request = session.messages.findLast((message) => message.role === 'user')?.content ?? ''
    const admitted = inference && !learningTask(session.task) ? applicable(session.knowledge, { engine: inference.engine, families: [], subjects: [], text: request }) : []
    const applied = inference ? appliedKnowledge(admitted, null, policies) : null

    // a running task is described; otherwise the one the previous request ended with, so a loop can carry on from it
    const task = session.task
    const taskLine = task ? describeTask(task) : null
    const lastTaskLine = !task && session.lastTask ? `Ended with the previous request: ${describeTask(session.lastTask, true)}` : null

    // the newest scored image's verdict: the score, what it said, its problems and the fixes (the user's feedback card counts too)
    const rated = finished.findLast((image) => image.score !== undefined)
    const verdict = rated ? (await store.metadata(session.id, rated.id))?.judgements?.at(-1) : undefined
    const lastRating = rated && verdict
      ? `"${rated.label}" (${rated.id}): ${verdict.score}/10 for "${verdict.goal}"${verdict.model === 'user' ? ' (the user\'s score)' : ''}. ${verdict.verdict}${verdict.problems.length ? ` Problems: ${verdict.problems.join('; ')}.` : ''}${verdict.fixes.length ? ` Fixes: ${verdict.fixes.join('; ')}.` : ''}`
      : null

    // The effective size (the session's own or inherited from its folders and line, else the model's native size); no size
    // known yet reads as null, same words the guide uses, rather than failing the whole turn's State over a size no run has asked for.
    const size = view.setup.effective.size
    const adhitPose = inference?.engine === 'krea2' && inference.params?.krea_pose_model === 'adhit'
    const drawnSize = inference
      ? (() => { try { return resolveImageSize(null, size, generationSizes(inference), policies.images.dimensions, inference.model.title ?? inference.model.name ?? inference.definition.label) } catch { return null } })()
      : null
    // new images come out at the size a second pass makes of the drawn one (the guide says how they are drawn)
    const effectiveSize = drawnSize && inference?.refine ? (() => { try { return outputSize(drawnSize, inference.refine, policies.images.dimensions) } catch { return drawnSize } })() : drawnSize

    // folders the session sits in, outermost first; rules that apply, the inherited ones with where they come from
    const folders = view.setup.chain.filter((ref) => ref.kind === 'folder').map((ref) => ref.label)
    const rules = view.rules.effective.map((rule) => rule.from ? `- ${rule.text} (from ${rule.from.label})` : `- ${rule.text}`).join('\n') || null

    return {
      session_name: session.name, session_description: session.description, session_tags: session.tags,
      adult: adult ? 'on' : null,
      concept: session.concept || null,
      engine: engineItem ? `${engineItem.label} (${engineItem.short})` : inference?.engine ?? null,
      engines: engineLines.join('\n'),
      folder: folders.join(' › ') || null,
      width: effectiveSize?.width ?? null, height: effectiveSize?.height ?? null, steps: adhitPose ? 8 : (inference ? runSteps(inference, { fallbackSteps: session.settings.steps }) : null) ?? session.settings.steps,
      seed: session.settings.seed === null ? null : String(session.settings.seed),
      image_count: String(finished.length),
      current_image: current ? `${current.id} ("${current.label}")` : null,
      recent_images: finished.slice(-policies.agents.recentImages).reverse().map((image) =>
        `- ${image.id} · ${image.operation}${image.sourceImageId ? ` of ${image.sourceImageId}` : ''} · "${image.label}" · ${image.width}×${image.height}${image.tags.length ? ` · tags: ${image.tags.join(', ')}` : ''}${image.score !== undefined ? ` · rated ${image.score}/10` : ''}${image.id === session.currentImageId ? ' · CURRENT' : ''} · "${excerpt(image.prompt, policies.agents.recentImagePromptChars)}"`).join('\n'),
      // what generation runs on, edits when they run elsewhere, and why runs are refused when the setup has a problem
      in_use: inference
        ? `${adhitPose ? 'Adhit PoseBridge: its own full-precision Krea Turbo, fixed 8 steps and CFG 0; the configured pose is applied automatically. Omit the negative prompt and pose control from generate. No style LoRAs or custom sampler, model, text encoder or VAE.' : engineSummary(inference)} · model card: ${inference.agent?.modelCard ?? 'full'}${editsSeparately(inference) ? `; edits: ${engineSummary(inference.edit)}` : ''}${inferenceProblem(inference) ? ` (runs are refused: ${inferenceProblem(inference)!.reason})` : ''}`
        : null,
      knowledge: (session.knowledge?.entries ?? []).map(knowledgeLine).join('\n') || null,
      applied: applied && (applied.setup || applied.use.length || applied.avoid.length)
        ? `${applied.setup ? `${applied.setup.model ?? 'current model'}${applied.setup.loras.length ? ` + ${treeLabel(applied.setup.loras)}` : ''}` : 'no setup change'}${applied.use.length ? ` · use: ${applied.use.join(', ')}` : ''}${applied.avoid.length ? ` · avoid: ${applied.avoid.join(', ')}` : ''}${applied.sources.length ? ` (from: ${applied.sources.join(', ')})` : ''}`
        : null,
      rules,
      // Keep/Yeet is gone from the gallery: old reviews no longer steer the agent's prompts (the State shows no taste)
      taste: '',
      task: taskLine,
      last_task: lastTaskLine,
      last_rating: lastRating,
    }
  },
}
