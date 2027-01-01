import * as v from 'valibot'
import { makeBackend } from '../context'
import { scopeView } from '../session-setup'
import { ENGINE_BOUND } from '~/lib/picture-setup/fields'
import { turnInference } from './engine-tools'
import { loraPolicyProblem } from '~/lib/image-inference/agent-use'
import { setupText } from './sessions-profile'
import { createImageValidation, imageIdSchema } from '~/plugins/image-edit/make/contracts/validation'
import type { ImageFolder, ImageSession, ScopeConfig, ScopeKey, SessionRule } from '~/plugins/image-edit/make/contracts/types'
import { folderMoveProblem } from '~/plugins/image-edit/make/domain/scopes'
import { installedNamed, type ImageModelCatalog, type ImageModelOption } from '~/lib/image-inference/catalog'
import type { LoraStep } from '~/lib/image-inference/loras'
import { parseSecondPass, refineChoiceText } from '~/lib/image-inference/refine'
import { faceChoiceText, parseFacePass } from '~/lib/image-inference/face'
import { engineRegistry } from '~/lib/engines'
import { defineTool, type JsonValue, once, useConfiguredTool } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'

/** Image sessions: the sessions agent's tools to organize the workspace's sessions by engine, folder, rules and setup. */
const DOC = 'toolsets/image-sessions'

/** The options a name, or a relevant word of a query, matches: the best matches first (catalog order among equals). */
function matching(options: readonly ImageModelOption[], query: string): ImageModelOption[] {
  const words = query.toLowerCase().split(/[^a-z0-9]+/).filter((word) => word.length > 1)
  if (!words.length) return [...options]
  const score = (option: ImageModelOption) => {
    const haystack = [option.name, option.title, option.family ?? '', option.familyLabel ?? '', ...option.triggerWords, ...(option.tags ?? [])].join(' ').toLowerCase()
    return words.filter((word) => haystack.includes(word)).length
  }
  return options
    .map((option, index) => ({ option, index, score: score(option) }))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map((item) => item.option)
}

/** Rules as typed: one per line or `;`-separated, trimmed, empty ones dropped. */
const rulesOf = (input: string | undefined): SessionRule[] => (input ?? '').split(/[\n;]/).map((item) => item.trim()).filter(Boolean)
  .map((item) => ({ id: crypto.randomUUID(), text: item }))

const tagsOf = (input: string | undefined): string[] => (input ?? '').split(',').map((item) => item.trim()).filter(Boolean)

function register(context: ToolsetContext) {
  const limits = context.policies.validation
  const { sessionNameSchema, conceptSchema, folderNameSchema } = createImageValidation(context.policies)
  const describe = (tool: string) => context.docs.render(DOC, `Tool: ${tool}`, {})
  const images = () => makeBackend(context.services).images
  const engines = engineRegistry(context.catalog).image

  // inputs: optional text is empty when left out (an empty folder means the root); required references are trimmed and non-empty
  const nameInput = v.pipe(v.string(), v.maxLength(limits.nameChars))
  const ref = v.pipe(nameInput, v.trim(), v.minLength(1))
  const optionalName = v.optional(nameInput)
  const optionalDescription = v.optional(v.pipe(v.string(), v.maxLength(limits.descriptionChars)))
  const optionalRules = v.optional(v.pipe(v.string(), v.maxLength(limits.longTextChars)))

  /** The image engine a name means (id, label or short name, then an alphanumeric part of one), else an error listing the engines. */
  const engineOf = (name: string) => {
    const wanted = name.trim().toLowerCase()
    const flat = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, '')
    const key = flat(name)
    const found = engines.find((item) => item.id === name.trim())
      ?? engines.find((item) => item.label.toLowerCase() === wanted || item.short.toLowerCase() === wanted)
      ?? (key ? engines.find((item) => [item.id, item.label, item.short].some((text) => flat(text).includes(key))) : undefined)
    if (!found) throw new Error(`There is no image engine "${name}". The engines are: ${engines.map((item) => `${item.id} (${item.short})`).join(', ')}.`)
    return found
  }

  /** A folder by id, else by its unique name. */
  const folderOf = async (name: string): Promise<ImageFolder> => {
    const library = await images().library()
    const byId = library.folders.find((folder) => folder.id === name)
    if (byId) return byId
    const named = library.folders.filter((folder) => folder.name.toLowerCase() === name.trim().toLowerCase())
    if (named.length === 1) return named[0]!
    if (named.length > 1) throw new Error(`"${name}" is the name of ${named.length} folders (${named.map((folder) => folder.id).join('; ')}): give the id.`)
    throw new Error(`There is no folder "${name}". Folders: ${library.folders.map((folder) => `${folder.id} "${folder.name}"`).join(', ') || 'none yet'}.`)
  }

  const sessionOf = async (id: string): Promise<ImageSession> => {
    const session = await images().get(id)
    if (!session) throw new Error(`There is no session ${id}.`)
    return session
  }

  /** The one scope a call names: a folder or a session (exactly one), else why not. */
  const scopeOf = async (input: { folder?: string; session?: string }): Promise<{ scope: ScopeKey } | { error: string }> => {
    const given = [input.folder, input.session].filter(Boolean)
    if (given.length !== 1) return { error: 'Name exactly one target: folder or session.' }
    if (input.folder) return { scope: { kind: 'folder', id: (await folderOf(input.folder)).id } }
    return { scope: { kind: 'session', id: (await sessionOf(input.session!)).id } }
  }

  /** An engine's catalog of installed models and LoRAs; an unreadable one is an error the agent can read. */
  const catalogOf = async (engine: string): Promise<ImageModelCatalog> => {
    if (!context.services.imageCatalog) throw new Error('The model library is not available here.')
    const catalog = await context.services.imageCatalog(engine)
    if (catalog.error) throw new Error(`The model library could not be read: ${catalog.error}`)
    return catalog
  }

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'create_session',
    description: describe('create_session'),
    input: v.strictObject({
      name: sessionNameSchema, engine: v.optional(ref), concept: v.optional(conceptSchema), folder: optionalName,
      rules: optionalRules, description: optionalDescription, tags: optionalRules,
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const engine = data.engine ? engineOf(data.engine) : null
      const folder = data.folder?.trim() ? await folderOf(data.folder.trim()) : null
      const rules = rulesOf(data.rules)
      const session = await images().create({
        name: data.name, engine: engine?.id, folder: folder?.id ?? null, concept: data.concept,
        description: data.description, tags: tagsOf(data.tags), rules: rules.length ? rules : undefined,
      })
      const where = folder?.name ?? 'the root'
      const on = engine?.label ?? 'the default engine'
      context.record({ kind: 'create', label: `Created the session "${session.name}"`, status: 'done', detail: `${on}, ${where}`, imageId: null, targetId: session.id })
      return { output: { created: session.id, name: session.name, engine: on, folder: where } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'delete_session',
    description: describe('delete_session'),
    input: v.strictObject({ session: imageIdSchema }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const session = await sessionOf(data.session)
      // As the sessions page does: its agent first (it can start runs), then any run, so nothing writes into it once it is gone.
      const { agentSessions } = await import('~/server/agents/sessions')
      await agentSessions.forget('image-scratchpad', session.id)
      await makeBackend(context.services).scratchJobs.cancel(session.id)
      await images().remove(session.id)
      context.record({ kind: 'delete', label: `Deleted the session "${session.name}"`, status: 'done', detail: null, imageId: null })
      return { output: { deleted: session.id, name: session.name } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'move_session',
    description: describe('move_session'),
    input: v.strictObject({ session: imageIdSchema, folder: optionalName }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const session = await sessionOf(data.session)
      const folder = data.folder?.trim() ? await folderOf(data.folder.trim()) : null
      const { agentSessions } = await import('~/server/agents/sessions')
      const jobs = makeBackend(context.services).scratchJobs
      await images().move({ kind: 'session', id: session.id }, { folder: folder?.id ?? null }, (sessions) => {
        const working = sessions.find((item) => agentSessions.busy('image-scratchpad', item.id) || jobs.running(item.id))
        return working ? `"${working.name}" is working right now (its agent or an image run). Stop it, then move it.` : null
      })
      const where = folder?.name ?? 'the root'
      context.record({ kind: 'move', label: `Moved the session "${session.name}" to ${where}`, status: 'done', detail: null, imageId: null, targetId: session.id })
      return { output: { moved: session.id, name: session.name, folder: where } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'create_folder',
    description: describe('create_folder'),
    input: v.strictObject({ name: folderNameSchema, parent: optionalName, description: optionalDescription, rules: optionalRules }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const parent = data.parent?.trim() ? await folderOf(data.parent.trim()) : null
      const rules = rulesOf(data.rules)
      const folder = await images().createFolder({
        name: data.name, parent: parent?.id, description: data.description, rules: rules.length ? rules : undefined,
      })
      const where = parent?.name ?? 'the root'
      context.record({ kind: 'folder', label: `Created the folder "${folder.name}"`, status: 'done', detail: `in ${where}`, imageId: null, targetId: folder.id })
      return { output: { created: folder.id, name: folder.name, parent: where } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'update_folder',
    description: describe('update_folder'),
    input: v.strictObject({
      folder: ref, name: v.optional(folderNameSchema), description: optionalDescription,
      parent: v.optional(v.pipe(v.string(), v.maxLength(limits.nameChars))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const library = await images().library()
      const folder = await folderOf(data.folder)
      // parent: absent keeps the folder where it is, empty moves it to the root, else another folder
      const parent = data.parent?.trim() ? await folderOf(data.parent.trim()) : null
      if (data.parent !== undefined) {
        const problem = folderMoveProblem(library, folder.id, parent?.id ?? null)
        if (problem) throw new Error(problem)
      }
      const patch: { name?: string; description?: string; parent?: string | null } = {}
      if (data.name !== undefined) patch.name = data.name
      if (data.description !== undefined) patch.description = data.description
      if (data.parent !== undefined) patch.parent = parent?.id ?? null
      const updated = await images().updateFolder(folder.id, patch)
      const where = updated.parent ? (library.folders.find((item) => item.id === updated.parent)?.name ?? 'another folder') : 'the root'
      context.record({ kind: 'folder', label: `Updated the folder "${updated.name}"`, status: 'done', detail: `in ${where}`, imageId: null, targetId: updated.id })
      return { output: { updated: updated.id, name: updated.name, parent: where } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'delete_folder',
    description: describe('delete_folder'),
    input: v.strictObject({ folder: ref }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const library = await images().library()
      const folder = await folderOf(data.folder)
      const parent = folder.parent ? library.folders.find((item) => item.id === folder.parent) ?? null : null
      const destination = parent ? parent.name : 'the root'
      const moved = await images().removeFolder(folder.id)
      context.record({ kind: 'delete', label: `Deleted the folder "${folder.name}"`, status: 'done', detail: `${moved.movedSessions} sessions and ${moved.movedFolders} folders moved to ${destination}`, imageId: null, targetId: folder.id })
      return { output: { deleted: folder.id, name: folder.name, sessions_moved: moved.movedSessions, folders_moved: moved.movedFolders, moved_to: destination } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'set_rules',
    description: describe('set_rules'),
    input: v.strictObject({ rules: v.pipe(v.string(), v.maxLength(limits.longTextChars)), folder: optionalName, session: v.optional(imageIdSchema) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const target = await scopeOf(data)
      if ('error' in target) return { output: { ok: false, error: target.error } }
      await images().setScopeRules(target.scope, rulesOf(data.rules))
      const view = await scopeView(images(), target.scope)
      const own = view.rules.own.map((rule) => rule.text)
      context.record({ kind: 'rules', label: `Set the rules of ${view.scope.label}`, status: 'done', detail: own.join(' | ') || 'none of its own', imageId: null, targetId: target.scope.id })
      return { output: { ok: true, scope: view.scope.label, rules_in_effect: view.rules.effective.map((rule) => rule.text) } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'set_setup',
    description: describe('set_setup'),
    input: v.strictObject({
      engine: v.optional(ref), folder: optionalName, session: v.optional(imageIdSchema),
      model: v.optional(v.pipe(v.string(), v.maxLength(limits.pathChars))),
      loras: v.optional(v.pipe(v.string(), v.maxLength(limits.longTextChars))),
      steps: v.optional(v.pipe(v.string(), v.maxLength(16))),
      second_pass: v.optional(v.pipe(v.string(), v.maxLength(40))),
      face_pass: v.optional(v.pipe(v.string(), v.maxLength(40))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const target = await scopeOf(data)
      if ('error' in target) return { output: { ok: false, error: target.error } }
      const model = data.model?.trim() || undefined
      const loras = data.loras?.trim() || undefined
      const steps = data.steps?.trim() || undefined
      const secondPass = data.second_pass?.trim() || undefined
      const facePass = data.face_pass?.trim() || undefined
      const engineName = data.engine?.trim() || undefined
      if (engineName === undefined && model === undefined && loras === undefined && steps === undefined && secondPass === undefined && facePass === undefined) return { output: { ok: false, error: 'Nothing to change: give engine, model, loras, steps, second_pass or face_pass.' } }
      if (loras !== undefined) {
        const refused = loraPolicyProblem(turnInference(context).get().agent, 'set_setup\'s loras')
        if (refused) return { output: { ok: false, error: refused } }
      }

      const view = await scopeView(images(), target.scope)
      const own: ScopeConfig = { ...view.setup.own }
      const changed: string[] = []

      // another engine starts every engine-bound field over: its workspace preset applies, then what is set here
      let engine = engines.find((item) => item.id === view.setup.engine)
      if (engineName !== undefined) {
        const next = engineOf(engineName)
        if (next.id !== view.setup.engine) {
          for (const field of ENGINE_BOUND) delete (own as Record<string, unknown>)[field]
          changed.push(`engine ${next.label} (its preset applies)`)
        }
        own.engine = next.id
        engine = next
      }
      if (!engine) throw new Error(`${view.scope.label} has no image engine ("${view.setup.engine}" is not installed).`)

      if (model !== undefined || loras !== undefined) {
        const catalog = await catalogOf(engine.id)
        if (model !== undefined) {
          if (model.toLowerCase() === 'default') {
            delete own.model
            changed.push('the engine\'s default model')
          } else {
            const name = installedNamed(catalog.models, model)
            if (!name) throw new Error(`No installed model named "${model}" for ${engine.label}. The models tool lists the installed ones.`)
            own.model = name
            changed.push(`model ${name.split('/').pop()}`)
          }
        }
        if (loras !== undefined) {
          if (loras.toLowerCase() === 'none') {
            own.loras = []
            changed.push('no LoRAs')
          } else {
            const picks: { name: string; strength: number }[] = []
            const bounds = context.policies.validation.loraStrength
            for (const part of loras.split(',').map((item) => item.trim()).filter(Boolean)) {
              const at = part.lastIndexOf('@')
              const wanted = (at >= 0 ? part.slice(0, at) : part).trim()
              const strength = at >= 0 ? Number(part.slice(at + 1)) : 1
              if (!Number.isFinite(strength) || strength < bounds.min || strength > bounds.max) throw new Error(`The LoRA strength in "${part}" must be between ${bounds.min} and ${bounds.max}.`)
              const name = installedNamed(catalog.loras, wanted)
              if (!name) throw new Error(`No installed LoRA named "${wanted}" for ${engine.label}. The models tool lists the installed ones.`)
              if (picks.some((pick) => pick.name === name)) throw new Error(`The LoRA ${name} is listed twice.`)
              picks.push({ name, strength })
            }
            own.loras = picks.map((pick): LoraStep => ({ kind: 'base', ...pick }))
            changed.push(picks.length ? `LoRAs ${picks.map((pick) => `${pick.name.split('/').pop()}@${pick.strength}`).join(', ')}` : 'no LoRAs')
          }
        }
      }

      if (steps !== undefined) {
        if (steps.toLowerCase() === 'default') {
          delete own.steps
          changed.push('the preset\'s steps')
        } else {
          const count = Number(steps)
          const bounds = context.policies.images.steps
          if (!Number.isInteger(count) || count < bounds.min || count > bounds.max) throw new Error(`steps must be a whole number from ${bounds.min} to ${bounds.max}, or "default".`)
          own.steps = count
          changed.push(`${count} steps`)
        }
      }

      if (secondPass !== undefined) {
        if (secondPass.toLowerCase() === 'default') {
          delete own.refine
          changed.push('the inherited second pass')
        } else {
          const declared = engine.refine
          const parsed = parseSecondPass(secondPass, declared, view.setup.effective.refine, context.policies)
          if ('error' in parsed) throw new Error(`${parsed.error} ${engine.label} is the engine.`)
          own.refine = parsed.choice
          changed.push(refineChoiceText(parsed.choice))
        }
      }

      if (facePass !== undefined) {
        if (facePass.toLowerCase() === 'default') {
          delete own.face
          changed.push('the inherited face pass')
        } else {
          const declared = engine.face
          const parsed = parseFacePass(facePass, declared, view.setup.effective.face, context.policies)
          if ('error' in parsed) throw new Error(`${parsed.error} ${engine.label} is the engine.`)
          own.face = parsed.choice
          changed.push(faceChoiceText(parsed.choice))
        }
      }

      await images().setScopeConfig(target.scope, own)
      const after = await scopeView(images(), target.scope)
      context.record({ kind: 'setup', label: `Set the setup of ${after.scope.label}`, status: 'done', detail: changed.join(', '), imageId: null, targetId: target.scope.id })
      return { output: { ok: true, scope: after.scope.label, setup: setupText(after.setup.effective) } }
    }),
  }))

  useConfiguredTool(context, 'image-sessions', defineTool({
    name: 'models',
    description: describe('models'),
    input: v.strictObject({ engine: ref, query: v.optional(v.pipe(v.string(), v.maxLength(limits.queryChars))) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const engine = engineOf(data.engine)
      const catalog = await catalogOf(engine.id)
      const query = data.query?.trim() ?? ''
      const limit = context.policies.images.listModels
      const title = engine.label
      const entry = (option: ImageModelOption) => ({ name: option.name, title: option.title, family: option.familyLabel ?? option.family, trigger_words: option.triggerWords })
      const models = matching(catalog.models, query)
      const loras = matching(catalog.loras, query)
      context.record({ kind: 'research', label: `Looked at the models of ${title}`, status: 'done', detail: query || null, imageId: null })
      return { output: {
        engine: title,
        models: models.slice(0, limit).map(entry),
        ...(models.length > limit ? { more_models: models.length - limit } : {}),
        loras: loras.slice(0, limit).map(entry),
        ...(loras.length > limit ? { more_loras: loras.length - limit } : {}),
      } }
    }),
  }))
}

export const imageSessionsToolset: Toolset = { id: 'image-sessions', instructions: (context) => context.docs.render(DOC, 'Instructions', {}), register }
