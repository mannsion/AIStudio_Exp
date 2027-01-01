import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { canonicalSettingsJson } from '../../lib/settings-engine/documents'
import type { SettingsDocument } from '../../lib/settings-engine/types'
import type { GlobalSettingsMigration } from './engine'

/** A catalog entry with its id: an H3 preset, a video mode or an engine. */
type Named = { id: string; [key: string]: unknown }

/**
 * What app/catalog 59 shipped for the entries app/catalog 60 changed: five H3Studio presets (dense-final did not change), the video engine's
 * turbo mode, Qwen-Image's model role and three H3Studio toolset descriptions. A saved entry equal to one of these was not changed by its
 * user, so an update replaces it with the shipped 60 entry; anything else the user changed stays. Stored documents have their keys sorted, so
 * entries are compared with canonicalSettingsJson (key order ignored), never with the order these constants were written in.
 */
const H3_PRESETS_59: Named[] = [
  {
    id: 'sketch',
    label: 'Sketch',
    description: 'The fastest look at a shot: 4 steps with the 4-step turbo LoRAs, to check framing and motion before spending more time.',
    frames: { model: 'minimax_h3_fl2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-fl2va-model', loras: [{ name: 'minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors', strength: 1, stage: 'minimax-h3-turbo-768' }], steps: 4, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 6, audio: 3 }, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
    references: { model: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-model', loras: [{ name: 'minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors', strength: 1, stage: 'minimax-h3-turbo-768' }], steps: 4, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 12, audio: 3 }, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
  },
  {
    id: 'draft',
    label: 'Draft',
    description: 'A quick take to judge a shot: 8 steps with the 8-step turbo LoRAs and sparse attention.',
    frames: { model: 'minimax_h3_fl2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-fl2va-model', loras: [{ name: 'minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors', strength: 1, stage: 'minimax-h3-fl2va-turbo-8-768' }], steps: 8, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 6, audio: 3 }, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
    references: { model: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-model', loras: [{ name: 'minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors', strength: 1, stage: 'minimax-h3-turbo' }], steps: 8, sampler: 'res_multistep', scheduler: 'simple', shift: null, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
  },
  {
    id: 'review',
    label: 'Review',
    description: 'A closer look at a shot that works: the Draft setup at 12 steps instead of 8.',
    frames: { model: 'minimax_h3_fl2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-fl2va-model', loras: [{ name: 'minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors', strength: 1, stage: 'minimax-h3-fl2va-turbo-8-768' }], steps: 12, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 6, audio: 3 }, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
    references: { model: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-model', loras: [{ name: 'minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors', strength: 1, stage: 'minimax-h3-turbo' }], steps: 12, sampler: 'res_multistep', scheduler: 'simple', shift: null, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
  },
  {
    id: 'final',
    label: 'Final',
    description: 'The finished take: the full models at 25 steps with no LoRA, and sparse attention between 40% and 90% of the steps to save time.',
    frames: { model: 'minimax_h3_fl2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-fl2va-model', loras: [], steps: 25, sampler: 'res_multistep', scheduler: 'simple', shift: null, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.4, end: 0.9, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
    references: { model: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-model', loras: [], steps: 25, sampler: 'res_multistep', scheduler: 'simple', shift: null, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.4, end: 0.9, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
  },
  {
    id: 'fasth3',
    label: 'FastH3 V2',
    description: 'FastVideo\'s 8-step FastH3 V2 for shots with pictures, with its sparse attention built in; shots made from references run the Draft setup.',
    frames: { model: 'fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors', stage: 'minimax-h3-fast', loras: [], steps: 8, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 10, audio: 3 }, attention: 'kitchen', sparse: { method: 'vsa', value: 10, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
    references: { model: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', stage: 'minimax-h3-model', loras: [{ name: 'minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors', strength: 1, stage: 'minimax-h3-turbo' }], steps: 8, sampler: 'res_multistep', scheduler: 'simple', shift: null, attention: 'kitchen', sparse: { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: false }, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null },
  },
]
const H3_TURBO_MODE_59: Named = {
  id: 'turbo',
  label: 'Turbo LoRA',
  description: 'lightx2v\'s 8-step turbo LoRAs on the full models: fastest, with jumpier motion and plainer sound.',
  frames: { stage: 'minimax-h3-fl2va-model', model: 'minimax_h3_fl2va_pruned_int8_convrot.safetensors', lora: { stage: 'minimax-h3-fl2va-turbo', name: 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors', strength: 1 }, steps: { draft: 8, final: 8 }, sampler: 'res_multistep', scheduler: 'simple', attention: 'kitchen' },
  references: { stage: 'minimax-h3-model', model: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', lora: { stage: 'minimax-h3-turbo', name: 'minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors', strength: 1 }, steps: { draft: 8, final: 8 }, sampler: 'res_multistep', scheduler: 'simple', attention: 'kitchen' },
}
const QWEN_IMAGE_MODEL_ROLE_59: Record<string, unknown> = { role: 'model', label: 'Diffusion model', kinds: ['diffusion-model', 'checkpoint'], families: [{ is: 'qwen-image-2.1', fit: 'native' }], folder: 'diffusion_models', required: false, standardStage: 'qwen-image-model' }
const H3_TOOLSET_DESCRIPTIONS_59: Record<string, string> = {
  'h3studio-shots': 'Build H3 shots on the frame timeline as the user asks: add a shot (empty or from a template), set its model and length, pin pictures, clips and audio at frames, add and remove references, set control, continue from a take, write its words (cuts, lines, sound), set sampling, estimate the cost, render takes and run a scene. It never switches a model, moves a pin or changes a preset on its own.',
  'h3studio-takes': 'Review takes: choose a shot\'s take, render the chosen take again at the final preset, turn frames into stills and ranges into clips or audio, and rebuild stale takes.',
  'h3studio-stitch': 'Cut takes together: build a cut from the story, hand a cut to the editor (a helper on this agent\'s model that submits an edit decision list), place and trim clips, set transitions, make an H3 bridge between two clips, add music and sound tracks, duck them under dialogue, add titles and render the cut.',
}

/** Upgrades global settings documents across retired services, renamed fields, and newly shipped providers/engines. */
export function migrateRuntimeSettings(current: readonly SettingsDocument[], incoming: readonly SettingsDocument[], previous: readonly SettingsDocument[] = current): GlobalSettingsMigration {
  const result: GlobalSettingsMigration = { changes: [], retire: [] }
  const services = current.find((document) => document.id === 'app/services')
  const sourceServices = incoming.find((document) => document.id === 'app/services')
  // app/settings 23 retired the Showrunner plugin's settings: a saved `showrunner` block is dropped, so the document still reads
  // (a document the contract rejects would otherwise be replaced by the shipped default, losing every agent and provider choice)
  const appSettings = current.find((document) => document.id === 'app/settings')
  if (appSettings && appSettings.value && typeof appSettings.value === 'object' && 'showrunner' in appSettings.value) {
    const { showrunner: _retired, ...value } = appSettings.value as Record<string, unknown>
    result.changes.push({ id: appSettings.id, value })
  }
  const oldServices = previous.find((document) => document.id === 'app/services')
  if (services && sourceServices && oldServices && oldServices.version < 4 && sourceServices.version >= 4 && typeof services.value !== 'string' && typeof oldServices.value !== 'string') {
    const existing = result.changes.find((change) => change.id === services.id)
    const value = structuredClone(existing?.value ?? services.value) as Record<string, unknown>
    const next = value.connections as Record<string, { mode: string; computeBackend?: string | null }>
    const old = oldServices.value.connections as Record<string, { mode: string; computeBackend?: unknown; device?: { kind?: string } | null }>
    let changed = false
    for (const definition of bootstrap.services) {
      const prior = old[definition.id], connection = next[definition.id]
      if (!prior || !connection || Object.hasOwn(prior, 'computeBackend')) continue
      // Version 3 had one implicit NVIDIA/CUDA implementation. Preserve that explicit physical choice once.
      const backend = connection.mode === 'local' && definition.hardware && prior.device?.kind === 'nvidia' && definition.hardware.computeBackends.some((backend) => backend.id === 'cuda' && backend.available) ? 'cuda' : connection.mode !== 'local' || !definition.hardware ? null : connection.computeBackend ?? null
      if (connection.computeBackend !== backend) { connection.computeBackend = backend; changed = true }
    }
    if (changed) {
      if (existing) existing.value = value
      else result.changes.push({ id: services.id, value })
    }
  }
  // Any saved connection missing a field the catalog now declares gets it added empty, generically (e.g. ComfyUI's performance optimizations).
  if (services && sourceServices && sourceServices.version >= 6 && typeof services.value !== 'string') {
    const existing = result.changes.find((change) => change.id === services.id)
    const value = structuredClone(existing?.value ?? services.value) as Record<string, unknown>
    const connections = value.connections as Record<string, { configuration?: Record<string, string> }>
    let changed = false
    for (const definition of bootstrap.services) {
      const connection = connections[definition.id]
      if (!connection) continue
      const configuration = { ...connection.configuration }
      for (const field of definition.configuration) if (!Object.hasOwn(configuration, field.id)) { configuration[field.id] = ''; changed = true }
      connection.configuration = configuration
    }
    if (changed) { if (existing) existing.value = value; else result.changes.push({ id: services.id, value }) }
  }
  // A saved connection for a service the catalog no longer has (app/services 8 retired NATS: events go through
  // Conductor's own hub) is dropped, so the remaining settings stay valid.
  if (services && sourceServices && sourceServices.version >= 8 && typeof services.value !== 'string') {
    const existing = result.changes.find((change) => change.id === services.id)
    const value = structuredClone(existing?.value ?? services.value) as Record<string, unknown>
    const connections = value.connections as Record<string, unknown>
    const known = new Set(bootstrap.services.map((definition) => definition.id))
    const retired = Object.keys(connections).filter((id) => !known.has(id))
    for (const id of retired) delete connections[id]
    if (retired.length) { if (existing) existing.value = value; else result.changes.push({ id: services.id, value }) }
  }
  // app/services 10 dropped the legacy runtime backend choice and its model sources.
  if (services && sourceServices && sourceServices.version >= 10 && typeof services.value !== 'string') {
    const existing = result.changes.find((change) => change.id === services.id)
    const value = structuredClone(existing?.value ?? services.value) as Record<string, unknown>
    const removed = ['backend', 'modelSources'].filter((key) => Object.hasOwn(value, key))
    const paths = removed.map((key) => `/${key}`)
    for (const key of removed) delete value[key]
    if (paths.length) {
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), ...paths] }
      else result.changes.push({ id: services.id, value, resolvedConflictPaths: paths })
    }
  }
  // app/services 13 added the vision service (CPU by default); a saved document from before it gets its connection, so it stays valid.
  if (services && sourceServices && sourceServices.version >= 13 && typeof services.value !== 'string') {
    const connections = (services.value as { connections?: Record<string, unknown> }).connections
    if (connections && !Object.hasOwn(connections, 'vision')) {
      const existing = result.changes.find((change) => change.id === services.id)
      const value = structuredClone(existing?.value ?? services.value) as { connections: Record<string, unknown> }
      value.connections.vision = { mode: 'local', url: '', device: { kind: 'cpu' }, computeBackend: 'cpu', configuration: {} }
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/connections/vision'] }
      else result.changes.push({ id: services.id, value, resolvedConflictPaths: ['/connections/vision'] })
    }
  }
  // app/services 14 moved the Weightroom model assistant into Weightroom's own settings; the saved `assistant` value is dropped.
  if (services && sourceServices && sourceServices.version >= 14 && typeof services.value !== 'string' && Object.hasOwn(services.value, 'assistant')) {
    const existing = result.changes.find((change) => change.id === services.id)
    const value = structuredClone(existing?.value ?? services.value) as Record<string, unknown>
    delete value.assistant
    if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/assistant'] }
    else result.changes.push({ id: services.id, value, resolvedConflictPaths: ['/assistant'] })
  }
  const startup = current.find((document) => document.id === 'app/startup')
  const sourceStartup = incoming.find((document) => document.id === 'app/startup')
  if (startup && sourceStartup && sourceStartup.version >= 2 && typeof startup.value !== 'string') {
    // app/startup 4 retired the runtime backend service (`backendService`)
    const removed = ['requiredAgents', 'proxyAgentRequirements', 'providerServices', 'proxyToolsetServices', 'requiredModelGroups', ...(sourceStartup.version >= 4 ? ['backendService'] : [])]
    const value = structuredClone(startup.value)
    if (removed.some((key) => Object.hasOwn(value, key))) {
      for (const key of removed) delete value[key]
      result.changes.push({ id: startup.id, value, resolvedConflictPaths: removed.map((key) => `/${key}`) })
    }
  }
  // app/startup 5: the vision service is a required service while it is enabled; a saved list without it gets it appended.
  if (startup && sourceStartup && sourceStartup.version >= 5 && typeof startup.value !== 'string') {
    const existing = result.changes.find((change) => change.id === startup.id)
    const value = structuredClone(existing?.value ?? startup.value) as { requiredServices?: string[] }
    if (Array.isArray(value.requiredServices) && !value.requiredServices.includes('vision')) {
      value.requiredServices = [...value.requiredServices, 'vision']
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/requiredServices'] }
      else result.changes.push({ id: startup.id, value, resolvedConflictPaths: ['/requiredServices'] })
    }
  }
  // app/startup 6: every service is required (the video engine and media too); a saved list gets the missing ones appended.
  if (startup && sourceStartup && sourceStartup.version >= 6 && typeof startup.value !== 'string') {
    const existing = result.changes.find((change) => change.id === startup.id)
    const value = structuredClone(existing?.value ?? startup.value) as { requiredServices?: string[] }
    const missing = ['comfyui-video', 'media'].filter((id) => Array.isArray(value.requiredServices) && !value.requiredServices.includes(id))
    if (missing.length) {
      value.requiredServices = [...value.requiredServices!, ...missing]
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/requiredServices'] }
      else result.changes.push({ id: startup.id, value, resolvedConflictPaths: ['/requiredServices'] })
    }
  }
  // app/settings 4 added the image scratchpad's sessions agent: it starts on the model the image agent already uses,
  // so the plugin stays ready without another setup step.
  const settings = current.find((document) => document.id === 'app/settings')
  const sourceSettings = incoming.find((document) => document.id === 'app/settings')
  const oldSettings = previous.find((document) => document.id === 'app/settings')
  if (settings && sourceSettings && oldSettings && oldSettings.version < 4 && sourceSettings.version >= 4 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const image = agents?.['image-scratchpad'], sessions = agents?.['image-sessions']
    if (image?.provider && sessions && !sessions.provider) {
      const value = structuredClone(settings.value) as { agents: typeof agents }
      value.agents!['image-sessions'] = { ...sessions, provider: image.provider, model: image.model }
      result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 5 added the Image Edit plugin's edit agent: it also starts on the image agent's model.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 5 && sourceSettings.version >= 5 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const image = agents?.['image-scratchpad'], edit = agents?.['image-edit']
    if (image?.provider && edit && !edit.provider) {
      const existing = result.changes.find((change) => change.id === settings.id)
      const value = structuredClone(existing?.value ?? settings.value) as { agents: typeof agents }
      value.agents!['image-edit'] = { ...edit, provider: image.provider, model: image.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 6 added Model Studio's LoRA Forge agent: it too starts on the image agent's model.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 6 && sourceSettings.version >= 6 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const image = agents?.['image-scratchpad'], forge = agents?.['lora-forge']
    if (image?.provider && forge && !forge.provider) {
      const existing = result.changes.find((change) => change.id === settings.id)
      const value = structuredClone(existing?.value ?? settings.value) as { agents: typeof agents }
      value.agents!['lora-forge'] = { ...forge, provider: image.provider, model: image.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // Motion Studio starts with the configured People model when the profile is introduced.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 34 && sourceSettings.version >= 34 && typeof settings.value !== 'string') {
    const existing = result.changes.find((change) => change.id === settings.id)
    const saved = (existing?.value ?? settings.value) as { agents?: Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> }
    const people = saved.agents?.people, motion = saved.agents?.['people-motion']
    if (people?.provider && motion && !motion.provider) {
      const value = structuredClone(saved)
      value.agents!['people-motion'] = { ...motion, provider: people.provider, model: people.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 9 added Film Studio's shot agent: it starts on the Director's model.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 9 && sourceSettings.version >= 9 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const director = agents?.['film-director'], shot = agents?.['film-shot']
    if (director?.provider && shot && !shot.provider) {
      const existing = result.changes.find((change) => change.id === settings.id)
      const value = structuredClone(existing?.value ?? settings.value) as { agents: typeof agents }
      value.agents!['film-shot'] = { ...shot, provider: director.provider, model: director.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 12: the Studio's per-shot agent is gone: its saved model goes with it.
  if (settings && sourceSettings && sourceSettings.version >= 12 && typeof settings.value !== 'string') {
    const existing = result.changes.find((change) => change.id === settings.id)
    const saved = (existing?.value ?? settings.value) as { agents?: Record<string, unknown> }
    if (saved.agents && Object.hasOwn(saved.agents, 'film-shot')) {
      const value = structuredClone(saved)
      delete value.agents!['film-shot']
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 13: Video › Scratch's agent lost its pictures, judge and music toolsets (app/catalog 42): their saved switches go with them.
  if (settings && sourceSettings && sourceSettings.version >= 13 && typeof settings.value !== 'string') {
    const existing = result.changes.find((change) => change.id === settings.id)
    const saved = (existing?.value ?? settings.value) as { agents?: Record<string, { toolsets?: Record<string, boolean> }> }
    const retired = ['video-pictures', 'video-judge', 'video-music', 'video-scout']
    const toolsets = saved.agents?.['video-scratch']?.toolsets
    if (toolsets && retired.some((id) => Object.hasOwn(toolsets, id))) {
      const value = structuredClone(saved)
      for (const id of retired) delete value.agents!['video-scratch']!.toolsets![id]
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 10 added Video › Scratch's agent: it also starts on the Director's model.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 10 && sourceSettings.version >= 10 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const director = agents?.['film-director'], scratch = agents?.['video-scratch']
    if (director?.provider && scratch && !scratch.provider) {
      const existing = result.changes.find((change) => change.id === settings.id)
      const value = structuredClone(existing?.value ?? settings.value) as { agents: typeof agents }
      value.agents!['video-scratch'] = { ...scratch, provider: director.provider, model: director.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 19 added Video › H3Studio's agent: it starts on Video › Scratch's model, so the plugin stays ready without another setup step.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 19 && sourceSettings.version >= 19 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const scratch = agents?.['video-scratch'], studio = agents?.['video-h3studio']
    if (scratch?.provider && (!studio || !studio.provider)) {
      const existing = result.changes.find((change) => change.id === settings.id)
      const value = structuredClone(existing?.value ?? settings.value) as { agents: typeof agents }
      value.agents!['video-h3studio'] = { toolsets: { research: false }, ...studio, provider: scratch.provider, model: scratch.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 20 added Video › Scripts' agent: it starts on H3Studio's model (as set by the step above when that was new), so the plugin stays ready without another setup step.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 20 && sourceSettings.version >= 20 && typeof settings.value !== 'string') {
    const existing = result.changes.find((change) => change.id === settings.id)
    const value = structuredClone(existing?.value ?? settings.value) as { agents?: Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> }
    const studio = value.agents?.['video-h3studio'], scripts = value.agents?.['video-scripts']
    if (studio?.provider && (!scripts || !scripts.provider)) {
      value.agents!['video-scripts'] = { toolsets: { research: false }, ...scripts, provider: studio.provider, model: studio.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 28 added 3D › Poses' agent (Bit in a pose): it starts on the 3D agent's model, so the plugin stays ready without another setup step.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 28 && sourceSettings.version >= 28 && typeof settings.value !== 'string') {
    const existing = result.changes.find((change) => change.id === settings.id)
    const value = structuredClone(existing?.value ?? settings.value) as { agents?: Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> }
    const modeling = value.agents?.['modeling'], pose = value.agents?.['modeling-pose']
    if (value.agents && (!pose || (!pose.provider && modeling?.provider))) {
      value.agents['modeling-pose'] = { toolsets: { research: false }, ...pose, provider: modeling?.provider ?? '', model: modeling?.model ?? '' }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 29 added 3D › Human engine's agent (Bit in a human): it starts on the 3D agent's model, so the plugin stays ready without another setup step.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 29 && sourceSettings.version >= 29 && typeof settings.value !== 'string') {
    const existing = result.changes.find((change) => change.id === settings.id)
    const value = structuredClone(existing?.value ?? settings.value) as { agents?: Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> }
    const modeling = value.agents?.['modeling'], human = value.agents?.['modeling-human']
    if (value.agents && (!human || (!human.provider && modeling?.provider))) {
      value.agents['modeling-human'] = { toolsets: { research: false }, ...human, provider: modeling?.provider ?? '', model: modeling?.model ?? '' }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 14 added Image › Edit › Detail's agent: it starts on the model the Bulk edit agent already uses.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 14 && sourceSettings.version >= 14 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const edit = agents?.['image-edit'], detail = agents?.['image-detail']
    if (edit?.provider && detail && !detail.provider) {
      const existing = result.changes.find((change) => change.id === settings.id)
      const value = structuredClone(existing?.value ?? settings.value) as { agents: typeof agents }
      value.agents!['image-detail'] = { ...detail, provider: edit.provider, model: edit.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 17 added Model Studio's Merge agent: it starts on the LoRA Forge agent's model, else the image agent's.
  if (settings && sourceSettings && oldSettings && oldSettings.version < 17 && sourceSettings.version >= 17 && typeof settings.value !== 'string') {
    const agents = settings.value.agents as Record<string, { provider: string; model: string; toolsets: Record<string, boolean> }> | undefined
    const from = agents?.['lora-forge']?.provider ? agents['lora-forge'] : agents?.['image-scratchpad'], merge = agents?.['merge-exp']
    if (from?.provider && (!merge || !merge.provider)) {
      const existing = result.changes.find((change) => change.id === settings.id)
      const value = structuredClone(existing?.value ?? settings.value) as { agents: typeof agents }
      value.agents!['merge-exp'] = { toolsets: { research: false }, ...merge, provider: from.provider, model: from.model }
      if (existing) existing.value = value
      else result.changes.push({ id: settings.id, value })
    }
  }
  // app/settings 15 added the picture judge (`judge`): it starts on the image agent's model unless that provider is set to take no pictures, else off.
  if (settings && sourceSettings && sourceSettings.version >= 15 && typeof settings.value !== 'string' && !Object.hasOwn(settings.value, 'judge')) {
    const agents = settings.value.agents as Record<string, { provider: string; model: string }> | undefined
    const providers = settings.value.providers as Record<string, { images?: string }> | undefined
    const image = agents?.['image-scratchpad']
    const existing = result.changes.find((change) => change.id === settings.id)
    const value = structuredClone(existing?.value ?? settings.value) as Record<string, unknown>
    value.judge = image?.provider && image.model && providers?.[image.provider]?.images !== 'no' ? { provider: image.provider, model: image.model } : null
    if (existing) { existing.value = value as typeof existing.value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/judge'] }
    else result.changes.push({ id: settings.id, value: value as never, resolvedConflictPaths: ['/judge'] })
  }
  // app/policies 38 dropped retired model-flow and runtime-resolution policy keys.
  const policies = current.find((document) => document.id === 'app/policies')
  const sourcePolicies = incoming.find((document) => document.id === 'app/policies')
  if (policies && sourcePolicies && sourcePolicies.version >= 38 && typeof policies.value !== 'string') {
    const value = structuredClone(policies.value) as { models?: Record<string, unknown>; requests?: Record<string, unknown> }
    const retired: [Record<string, unknown> | undefined, string, string[]][] = [[value.models, 'models', ['restartGraceMs']], [value.requests, 'requests', ['providerEndpointCacheMs', 'weightroomResolveMs']]]
    const paths: string[] = []
    for (const [section, name, keys] of retired) for (const key of keys) if (section && Object.hasOwn(section, key)) { delete section[key]; paths.push(`/${name}/${key}`) }
    if (paths.length) result.changes.push({ id: policies.id, value, resolvedConflictPaths: paths })
  }
  // app/plugins 6: Film Studio became part of the Video plugin (its Studio): a workspace that had Film Studio on has Video on.
  const plugins = current.find((document) => document.id === 'app/plugins')
  const sourcePlugins = incoming.find((document) => document.id === 'app/plugins')
  if (plugins && sourcePlugins && sourcePlugins.version >= 6 && typeof plugins.value !== 'string') {
    const entries = (plugins.value as { entries?: Record<string, { enabled: boolean }> }).entries
    if (entries && Object.hasOwn(entries, 'film-studio')) {
      const value = structuredClone(plugins.value) as { entries: Record<string, { enabled: boolean }> }
      if (value.entries['film-studio']!.enabled) value.entries.video = { enabled: true }
      delete value.entries['film-studio']
      result.changes.push({ id: plugins.id, value })
    }
  }
  // app/plugins 7: Image Scratchpad became part of the Image plugin (its Make): a workspace that had the scratchpad on has Image on.
  if (plugins && sourcePlugins && sourcePlugins.version >= 7 && typeof plugins.value !== 'string') {
    const existing = result.changes.find((change) => change.id === plugins.id)
    const entries = ((existing?.value ?? plugins.value) as { entries?: Record<string, { enabled: boolean }> }).entries
    if (entries && Object.hasOwn(entries, 'image-scratchpad')) {
      const value = structuredClone(existing?.value ?? plugins.value) as { entries: Record<string, { enabled: boolean }> }
      if (value.entries['image-scratchpad']!.enabled) value.entries['image-edit'] = { enabled: true }
      delete value.entries['image-scratchpad']
      if (existing) existing.value = value
      else result.changes.push({ id: plugins.id, value })
    }
  }
  // app/policies 43: Film Studio's Bit no longer judges while it drives: the judge loop's clamp and the
  // anchor options it picked from go, and later shots take the take before as a reference video of `film.video.referenceFrames`.
  if (policies && sourcePolicies && sourcePolicies.version >= 43 && typeof policies.value !== 'string') {
    const existing = result.changes.find((change) => change.id === policies.id)
    const value = structuredClone(existing?.value ?? policies.value) as { film?: { judge?: Record<string, unknown>; pictures?: Record<string, unknown>; video?: Record<string, unknown> } }
    const film = value.film
    const paths: string[] = []
    if (film) {
      for (const key of ['takesPerShot', 'pictureTries']) if (film.judge && Object.hasOwn(film.judge, key)) { delete film.judge[key]; paths.push(`/film/judge/${key}`) }
      if (film.pictures && Object.hasOwn(film.pictures, 'anchorOptions')) { delete film.pictures.anchorOptions; paths.push('/film/pictures/anchorOptions') }
      if (!film.video) { film.video = { referenceFrames: 124 }; paths.push('/film/video') }
      // app/policies 44: the Studio's judge is gone, and its settings with it
      if (sourcePolicies.version >= 44 && film.judge) { delete film.judge; paths.push('/film/judge') }
    }
    if (paths.length) {
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), ...paths] }
      else result.changes.push({ id: policies.id, value, resolvedConflictPaths: paths })
    }
  }
  // app/policies 45 added the vision block (src/server/vision/); a saved policies document from before it gets the shipped one.
  if (policies && sourcePolicies && sourcePolicies.version >= 45 && typeof policies.value !== 'string' && typeof sourcePolicies.value !== 'string' && !Object.hasOwn(policies.value, 'vision')) {
    const existing = result.changes.find((change) => change.id === policies.id)
    const value = structuredClone(existing?.value ?? policies.value) as Record<string, unknown>
    value.vision = structuredClone((sourcePolicies.value as Record<string, unknown>).vision)
    if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/vision'] }
    else result.changes.push({ id: policies.id, value, resolvedConflictPaths: ['/vision'] })
  }
  // app/policies 46 added the import and judge blocks (Image › Import, the picture judge); a saved policies document from before it gets the shipped ones.
  if (policies && sourcePolicies && sourcePolicies.version >= 46 && typeof policies.value !== 'string' && typeof sourcePolicies.value !== 'string') {
    const missing = ['import', 'judge'].filter((key) => !Object.hasOwn(policies.value as Record<string, unknown>, key))
    if (missing.length) {
      const existing = result.changes.find((change) => change.id === policies.id)
      const value = structuredClone(existing?.value ?? policies.value) as Record<string, unknown>
      for (const key of missing) value[key] = structuredClone((sourcePolicies.value as Record<string, unknown>)[key])
      const paths = missing.map((key) => `/${key}`)
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), ...paths] }
      else result.changes.push({ id: policies.id, value, resolvedConflictPaths: paths })
    }
  }
  // app/policies 47 added `images.refine` and `images.face` (the bounds of the second pass and of the face pass); a saved policies
  // document from before it gets the shipped ones.
  if (policies && sourcePolicies && sourcePolicies.version >= 47 && typeof policies.value !== 'string' && typeof sourcePolicies.value !== 'string') {
    const images = (policies.value as { images?: Record<string, unknown> }).images
    const shipped = (sourcePolicies.value as { images?: Record<string, unknown> }).images
    const missing = ['refine', 'face'].filter((key) => images && shipped?.[key] !== undefined && !Object.hasOwn(images, key))
    if (missing.length) {
      const existing = result.changes.find((change) => change.id === policies.id)
      const value = structuredClone(existing?.value ?? policies.value) as { images: Record<string, unknown> }
      for (const key of missing) value.images[key] = structuredClone(shipped![key])
      const paths = missing.map((key) => `/images/${key}`)
      if (existing) { existing.value = value as never; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), ...paths] }
      else result.changes.push({ id: policies.id, value: value as never, resolvedConflictPaths: paths })
    }
  }
  // app/policies 48 added `agents.modelPictures` (pictures handed to a model are shrunk to its longest edge); a saved policies document
  // from before it gets the shipped one.
  if (policies && sourcePolicies && sourcePolicies.version >= 48 && typeof policies.value !== 'string' && typeof sourcePolicies.value !== 'string') {
    const agents = (policies.value as { agents?: Record<string, unknown> }).agents
    const shipped = (sourcePolicies.value as { agents?: Record<string, unknown> }).agents?.modelPictures
    if (agents && shipped !== undefined && !Object.hasOwn(agents, 'modelPictures')) {
      const existing = result.changes.find((change) => change.id === policies.id)
      const value = structuredClone(existing?.value ?? policies.value) as { agents: Record<string, unknown> }
      value.agents.modelPictures = structuredClone(shipped)
      if (existing) { existing.value = value as never; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/agents/modelPictures'] }
      else result.changes.push({ id: policies.id, value: value as never, resolvedConflictPaths: ['/agents/modelPictures'] })
    }
  }
  // app/policies 52 added `video.scratch.script` (the Writer's script: its most rows and how often it goes back); a saved policies
  // document from before it gets the shipped one.
  if (policies && sourcePolicies && sourcePolicies.version >= 52 && typeof policies.value !== 'string' && typeof sourcePolicies.value !== 'string') {
    const scratch = (policies.value as { video?: { scratch?: Record<string, unknown> } }).video?.scratch
    const shipped = (sourcePolicies.value as { video?: { scratch?: Record<string, unknown> } }).video?.scratch?.script
    if (scratch && shipped !== undefined && !Object.hasOwn(scratch, 'script')) {
      const existing = result.changes.find((change) => change.id === policies.id)
      const value = structuredClone(existing?.value ?? policies.value) as { video: { scratch: Record<string, unknown> } }
      value.video.scratch.script = structuredClone(shipped)
      if (existing) { existing.value = value as never; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/video/scratch/script'] }
      else result.changes.push({ id: policies.id, value: value as never, resolvedConflictPaths: ['/video/scratch/script'] })
    }
  }
  // app/policies 53 added `video.h3studio` (Video › H3Studio's defaults, upload limits, analysis, tries and waits); a saved policies document
  // from before it gets the shipped one.
  if (policies && sourcePolicies && sourcePolicies.version >= 53 && typeof policies.value !== 'string' && typeof sourcePolicies.value !== 'string') {
    const existing = result.changes.find((change) => change.id === policies.id)
    const value = structuredClone(existing?.value ?? policies.value) as { video?: Record<string, unknown> }
    const shipped = (sourcePolicies.value as { video?: Record<string, unknown> }).video?.h3studio
    if (value.video && shipped !== undefined && !Object.hasOwn(value.video, 'h3studio')) {
      value.video.h3studio = structuredClone(shipped)
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/video/h3studio'] }
      else result.changes.push({ id: policies.id, value, resolvedConflictPaths: ['/video/h3studio'] })
    }
  }
  // app/policies 58: remembered view choices have no count limit; a saved `ui.remembered.entries` goes.
  if (policies && sourcePolicies && sourcePolicies.version >= 58 && typeof policies.value !== 'string') {
    const existing = result.changes.find((change) => change.id === policies.id)
    const value = structuredClone(existing?.value ?? policies.value) as { ui?: { remembered?: Record<string, unknown> } }
    const remembered = value.ui?.remembered
    if (remembered && Object.hasOwn(remembered, 'entries')) {
      delete remembered.entries
      if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/ui/remembered/entries'] }
      else result.changes.push({ id: policies.id, value, resolvedConflictPaths: ['/ui/remembered/entries'] })
    }
  }
  // app/policies 61 dropped `characters` (the old Character Studio engine's gate tolerances and repair budgets; Character Studio
  // refines meshes with Hi3D now): a saved policies document from before 61 loses the section. Only a document stored before 61:
  // app/policies 62 ships a new `characters` section (the Characters plugin's), which this must never touch.
  const oldPolicies = previous.find((document) => document.id === 'app/policies')
  if (policies && sourcePolicies && oldPolicies && oldPolicies.version < 61 && sourcePolicies.version >= 61 && typeof policies.value !== 'string') {
    const existing = result.changes.find((change) => change.id === policies.id)
    const value = structuredClone(existing?.value ?? policies.value) as Record<string, unknown>
    if (Object.hasOwn(value, 'characters')) {
      delete value.characters
      if (existing) { existing.value = value as never; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), '/3d'] }
      else result.changes.push({ id: policies.id, value: value as never, resolvedConflictPaths: ['/3d'] })
    }
  }
  // app/catalog 5 moved the agent documents' contracts into the code that reads the documents.
  // app/catalog 6 added each provider's `modelCatalog` (pi-ai built-in catalog name), the image-input fallback
  // for a model listing that stays silent. `providers` is an atomic array, so a customized catalog needs this
  // migration to add the field without losing the user's own provider edits.
  // Toolsets and agent profiles the update retired (filled while the catalog is migrated; their documents retire after it).
  const retiredToolsets = new Set<string>()
  const retiredProfiles = new Set<string>()
  const catalog = current.find((document) => document.id === 'app/catalog')
  const sourceCatalog = incoming.find((document) => document.id === 'app/catalog')
  if (catalog && sourceCatalog && typeof catalog.value !== 'string') {
    const value = structuredClone(catalog.value) as Record<string, unknown>
    const resolvedConflictPaths: string[] = []
    if (sourceCatalog.version >= 5) {
      const retired = ['agentDocuments', 'presetDocument']
      if (retired.some((key) => Object.hasOwn(value, key))) {
        for (const key of retired) delete value[key]
        resolvedConflictPaths.push(...retired.map((key) => `/${key}`))
      }
    }
    if (sourceCatalog.version >= 6) {
      const modelCatalogs: Record<string, string> = { openai: 'openai', xai: 'xai', openrouter: 'openrouter', deepseek: 'deepseek', cerebras: 'cerebras', meta: 'meta' }
      const providers = value.providers as Record<string, unknown>[] | undefined
      if (Array.isArray(providers) && providers.some((provider) => Object.hasOwn(modelCatalogs, provider.id as string) && !Object.hasOwn(provider, 'modelCatalog'))) {
        value.providers = providers.map((provider) => {
          const name = modelCatalogs[provider.id as string]
          return name && !Object.hasOwn(provider, 'modelCatalog') ? { ...provider, modelCatalog: name } : provider
        })
        resolvedConflictPaths.push('/providers')
      }
    }
    // app/catalog 11 folded image engines into the engine core: `imageEngines` (model/lora/vae) becomes
    // `engines` (roles), each engine tagged `runtime: 'comfyui-image'`.
    if (sourceCatalog.version >= 11 && Array.isArray(value.imageEngines) && !Object.hasOwn(value, 'engines')) {
      const oldEngines = value.imageEngines as Record<string, unknown>[]
      value.engines = oldEngines.map((engine) => {
        const model = engine.model as Record<string, unknown>
        const lora = engine.lora as Record<string, unknown>
        const vae = engine.vae as Record<string, unknown> | undefined
        const roles: Record<string, unknown>[] = [
          { role: 'model', label: model.label, kinds: [model.kind], families: [{ is: engine.preferredFamily ?? engine.id, fit: 'native' }], folder: model.folder, required: model.required },
          { role: 'lora', label: 'LoRA', kinds: [lora.kind], families: [{ is: engine.preferredFamily ?? engine.id, fit: 'native' }], folder: lora.folder },
        ]
        if (vae) roles.push({ role: 'vae', label: 'VAE', kinds: [vae.kind], families: [{ is: engine.preferredFamily ?? engine.id, fit: 'native' }], folder: vae.folder, standardStage: vae.standardStage })
        const { model: _model, lora: _lora, vae: _vae, ...rest } = engine
        return { ...rest, runtime: 'comfyui-image', roles }
      })
      delete value.imageEngines
      resolvedConflictPaths.push('/imageEngines', '/engines')
    }
    // app/catalog 12 narrowed the shipped engines' roles to the families they actually run (no Qwen edit, Kontext or
    // Chroma). Roles are engine facts, so saved shipped engines take them.
    const oldCatalog = previous.find((document) => document.id === 'app/catalog')
    if (oldCatalog && oldCatalog.version < 12 && sourceCatalog.version >= 12 && Array.isArray(value.engines) && typeof sourceCatalog.value !== 'string') {
      const shipped = new Map((sourceCatalog.value.engines as { id: string; roles: unknown }[]).map((engine) => [engine.id, engine.roles]))
      const engines = value.engines as { id: string; roles: unknown }[]
      if (engines.some((engine) => shipped.has(engine.id) && JSON.stringify(engine.roles) !== JSON.stringify(shipped.get(engine.id)))) {
        value.engines = engines.map((engine) => shipped.has(engine.id) ? { ...engine, roles: structuredClone(shipped.get(engine.id)) } : engine)
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 52 made each engine's declaration the one source of its names: `label` (full) and the new `short`. A saved
    // engine without `short` takes both from the shipped engine of its id; one the catalog does not ship is abbreviated by its label.
    if (sourceCatalog.version >= 52 && Array.isArray(value.engines) && typeof sourceCatalog.value !== 'string') {
      const shipped = new Map((sourceCatalog.value.engines as { id: string; label: string; short: string }[]).map((engine) => [engine.id, engine]))
      const engines = value.engines as { id: string; label: string; short?: string }[]
      if (engines.some((engine) => typeof engine.short !== 'string')) {
        value.engines = engines.map((engine) => typeof engine.short === 'string' ? engine
          : { ...engine, label: shipped.get(engine.id)?.label ?? engine.label, short: shipped.get(engine.id)?.short ?? engine.label })
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 105 added Character Studio's face identity (`face-id`, InsightFace antelopev2) to the vision engine's pipeline:
    // a saved vision engine whose pipeline lacks an analyzer its shipped twin has gains it; everything else saved, the pipeline's
    // own analyzers and settings included, stays as it is.
    if (sourceCatalog.version >= 105 && Array.isArray(value.engines) && typeof sourceCatalog.value !== 'string') {
      type Analyzer = { id: string }
      type VisionEngine = { id: string; pipeline?: { analyzers?: Analyzer[] } }
      const shipped = new Map((sourceCatalog.value.engines as VisionEngine[]).filter((engine) => Array.isArray(engine.pipeline?.analyzers)).map((engine) => [engine.id, engine.pipeline!.analyzers!]))
      const missing = (engine: VisionEngine) => (shipped.get(engine.id) ?? []).filter((analyzer) => Array.isArray(engine.pipeline?.analyzers) && !engine.pipeline!.analyzers!.some((own) => own.id === analyzer.id))
      const engines = value.engines as VisionEngine[]
      if (engines.some((engine) => missing(engine).length)) {
        value.engines = engines.map((engine) => {
          const added = missing(engine)
          return added.length ? { ...engine, pipeline: { ...engine.pipeline, analyzers: [...engine.pipeline!.analyzers!, ...structuredClone(added)] } } : engine
        })
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 106: Character Studio refines meshes with Hi3D. The characters toolset's sheet tools (set_spec, set_body,
    // set_controls, set_view_words, run, stop, queue, pick) leave a saved catalog and its description follows the shipped one; it
    // and the character agent no longer take an image engine or a picture setup of their own.
    if (oldCatalog && oldCatalog.version < 106 && sourceCatalog.version >= 106 && typeof sourceCatalog.value !== 'string') {
      const retired = new Set(['set_spec', 'set_body', 'set_controls', 'set_view_words', 'run', 'stop', 'queue', 'pick'])
      const shipped = (sourceCatalog.value.toolsets as { id: string; description: string }[]).find((toolset) => toolset.id === 'characters')
      if (Array.isArray(value.toolsets) && shipped) {
        value.toolsets = (value.toolsets as { id: string; description: string; imageEngine?: boolean; tools: Record<string, boolean> }[]).map((toolset) => {
          if (toolset.id !== 'characters') return toolset
          const { imageEngine: _imageEngine, ...rest } = toolset
          return { ...rest, description: shipped.description, tools: Object.fromEntries(Object.entries(toolset.tools).filter(([name]) => !retired.has(name))) }
        })
        if (!resolvedConflictPaths.includes('/toolsets')) resolvedConflictPaths.push('/toolsets')
      }
      if (Array.isArray(value.agentProfiles)) {
        value.agentProfiles = (value.agentProfiles as { id: string; subjectImageSetup?: boolean }[]).map((profile) => {
          if (profile.id !== 'modeling') return profile
          const { subjectImageSetup: _setup, ...rest } = profile
          return rest
        })
        if (!resolvedConflictPaths.includes('/agentProfiles')) resolvedConflictPaths.push('/agentProfiles')
      }
    }
    // A tool an update adds to a shipped toolset (app/catalog 13: the image agent's pin) reaches saved catalogs as shipped;
    // tools the user turned off stay off, since only missing names are added.
    if (sourceCatalog.version >= 13 && Array.isArray(value.toolsets) && typeof sourceCatalog.value !== 'string') {
      const shipped = new Map((sourceCatalog.value.toolsets as { id: string; tools: Record<string, boolean> }[]).map((toolset) => [toolset.id, toolset.tools]))
      const toolsets = value.toolsets as { id: string; tools: Record<string, boolean> }[]
      const missing = (toolset: { id: string; tools: Record<string, boolean> }) => Object.keys(shipped.get(toolset.id) ?? {}).filter((name) => !Object.hasOwn(toolset.tools, name))
      if (toolsets.some((toolset) => missing(toolset).length)) {
        value.toolsets = toolsets.map((toolset) => {
          const added = missing(toolset)
          return added.length ? { ...toolset, tools: { ...toolset.tools, ...Object.fromEntries(added.map((name) => [name, shipped.get(toolset.id)![name]])) } } : toolset
        })
        resolvedConflictPaths.push('/toolsets')
      }
    }
    // app/catalog 14: the image agent's tool set went flat (generate/edit/look/find/select/use_model/add_base_lora/
    // add_lora_group/set_lora_step/remove_lora/clear_loras/models/loop/learn/stop_task/rate); the old tool names
    // (generate_image, generate_batch, batch_image, regenerate_image, edit_image, find_images, read_image, view_image,
    // judge_image, remember, promote_rule, model_card, list_models, configure_images, pin, select_image, tag_images,
    // update_settings, name_session, start_fresh) are dropped from a saved image-session toolset instead of lingering unused.
    if (oldCatalog && oldCatalog.version < 14 && sourceCatalog.version >= 14 && Array.isArray(value.toolsets) && typeof sourceCatalog.value !== 'string') {
      const retiredTools = new Set([
        'generate_image', 'generate_batch', 'batch_image', 'regenerate_image', 'edit_image', 'find_images', 'read_image',
        'view_image', 'judge_image', 'remember', 'promote_rule', 'model_card', 'list_models', 'configure_images', 'pin',
        'select_image', 'tag_images', 'update_settings', 'name_session', 'start_fresh',
      ])
      const toolsets = value.toolsets as { id: string; tools: Record<string, boolean> }[]
      if (toolsets.some((toolset) => toolset.id === 'image-session' && Object.keys(toolset.tools).some((name) => retiredTools.has(name)))) {
        value.toolsets = toolsets.map((toolset) => toolset.id !== 'image-session' ? toolset
          : { ...toolset, tools: Object.fromEntries(Object.entries(toolset.tools).filter(([name]) => !retiredTools.has(name))) })
        if (!resolvedConflictPaths.includes('/toolsets')) resolvedConflictPaths.push('/toolsets')
      }
    }
    // An agent or toolset an update adds (app/catalog 24: Image Edit's edit agent and its toolset; app/catalog 46: Detail's agent and
    // its toolset) reaches a saved catalog
    // whose list was kept through an earlier conflict: the saved list keeps its own entries and gains the shipped ones it
    // lacks, so a new agent never points at a toolset the saved list does not have. Workflows are engine facts (24 added
    // Qwen-Image's `enhance`), so saved shipped engines take the shipped ones.
    if (typeof sourceCatalog.value !== 'string') {
      for (const key of ['agentProfiles', 'toolsets'] as const) {
        const shipped = sourceCatalog.value[key] as { id: string }[] | undefined
        const saved = value[key] as { id: string }[] | undefined
        if (!Array.isArray(shipped) || !Array.isArray(saved)) continue
        const missing = shipped.filter((entry) => !saved.some((own) => own.id === entry.id))
        if (!missing.length) continue
        value[key] = [...saved, ...structuredClone(missing)]
        if (!resolvedConflictPaths.includes(`/${key}`)) resolvedConflictPaths.push(`/${key}`)
      }
      // An engine an update adds (app/catalog 32: `minimax-h3`, Film Studio's video engine) reaches a saved catalog whose engines
      // list was kept through an earlier conflict, as agents and toolsets do above.
      const savedEngines = value.engines as { id: string }[] | undefined
      const missingEngines = Array.isArray(savedEngines) ? ((sourceCatalog.value.engines as { id: string }[] | undefined) ?? []).filter((engine) => !savedEngines.some((own) => own.id === engine.id)) : []
      if (missingEngines.length) {
        value.engines = [...savedEngines!, ...structuredClone(missingEngines)]
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
      const shippedEngines = new Map((sourceCatalog.value.engines as { id: string; workflows?: unknown }[] | undefined ?? []).map((engine) => [engine.id, engine.workflows]))
      const engines = value.engines as { id: string; workflows?: unknown }[] | undefined
      if (Array.isArray(engines) && engines.some((engine) => shippedEngines.has(engine.id) && JSON.stringify(engine.workflows) !== JSON.stringify(shippedEngines.get(engine.id)))) {
        value.engines = engines.map((engine) => shippedEngines.has(engine.id) ? { ...engine, workflows: structuredClone(shippedEngines.get(engine.id)) } : engine)
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 29: image engines declare `control` (ControlNet). A saved engine without it takes the shipped one.
    if (sourceCatalog.version >= 29 && typeof sourceCatalog.value !== 'string') {
      const shipped = new Map((sourceCatalog.value.engines as { id: string; control?: unknown }[] | undefined ?? []).map((engine) => [engine.id, engine.control]))
      const engines = value.engines as { id: string; control?: unknown }[] | undefined
      if (Array.isArray(engines) && engines.some((engine) => engine.control === undefined && shipped.get(engine.id) !== undefined)) {
        value.engines = engines.map((engine) => engine.control === undefined && shipped.get(engine.id) !== undefined ? { ...engine, control: structuredClone(shipped.get(engine.id)) } : engine)
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 100: image engines declare `layout` (boxes their prompt places: FLUX 3 Image, MOSS-Image), and FLUX 3 Image keeps an
    // edit on its frame (`editing.keepFrameWorkflow`). A saved engine without them takes the shipped ones.
    if (sourceCatalog.version >= 100 && typeof sourceCatalog.value !== 'string') {
      type Declared = { id: string; layout?: unknown; editing?: { mode?: string; keepFrameWorkflow?: string } }
      const shipped = new Map((sourceCatalog.value.engines as Declared[] | undefined ?? []).map((engine) => [engine.id, engine]))
      const engines = value.engines as Declared[] | undefined
      let changed = false
      const next = Array.isArray(engines) ? engines.map((engine) => {
        const own = shipped.get(engine.id)
        if (!own) return engine
        let out = engine
        if (out.layout === undefined && own.layout !== undefined) { out = { ...out, layout: structuredClone(own.layout) }; changed = true }
        if (own.editing?.mode === 'instruction' && own.editing.keepFrameWorkflow && out.editing?.mode === 'instruction' && !out.editing.keepFrameWorkflow) {
          out = { ...out, editing: { ...out.editing, keepFrameWorkflow: own.editing.keepFrameWorkflow } }
          changed = true
        }
        return out
      }) : engines
      if (changed) {
        value.engines = next
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 47: image engines can declare a default second pass (`refine`; SDXL's is on, with the automatic upscaler) and a face pass
    // (`face`; SDXL's is on). A saved engine without them takes the shipped ones; a saved second pass that is the first shipped default
    // (the art upscaler on SDXL) follows the automatic upscaler.
    if (sourceCatalog.version >= 47 && typeof sourceCatalog.value !== 'string') {
      type Declared = { id: string; refine?: { scale?: number; strength?: number; upscaler?: string; steps?: unknown }; face?: unknown }
      const shipped = new Map((sourceCatalog.value.engines as Declared[] | undefined ?? []).map((engine) => [engine.id, engine]))
      const engines = value.engines as Declared[] | undefined
      const firstDefault = (refine: Declared['refine']) => refine?.scale === 1.5 && refine.strength === 0.35 && refine.upscaler === 'art' && refine.steps === null
      const next = (engine: Declared): Declared => {
        const source = shipped.get(engine.id)
        return {
          ...engine,
          ...(engine.refine === undefined && source?.refine !== undefined ? { refine: structuredClone(source.refine) } : {}),
          ...(engine.face === undefined && source?.face !== undefined ? { face: structuredClone(source.face) } : {}),
          ...(firstDefault(engine.refine) && source?.refine?.upscaler === 'auto' ? { refine: { ...engine.refine, upscaler: 'auto' } } : {}),
        }
      }
      if (Array.isArray(engines)) {
        const migrated = engines.map(next)
        if (JSON.stringify(migrated) !== JSON.stringify(engines)) {
          value.engines = migrated
          if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
        }
      }
    }
    // app/catalog 56 added Video › H3Studio: its agent and toolsets arrive with the missing-entries step above, and the video engine declares
    // the render presets it reads (`h3studioPresets`). A saved video engine without them takes the shipped ones; presets it has are the
    // user's and stay.
    if (sourceCatalog.version >= 56 && typeof sourceCatalog.value !== 'string') {
      type Declared = { id: string; h3studioPresets?: unknown }
      const shipped = new Map((sourceCatalog.value.engines as Declared[] | undefined ?? []).map((engine) => [engine.id, engine.h3studioPresets]))
      const engines = value.engines as Declared[] | undefined
      const lacking = (engine: Declared) => engine.h3studioPresets === undefined && shipped.get(engine.id) !== undefined
      if (Array.isArray(engines) && engines.some(lacking)) {
        value.engines = engines.map((engine) => lacking(engine) ? { ...engine, h3studioPresets: structuredClone(shipped.get(engine.id)) } : engine)
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 57: every agent gains the shared `agent-self` toolset (the session engine adds it to every turn; its catalog entry
    // arrives with the missing-entries step above), and Video › H3Studio's agent gains the drive (`h3studio-drive`, Bit making a whole
    // video). A saved `video-h3studio` profile without the drive takes it right after its core toolset.
    if (sourceCatalog.version >= 57 && typeof sourceCatalog.value !== 'string') {
      const profiles = value.agentProfiles as { id: string; required?: string[] }[] | undefined
      const saved = Array.isArray(profiles) ? profiles.find((profile) => profile.id === 'video-h3studio') : undefined
      if (saved?.required && !saved.required.includes('h3studio-drive')) {
        const required = [...saved.required]
        const at = required.indexOf('h3studio-core')
        required.splice(at >= 0 ? at + 1 : 0, 0, 'h3studio-drive')
        value.agentProfiles = profiles!.map((profile) => profile === saved ? { ...profile, required } : profile)
        if (!resolvedConflictPaths.includes('/agentProfiles')) resolvedConflictPaths.push('/agentProfiles')
      }
    }
    // app/catalog 60 (H3Studio's blocking and take presets, the MiniMax H3 licence line, the video engine's turbo mode on the 768p Frames file,
    // the blocking, take and cut-audio tools, Qwen-Image's GGUF format). It runs once, for a saved catalog older than 60. An entry still equal to
    // what 59 shipped (the constants at the top of this file) was not changed by its user and takes the shipped 60 one; the two presets 60 added
    // (blocking, take) join a saved list that lacks them, in shipped order, so a shipped preset the user removed never comes back; what the user
    // changed stays. The tools themselves come through the toolset steps (a retired one leaves, a new one arrives).
    if (oldCatalog && oldCatalog.version < 60 && sourceCatalog.version >= 60 && typeof sourceCatalog.value !== 'string') {
      const shippedEngines = (sourceCatalog.value.engines as Named[] | undefined) ?? []
      const shippedToolsets = (sourceCatalog.value.toolsets as Named[] | undefined) ?? []
      const replaced = (saved: Named[], shipped: Named[], previous: Named[]) => saved.map((entry) => {
        const own = shipped.find((candidate) => candidate.id === entry.id)
        const before = previous.find((candidate) => candidate.id === entry.id)
        return own && before && canonicalSettingsJson(entry) === canonicalSettingsJson(before) ? structuredClone(own) : entry
      })
      const engines = value.engines as Named[] | undefined
      if (Array.isArray(engines)) {
        const next = engines.map((engine) => {
          const own = shippedEngines.find((candidate) => candidate.id === engine.id)
          if (!own) return engine
          if (engine.id === 'minimax-h3') {
            const saved = Array.isArray(engine.h3studioPresets) ? engine.h3studioPresets as Named[] : undefined
            const shipped = Array.isArray(own.h3studioPresets) ? own.h3studioPresets as Named[] : []
            const presets = saved && [...replaced(saved, shipped, H3_PRESETS_59), ...structuredClone(shipped.filter((candidate) => ['blocking', 'take'].includes(candidate.id) && !saved.some((entry) => entry.id === candidate.id)))]
            const modes = Array.isArray(engine.modes) && Array.isArray(own.modes) ? replaced(engine.modes as Named[], own.modes as Named[], [H3_TURBO_MODE_59]) : undefined
            return {
              ...engine,
              ...(engine.license === undefined && own.license !== undefined ? { license: structuredClone(own.license) } : {}),
              ...(presets ? { h3studioPresets: presets } : {}),
              ...(modes ? { modes } : {}),
            }
          }
          if (engine.id === 'qwen-image' && Array.isArray(engine.roles) && Array.isArray(own.roles)) {
            const shippedModel = (own.roles as { role: string }[]).find((role) => role.role === 'model')
            const roles = (engine.roles as { role: string }[]).map((role) => shippedModel && role.role === 'model' && canonicalSettingsJson(role) === canonicalSettingsJson(QWEN_IMAGE_MODEL_ROLE_59) ? structuredClone(shippedModel) : role)
            return { ...engine, roles }
          }
          return engine
        })
        if (JSON.stringify(next) !== JSON.stringify(engines)) {
          value.engines = next
          if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
        }
      }
      const toolsets = value.toolsets as Named[] | undefined
      if (Array.isArray(toolsets)) {
        const next = toolsets.map((toolset) => {
          const own = shippedToolsets.find((candidate) => candidate.id === toolset.id)
          const before = Object.hasOwn(H3_TOOLSET_DESCRIPTIONS_59, toolset.id) ? H3_TOOLSET_DESCRIPTIONS_59[toolset.id] : undefined
          return own && before !== undefined && toolset.description === before ? { ...toolset, description: own.description } : toolset
        })
        if (JSON.stringify(next) !== JSON.stringify(toolsets)) {
          value.toolsets = next
          if (!resolvedConflictPaths.includes('/toolsets')) resolvedConflictPaths.push('/toolsets')
        }
      }
    }
    // app/catalog 61 added the image engines hidream-o1 and ideogram4 and the Bit tools `interpolate` and `upscale_video` on Video › H3Studio's
    // takes toolset. The missing-entries and toolset steps above bring them to a saved catalog as shipped (a tool the user turned off stays
    // off), so no migration runs for this version.
    // app/catalog 150 added the image engine minimax-h3-image; the missing-entries step above brings it as shipped, so no migration runs.
    if (oldCatalog && oldCatalog.version < 154 && sourceCatalog.version >= 154 && typeof sourceCatalog.value !== 'string') {
      type Family = { is?: string; within?: string; fit?: string }
      type Role = { role: string; families?: Family[] }
      const engineId = 'minimax-h3-image', video = 'minimax-h3'
      const shippedRole = ((sourceCatalog.value.engines as { id: string; roles?: Role[] }[] | undefined) ?? []).find((engine) => engine.id === engineId)?.roles?.find((role) => role.role === 'lora')
      const family = shippedRole?.families?.find((item) => item.within === video)
      const lacks = (role: Role) => role.role === 'lora' && Array.isArray(role.families) && !role.families.some((item) => item.within === video || item.is === video)
      const engines = value.engines as { id: string; roles?: Role[] }[] | undefined
      if (family && Array.isArray(engines) && engines.some((engine) => engine.id === engineId && engine.roles?.some(lacks))) {
        value.engines = engines.map((engine) => engine.id !== engineId || !engine.roles ? engine : {
          ...engine,
          roles: engine.roles.map((role) => lacks(role) ? { ...role, families: [...role.families!, structuredClone(family)] } : role),
        })
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
    }
    // app/catalog 38: the video engine converts a checkpoint a run names in place of its mode's (`performance`), and Video › Scratch's
    // agent gains the music toolset (the engine `minimax-music3` and the toolset arrive with the missing-entries step above). A saved
    // H3 engine without `performance` takes the shipped one, and the saved `video-scratch` profile gains the optional toolsets it lacks
    // (placed after the one that precedes them in the shipped profile), once: a toolset the user removed afterwards stays removed.
    if (oldCatalog && oldCatalog.version < 38 && sourceCatalog.version >= 38 && typeof sourceCatalog.value !== 'string') {
      const shippedPerformance = new Map((sourceCatalog.value.engines as { id: string; performance?: unknown }[] | undefined ?? []).map((engine) => [engine.id, engine.performance]))
      const engines = value.engines as { id: string; performance?: unknown }[] | undefined
      if (Array.isArray(engines) && engines.some((engine) => engine.id === 'minimax-h3' && engine.performance === undefined && shippedPerformance.get(engine.id) !== undefined)) {
        value.engines = engines.map((engine) => engine.id === 'minimax-h3' && engine.performance === undefined && shippedPerformance.get(engine.id) !== undefined ? { ...engine, performance: structuredClone(shippedPerformance.get(engine.id)) } : engine)
        if (!resolvedConflictPaths.includes('/engines')) resolvedConflictPaths.push('/engines')
      }
      type Optional = { id: string; on: boolean }
      const shippedProfile = (sourceCatalog.value.agentProfiles as { id: string; optional?: Optional[] }[] | undefined)?.find((profile) => profile.id === 'video-scratch')
      const profiles = value.agentProfiles as { id: string; optional?: Optional[] }[] | undefined
      const savedProfile = Array.isArray(profiles) ? profiles.find((profile) => profile.id === 'video-scratch') : undefined
      if (shippedProfile?.optional && savedProfile?.optional && shippedProfile.optional.some((entry) => !savedProfile.optional!.some((own) => own.id === entry.id))) {
        const optional = [...savedProfile.optional]
        shippedProfile.optional.forEach((entry, index) => {
          if (optional.some((own) => own.id === entry.id)) return
          const before = shippedProfile.optional![index - 1]
          const at = before ? optional.findIndex((own) => own.id === before.id) : -1
          optional.splice(at >= 0 ? at + 1 : optional.length, 0, structuredClone(entry))
        })
        value.agentProfiles = profiles!.map((profile) => profile === savedProfile ? { ...profile, optional } : profile)
        if (!resolvedConflictPaths.includes('/agentProfiles')) resolvedConflictPaths.push('/agentProfiles')
      }
    }
    // A tool an update retires from a shipped toolset (app/catalog 30: film-motion's `set_motion` became `write_shot`) leaves a
    // saved catalog too: its document section is gone, so keeping the name would fail the whole agent-doc set. A saved toolset
    // of a shipped id keeps only the tools the shipped one declares (tools the user turned off stay off), and the Film Studio
    // toolsets, whose words describe the Director's current tools, take the shipped description.
    if (sourceCatalog.version >= 30 && Array.isArray(value.toolsets) && typeof sourceCatalog.value !== 'string') {
      const shipped = new Map((sourceCatalog.value.toolsets as { id: string; description: string; tools: Record<string, boolean> }[]).map((toolset) => [toolset.id, toolset]))
      const toolsets = value.toolsets as { id: string; description: string; tools: Record<string, boolean> }[]
      const stale = (toolset: { id: string; description: string; tools: Record<string, boolean> }) => {
        const own = shipped.get(toolset.id)
        if (!own) return false
        return Object.keys(toolset.tools).some((name) => !Object.hasOwn(own.tools, name)) || (toolset.id.startsWith('film-') && toolset.description !== own.description)
      }
      if (toolsets.some(stale)) {
        value.toolsets = toolsets.map((toolset) => {
          if (!stale(toolset)) return toolset
          const own = shipped.get(toolset.id)!
          return { ...toolset, description: toolset.id.startsWith('film-') ? own.description : toolset.description, tools: Object.fromEntries(Object.entries(toolset.tools).filter(([name]) => Object.hasOwn(own.tools, name))) }
        })
        if (!resolvedConflictPaths.includes('/toolsets')) resolvedConflictPaths.push('/toolsets')
      }
    }
    // A tool an update adds to a shipped toolset (app/catalog 39: film-board's `plan_shot` and `plan_done`, film-keyframes'
    // `make_start` and `make_end`) is missing from a saved catalog, so the agent would never be offered it. A saved toolset of a
    // shipped id gains each tool it lacks with the shipped value; a tool it already names keeps the user's value (false stays).
    if (sourceCatalog.version >= 39 && Array.isArray(value.toolsets) && typeof sourceCatalog.value !== 'string') {
      const shipped = new Map((sourceCatalog.value.toolsets as { id: string; tools: Record<string, boolean> }[]).map((toolset) => [toolset.id, toolset]))
      const toolsets = value.toolsets as { id: string; tools: Record<string, boolean> }[]
      const lacking = (toolset: { id: string; tools: Record<string, boolean> }) => Object.keys(shipped.get(toolset.id)?.tools ?? {}).some((name) => !Object.hasOwn(toolset.tools, name))
      if (toolsets.some(lacking)) {
        value.toolsets = toolsets.map((toolset) => lacking(toolset) ? { ...toolset, tools: { ...shipped.get(toolset.id)!.tools, ...toolset.tools } } : toolset)
        if (!resolvedConflictPaths.includes('/toolsets')) resolvedConflictPaths.push('/toolsets')
      }
    }
    // A toolset an update retires (app/catalog 32: `film-inspect`, the Director's picture judge) leaves a saved catalog: the saved
    // list drops it, saved profiles stop naming it, and its document retires with it (below), so nothing points at a toolset
    // whose tools are gone. Only toolsets the previous shipped catalog had count; the user's own toolsets are never touched.
    if (oldCatalog && typeof oldCatalog.value !== 'string' && typeof sourceCatalog.value !== 'string') {
      const shippedIds = new Set(((sourceCatalog.value.toolsets as { id: string }[] | undefined) ?? []).map((toolset) => toolset.id))
      for (const id of ((oldCatalog.value.toolsets as { id: string }[] | undefined) ?? []).map((toolset) => toolset.id)) if (!shippedIds.has(id)) retiredToolsets.add(id)
      if (retiredToolsets.size) {
        const toolsets = value.toolsets as { id: string }[] | undefined
        if (Array.isArray(toolsets) && toolsets.some((toolset) => retiredToolsets.has(toolset.id))) {
          value.toolsets = toolsets.filter((toolset) => !retiredToolsets.has(toolset.id))
          if (!resolvedConflictPaths.includes('/toolsets')) resolvedConflictPaths.push('/toolsets')
        }
        // a profile's optional toolsets are `{ id, on }` entries (older saved ones may be plain ids)
        type Entry = string | { id: string }
        const entryId = (entry: Entry) => typeof entry === 'string' ? entry : entry.id
        const profiles = value.agentProfiles as { required?: string[]; optional?: Entry[] }[] | undefined
        const named = (profile: { required?: string[]; optional?: Entry[] }) => [...profile.required ?? [], ...(profile.optional ?? []).map(entryId)].some((id) => retiredToolsets.has(id))
        if (Array.isArray(profiles) && profiles.some(named)) {
          value.agentProfiles = profiles.map((profile) => !named(profile) ? profile : {
            ...profile,
            ...profile.required ? { required: profile.required.filter((id) => !retiredToolsets.has(id)) } : {},
            ...profile.optional ? { optional: profile.optional.filter((entry) => !retiredToolsets.has(entryId(entry))) } : {},
          })
          if (!resolvedConflictPaths.includes('/agentProfiles')) resolvedConflictPaths.push('/agentProfiles')
        }
      }
    }
    // An agent profile an update retires (app/catalog 41: `film-shot`, the Studio's per-shot agent) leaves a saved catalog the
    // same way: the saved list drops it and its document retires (below). Only profiles the previous shipped catalog had count.
    if (oldCatalog && typeof oldCatalog.value !== 'string' && typeof sourceCatalog.value !== 'string') {
      const shippedIds = new Set(((sourceCatalog.value.agentProfiles as { id: string }[] | undefined) ?? []).map((profile) => profile.id))
      for (const id of ((oldCatalog.value.agentProfiles as { id: string }[] | undefined) ?? []).map((profile) => profile.id)) if (!shippedIds.has(id)) retiredProfiles.add(id)
      const profiles = value.agentProfiles as { id: string }[] | undefined
      if (retiredProfiles.size && Array.isArray(profiles) && profiles.some((profile) => retiredProfiles.has(profile.id))) {
        value.agentProfiles = profiles.filter((profile) => !retiredProfiles.has(profile.id))
        if (!resolvedConflictPaths.includes('/agentProfiles')) resolvedConflictPaths.push('/agentProfiles')
      }
    }
    if (resolvedConflictPaths.length) result.changes.push({ id: catalog.id, value, resolvedConflictPaths })
  }
  // A retired profile's saved document retires too.
  for (const id of retiredProfiles) {
    const doc = `agents/profiles/${id}`
    if (current.some((document) => document.id === doc) && !incoming.some((document) => document.id === doc)) result.retire.push(doc)
  }
  // A retired toolset's saved document retires too (its section contract is gone with it).
  for (const id of retiredToolsets) {
    const doc = `agents/toolsets/${id}`
    if (current.some((document) => document.id === doc) && !incoming.some((document) => document.id === doc)) result.retire.push(doc)
  }
  // app/catalog 42: Scratch's model scout words (`toolsets/video-scout`, never a catalog toolset of their own) retire with the scout.
  if (current.some((document) => document.id === 'agents/toolsets/video-scout') && !incoming.some((document) => document.id === 'agents/toolsets/video-scout') && !result.retire.includes('agents/toolsets/video-scout')) {
    result.retire.push('agents/toolsets/video-scout')
  }
  // app/catalog 100: Character Studio no longer judges its takes, so its view judge's words (`judges/character-view`) retire.
  if (current.some((document) => document.id === 'agents/judges/character-view') && !incoming.some((document) => document.id === 'agents/judges/character-view') && !result.retire.includes('agents/judges/character-view')) {
    result.retire.push('agents/judges/character-view')
  }
  // workspace/creation 3 moved sizes to Weightroom per model: a global-customized document loses its old imageSession width and height.
  const creation = current.find((document) => document.id === 'workspace/creation')
  const sourceCreation = incoming.find((document) => document.id === 'workspace/creation')
  if (creation && sourceCreation && sourceCreation.version >= 3 && typeof creation.value !== 'string') {
    const value = structuredClone(creation.value) as { imageSession?: { settings?: Record<string, unknown> } }
    const imageSettings = value.imageSession?.settings
    if (imageSettings && (Object.hasOwn(imageSettings, 'width') || Object.hasOwn(imageSettings, 'height'))) {
      delete imageSettings.width; delete imageSettings.height
      result.changes.push({ id: creation.id, value, resolvedConflictPaths: ['/imageSession/settings/width', '/imageSession/settings/height'] })
    }
  }
  // app/ui 3 retired the per-feature left panels: their open state, grouping and pane layout go.
  const ui = current.find((document) => document.id === 'app/ui')
  const sourceUi = incoming.find((document) => document.id === 'app/ui')
  if (ui && sourceUi && sourceUi.version >= 3 && typeof ui.value !== 'string') {
    const retired = ['sectionsOpen', 'sectionGroups', 'paneLayout']
    const value = structuredClone(ui.value)
    if (retired.some((key) => Object.hasOwn(value, key))) {
      for (const key of retired) delete value[key]
      result.changes.push({ id: ui.id, value, resolvedConflictPaths: retired.map((key) => `/${key}`) })
    }
  }
  // workspace/settings 6 adds the picture defaults (`pictures`: every engine, then each image engine's own): a saved document gets them empty.
  const workspaceSettings = current.find((document) => document.id === 'workspace/settings')
  const sourceWorkspaceSettings = incoming.find((document) => document.id === 'workspace/settings')
  if (workspaceSettings && sourceWorkspaceSettings && sourceWorkspaceSettings.version >= 6 && typeof workspaceSettings.value !== 'string') {
    const existing = result.changes.find((change) => change.id === workspaceSettings.id)
    const value = structuredClone(existing?.value ?? workspaceSettings.value) as Record<string, unknown>
    if (!Object.hasOwn(value, 'pictures')) {
      value.pictures = { all: {}, engines: {} }
      if (existing) existing.value = value
      else result.changes.push({ id: workspaceSettings.id, value })
    }
  }
  // Hero Designer is gone (app/plugins 8, app/catalog 52, app/settings 18, app/policies 51, workspace/creation 4, workspace/settings 5):
  // its switch, agent, toolsets, prompt sections, policies, creation defaults and image setup leave the saved documents, and its
  // agent documents retire.
  type Bag = Record<string, unknown>
  const drop = (id: string, version: number, change: (value: Bag) => string[]) => {
    const document = current.find((item) => item.id === id), source = incoming.find((item) => item.id === id)
    if (!document || !source || source.version < version || typeof document.value === 'string') return
    const existing = result.changes.find((item) => item.id === id)
    const value = structuredClone(existing?.value ?? document.value) as Bag
    const paths = change(value)
    if (!paths.length) return
    if (existing) { existing.value = value; existing.resolvedConflictPaths = [...(existing.resolvedConflictPaths ?? []), ...paths] }
    else result.changes.push({ id, value, resolvedConflictPaths: paths })
  }
  /** Deletes `key` from `object` when it has it; answers the paths removed under `at`. */
  const remove = (object: unknown, at: string, ...keys: string[]) => {
    const bag = object as Bag | undefined
    const found = keys.filter((key) => bag && Object.hasOwn(bag, key))
    for (const key of found) delete bag![key]
    return found.map((key) => `${at}/${key}`)
  }
  drop('app/plugins', 8, (value) => remove(value.entries, '/entries', 'hero-designer'))
  drop('app/settings', 18, (value) => remove(value.agents, '/agents', 'hero-designer'))
  drop('workspace/settings', 5, (value) => remove(value.agents, '/agents', 'hero-designer'))
  drop('workspace/creation', 4, (value) => remove(value, '', 'hero'))
  drop('app/policies', 51, (value) => [
    ...remove(value.validation, '/validation', 'heroNameChars', 'heroDescriptionChars'), ...remove(value.history, '/history', 'heroSteps'),
    ...remove(value.storage, '/storage', 'heroBytes', 'heroImageBytes'), ...remove(value.ui, '/ui', 'heroAutosaveMs', 'heroHistoryItems'),
  ])
  drop('app/catalog', 52, (value) => {
    const paths = remove(value, '', 'heroPrompt')
    const profiles = (value.agentProfiles ?? []) as { id: string }[], toolsets = (value.toolsets ?? []) as { id: string }[]
    if (profiles.some((profile) => profile.id === 'hero-designer')) { value.agentProfiles = profiles.filter((profile) => profile.id !== 'hero-designer'); paths.push('/agentProfiles') }
    if (toolsets.some((toolset) => ['hero-design', 'scratch-library'].includes(toolset.id))) { value.toolsets = toolsets.filter((toolset) => !['hero-design', 'scratch-library'].includes(toolset.id)); paths.push('/toolsets') }
    return paths
  })
  for (const id of ['agents/profiles/hero-designer', 'agents/toolsets/hero-design', 'agents/toolsets/scratch-library']) {
    if (current.some((document) => document.id === id) && !incoming.some((document) => document.id === id) && !result.retire.includes(id)) result.retire.push(id)
  }
  // Character Studio became 3D Modeling (app/plugins 10, app/settings 25, app/catalog 107): its switch and agent settings move to
  // `modeling`, its profile and toolset are renamed, and its old agent documents retire.
  const rename = (bag: unknown, from: string, to: string) => {
    const object = bag as Bag | undefined
    if (!object || !Object.hasOwn(object, from)) return false
    if (!Object.hasOwn(object, to)) object[to] = object[from]
    delete object[from]
    return true
  }
  drop('app/plugins', 10, (value) => rename(value.entries, 'character-studio', 'modeling') ? ['/entries'] : [])
  drop('app/settings', 25, (value) => rename(value.agents, 'character-studio', 'modeling') ? ['/agents'] : [])
  // only a catalog stored before 107: Characters' own `characters` toolset (app/catalog 151) is never the old one
  const catalogBefore107 = (previous.find((item) => item.id === 'app/catalog')?.version ?? Infinity) < 107
  drop('app/catalog', 107, (value) => {
    const paths: string[] = []
    if (!catalogBefore107) return paths
    for (const profile of (value.agentProfiles ?? []) as Bag[]) {
      if (profile.id !== 'character-studio') continue
      Object.assign(profile, { id: 'modeling', name: 'Bit (3D)', subject: 'model', required: ['modeling'] })
      paths.push('/agentProfiles')
    }
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'characters') continue
      const tools = { ...(toolset.tools as Record<string, boolean>) }
      if (Object.hasOwn(tools, 'character')) { tools.model = tools.character; delete tools.character }
      Object.assign(toolset, { id: 'modeling', label: '3D modeling', subjects: ['model'], tools })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D Modeling is sessions of pictures and models (app/catalog 108): Bit sets its pictures up per session and its toolset uses the image engine;
  // the tools of the one-model toolset are replaced by the session's.
  drop('app/catalog', 108, (value) => {
    const paths: string[] = []
    for (const profile of (value.agentProfiles ?? []) as Bag[]) {
      if (profile.id !== 'modeling' || profile.subjectImageSetup === true) continue
      profile.subjectImageSetup = true
      paths.push('/agentProfiles')
    }
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling') continue
      const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling')
      if (!shipped) continue
      Object.assign(toolset, { description: shipped.description, imageEngine: true, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D Modeling sessions hold items with recipes (app/catalog 109): the toolset's tools are the items' (add_item, open_item, describe, draw, set_reference...).
  drop('app/catalog', 109, (value) => {
    const paths: string[] = []
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling')
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling' || !shipped) continue
      Object.assign(toolset, { description: shipped.description, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D Modeling 2-phase Qwen 2.1 spherical turnaround + Pixal3D 1536 toolset (app/catalog 114): syncs the modeling toolset's tools and retires agents/modeling/brief.
  drop('app/catalog', 114, (value) => {
    const paths: string[] = []
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling')
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling' || !shipped) continue
      Object.assign(toolset, { description: shipped.description, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D Humans (app/catalog 115): the modeling toolset's item and mesh tools give way to the human, clip and stage tools.
  drop('app/catalog', 115, (value) => {
    const paths: string[] = []
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling')
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling' || !shipped) continue
      if (JSON.stringify(Object.keys((toolset.tools ?? {}) as Bag).sort()) === JSON.stringify(Object.keys(shipped.tools as Bag).sort()) && toolset.description === shipped.description) continue
      Object.assign(toolset, { description: shipped.description, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D Humans grown from the body plan (app/catalog 116): the clip tools leave, the dials, measurement, flexibility, pose and
  // compare tools arrive, and the description follows the shipped one.
  drop('app/catalog', 116, (value) => {
    const paths: string[] = []
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling')
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling' || !shipped) continue
      if (JSON.stringify(Object.keys((toolset.tools ?? {}) as Bag).sort()) === JSON.stringify(Object.keys(shipped.tools as Bag).sort()) && toolset.description === shipped.description) continue
      Object.assign(toolset, { description: shipped.description, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D Humans draw their views over the grown body's clay in the Views stage (app/catalog 117): `make_views` leaves the
  // modeling toolset and the description follows the shipped one.
  drop('app/catalog', 117, (value) => {
    const paths: string[] = []
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling')
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling' || !shipped) continue
      if (JSON.stringify(Object.keys((toolset.tools ?? {}) as Bag).sort()) === JSON.stringify(Object.keys(shipped.tools as Bag).sort()) && toolset.description === shipped.description) continue
      Object.assign(toolset, { description: shipped.description, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D Humans draw no pictures (app/catalog 118): the modeling toolset gives up the image engine and the picture tools for the
  // look tool, and Bit no longer keeps a picture setup per session.
  drop('app/catalog', 118, (value) => {
    const paths: string[] = []
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling')
    for (const profile of (value.agentProfiles ?? []) as Bag[]) {
      if (profile.id !== 'modeling' || !Object.hasOwn(profile, 'subjectImageSetup')) continue
      delete profile.subjectImageSetup
      paths.push('/agentProfiles')
    }
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling' || !shipped) continue
      delete toolset.imageEngine
      Object.assign(toolset, { description: shipped.description, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D › Poses (app/catalog 123): Bit in a pose has its own profile and toolset; a saved catalog without them (its toolsets are an
  // atomic array the user may have changed) takes the shipped ones.
  drop('app/catalog', 123, (value) => {
    const paths: string[] = []
    const shipped = (incoming.find((item) => item.id === 'app/catalog')?.value ?? {}) as { agentProfiles?: Bag[]; toolsets?: Bag[] }
    const profile = shipped.agentProfiles?.find((item) => item.id === 'modeling-pose'), toolset = shipped.toolsets?.find((item) => item.id === 'modeling-pose')
    const profiles = (value.agentProfiles ?? []) as Bag[], toolsets = (value.toolsets ?? []) as Bag[]
    if (profile && !profiles.some((item) => item.id === 'modeling-pose')) { value.agentProfiles = [...profiles, structuredClone(profile)]; paths.push('/agentProfiles') }
    if (toolset && !toolsets.some((item) => item.id === 'modeling-pose')) { value.toolsets = [...toolsets, structuredClone(toolset)]; paths.push('/toolsets') }
    return paths
  })
  // 3D › Poses measure the body first (app/catalog 124): Bit's pose toolset gains `body` and `control` and its description follows the shipped one.
  drop('app/catalog', 124, (value) => {
    const paths: string[] = []
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value as { toolsets?: Bag[] } | undefined)?.toolsets ?? []).find((item) => item.id === 'modeling-pose')
    for (const toolset of (value.toolsets ?? []) as Bag[]) {
      if (toolset.id !== 'modeling-pose' || !shipped) continue
      if (JSON.stringify(Object.keys((toolset.tools ?? {}) as Bag).sort()) === JSON.stringify(Object.keys(shipped.tools as Bag).sort()) && toolset.description === shipped.description) continue
      Object.assign(toolset, { description: shipped.description, tools: structuredClone(shipped.tools) })
      paths.push('/toolsets')
    }
    return paths
  })
  // 3D › Human engine (app/catalog 125): Bit in a human has its own profile and toolset; a saved catalog without them takes the shipped ones.
  drop('app/catalog', 125, (value) => {
    const paths: string[] = []
    const shipped = (incoming.find((item) => item.id === 'app/catalog')?.value ?? {}) as { agentProfiles?: Bag[]; toolsets?: Bag[] }
    const profile = shipped.agentProfiles?.find((item) => item.id === 'modeling-human'), toolset = shipped.toolsets?.find((item) => item.id === 'modeling-human')
    const profiles = (value.agentProfiles ?? []) as Bag[], toolsets = (value.toolsets ?? []) as Bag[]
    if (profile && !profiles.some((item) => item.id === 'modeling-human')) { value.agentProfiles = [...profiles, structuredClone(profile)]; paths.push('/agentProfiles') }
    if (toolset && !toolsets.some((item) => item.id === 'modeling-human')) { value.toolsets = [...toolsets, structuredClone(toolset)]; paths.push('/toolsets') }
    return paths
  })
  // 3D › Human engine (app/catalog 126): Bit in a human renders the skin; a saved catalog takes the toolset's new tool.
  drop('app/catalog', 126, (value) => {
    const shipped = ((incoming.find((item) => item.id === 'app/catalog')?.value ?? {}) as { toolsets?: Bag[] }).toolsets?.find((item) => item.id === 'modeling-human')
    const toolset = ((value.toolsets ?? []) as Bag[]).find((item) => item.id === 'modeling-human')
    if (!shipped || !toolset) return []
    toolset.tools = { ...(toolset.tools as Bag), render: true }
    return ['/toolsets']
  })
  // Humans (app/catalog 130): Bit iterates the mesh: make_mesh takes settings, and attempts, look_mesh and use_mesh are new.
  drop('app/catalog', 130, (value) => {
    const shipped = (incoming.find((item) => item.id === 'app/catalog')?.value ?? {}) as { toolsets?: Bag[] }
    const shippedTools = shipped.toolsets?.find((item) => item.id === 'modeling-pose')
    const tools = ((value.toolsets ?? []) as Bag[]).find((item) => item.id === 'modeling-pose')
    if (!shippedTools || !tools) return []
    tools.tools = structuredClone(shippedTools.tools)
    return ['/toolsets']
  })
  for (const id of ['agents/profiles/character-studio', 'agents/toolsets/characters', 'agents/modeling/brief']) {
    if (current.some((document) => document.id === id) && !incoming.some((document) => document.id === id) && !result.retire.includes(id)) result.retire.push(id)
  }
  // Video › Studio (the film Director) and Video › H3Studio are gone (app/catalog 81, app/settings 21, app/policies 54): their agents,
  // toolsets and policies leave the saved documents, the H3 engine's `h3studioPresets` are `h3Presets` (Video › Scripts reads them), the
  // upload limits and clip analysis settings Scripts kept move to `video.scripts`, and the agent documents retire.
  const filmToolsets = ['film-board', 'film-keyframes', 'film-motion', 'film-assemble', ...['core', 'drive', 'story', 'bible', 'make', 'compose', 'shots', 'takes', 'stitch', 'engine', 'writer', 'editor'].map((name) => `h3studio-${name}`)]
  const filmProfiles = ['film-director', 'video-h3studio']
  drop('app/catalog', 81, (value) => {
    const paths: string[] = []
    for (const engine of (value.engines ?? []) as { id: string; h3studioPresets?: unknown; h3Presets?: unknown }[]) {
      if (engine.id !== 'minimax-h3' || !Object.hasOwn(engine, 'h3studioPresets')) continue
      if (!Object.hasOwn(engine, 'h3Presets')) engine.h3Presets = engine.h3studioPresets
      delete engine.h3studioPresets
      paths.push('/engines')
    }
    const profiles = (value.agentProfiles ?? []) as { id: string }[], toolsets = (value.toolsets ?? []) as { id: string }[]
    if (profiles.some((profile) => filmProfiles.includes(profile.id))) { value.agentProfiles = profiles.filter((profile) => !filmProfiles.includes(profile.id)); paths.push('/agentProfiles') }
    if (toolsets.some((toolset) => filmToolsets.includes(toolset.id))) { value.toolsets = toolsets.filter((toolset) => !filmToolsets.includes(toolset.id)); paths.push('/toolsets') }
    return paths
  })
  drop('app/settings', 21, (value) => remove(value.agents, '/agents', ...filmProfiles))
  drop('workspace/settings', 6, (value) => remove(value.agents, '/agents', ...filmProfiles))
  drop('app/policies', 54, (value) => {
    const paths = remove(value, '', 'film')
    const video = value.video as Bag | undefined
    if (video) {
      paths.push(...remove(video, '/video', 'h3studio'))
      const shipped = (incoming.find((item) => item.id === 'app/policies')?.value as { video?: Bag } | undefined)?.video?.scripts
      if (shipped !== undefined && !Object.hasOwn(video, 'scripts')) { video.scripts = structuredClone(shipped); paths.push('/video/scripts') }
    }
    return paths
  })
  for (const id of [...filmProfiles.map((name) => `agents/profiles/${name}`), ...filmToolsets.map((name) => `agents/toolsets/${name}`)]) {
    if (current.some((document) => document.id === id) && !incoming.some((document) => document.id === id) && !result.retire.includes(id)) result.retire.push(id)
  }

  // 3D Humans is removed: the plugin, its agent profiles and toolsets, the anatomy connection and its required service leave saved settings.
  drop('app/plugins', 11, (value) => { const entries = value.entries as Record<string, unknown> | undefined; return entries && Object.hasOwn(entries, 'modeling') ? (delete entries.modeling, ['/entries']) : [] })
  drop('app/settings', 30, (value) => { const agents = value.agents as Record<string, unknown> | undefined; if (!agents) return []; let changed = false; for (const id of ['modeling', 'modeling-pose', 'modeling-human']) if (Object.hasOwn(agents, id)) { delete agents[id]; changed = true } return changed ? ['/agents'] : [] })
  drop('app/catalog', 131, (value) => {
    const is3d = (id: string) => id === 'modeling' || id.startsWith('modeling-')
    const paths: string[] = []
    const profiles = (value.agentProfiles ?? []) as Named[]
    const toolsets = (value.toolsets ?? []) as Named[]
    if (profiles.some((item) => is3d(item.id))) { value.agentProfiles = profiles.filter((item) => !is3d(item.id)); paths.push('/agentProfiles') }
    if (toolsets.some((item) => is3d(item.id))) { value.toolsets = toolsets.filter((item) => !is3d(item.id)); paths.push('/toolsets') }
    return paths
  })
  drop('app/services', 17, (value) => { const connections = value.connections as Record<string, unknown> | undefined; if (!connections || !Object.hasOwn(connections, 'anatomy')) return []; delete connections.anatomy; return ['/connections/anatomy'] })
  drop('app/startup', 8, (value) => { const list = value.requiredServices as string[] | undefined; if (!Array.isArray(list) || !list.includes('anatomy')) return []; value.requiredServices = list.filter((id) => id !== 'anatomy'); return ['/requiredServices'] })
  // The Blender set renderer is removed (app/services 18, app/startup 9): its connection and its required service leave saved settings.
  drop('app/services', 18, (value) => remove(value.connections, '/connections', 'blender'))
  drop('app/startup', 9, (value) => { const list = value.requiredServices as string[] | undefined; if (!Array.isArray(list) || !list.includes('blender')) return []; value.requiredServices = list.filter((id) => id !== 'blender'); return ['/requiredServices'] })
  // The vision service's body-part and hand-side analyzers are removed (app/catalog 132): a saved pipeline loses them.
  drop('app/catalog', 132, (value) => {
    let changed = false
    for (const engine of (value.engines ?? []) as { pipeline?: { analyzers?: { kind?: string }[] } }[]) {
      const analyzers = engine.pipeline?.analyzers
      if (!analyzers?.some((item) => item.kind === 'parts' || item.kind === 'hands')) continue
      engine.pipeline!.analyzers = analyzers.filter((item) => item.kind !== 'parts' && item.kind !== 'hands')
      changed = true
    }
    return changed ? ['/engines'] : []
  })
  // The engines' edit helpers and the vision service's on-request analyzers and face identity are removed (app/catalog 133): saved
  // engines lose them.
  drop('app/catalog', 133, (value) => {
    const gone = new Set(['rtmw', 'dino', 'superanimal', 'face-id'])
    let changed = false
    for (const engine of (value.engines ?? []) as (Bag & { pipeline?: { analyzers?: { kind?: string }[] } })[]) {
      if (Object.hasOwn(engine, 'helpers')) { delete engine.helpers; changed = true }
      const analyzers = engine.pipeline?.analyzers
      if (!analyzers?.some((item) => gone.has(item.kind ?? ''))) continue
      engine.pipeline!.analyzers = analyzers.filter((item) => !gone.has(item.kind ?? ''))
      changed = true
    }
    return changed ? ['/engines'] : []
  })
  // 3D People's Bit starts on Video › Scratch's model (app/settings 32), so the plugin is ready without a setup step.
  drop('app/settings', 32, (value) => {
    const agents = value.agents as Record<string, { provider?: string; model?: string }> | undefined
    const scratch = agents?.['video-scratch'], people = agents?.people
    if (!scratch?.provider || !people || people.provider) return []
    agents!.people = { ...people, provider: scratch.provider, model: scratch.model }
    return ['/agents/people']
  })

  // 3D Humans is back (app/plugins 13, app/services 19, app/startup 10, app/settings 35, app/catalog 149): a saved install gets the plugin, the
  // anatomy connection and required service, Bit's three agents and their profiles and toolsets again. These run after the removals above
  // (which stay as history); when the removal and the return cancel out, the document is unchanged and no change is written.
  const shipped = (id: string) => incoming.find((item) => item.id === id)?.value as Bag | undefined
  // only while the shipped plugins still install 3D Humans (app/plugins 15 retired it for Characters)
  const shippedPlugins = (shipped('app/plugins')?.entries ?? {}) as Record<string, unknown>
  drop('app/plugins', 13, (value) => {
    const entries = value.entries as Record<string, unknown> | undefined
    if (!entries || Object.hasOwn(entries, 'modeling') || !Object.hasOwn(shippedPlugins, 'modeling')) return []
    entries.modeling = { enabled: true }
    return ['/entries/modeling']
  })
  drop('app/services', 19, (value) => {
    const connections = value.connections as Record<string, unknown> | undefined
    const own = (shipped('app/services')?.connections as Record<string, unknown> | undefined)?.anatomy
    if (!connections || Object.hasOwn(connections, 'anatomy') || !own) return []
    connections.anatomy = structuredClone(own)
    return ['/connections/anatomy']
  })
  drop('app/startup', 10, (value) => {
    const list = value.requiredServices as string[] | undefined
    if (!Array.isArray(list) || list.includes('anatomy')) return []
    value.requiredServices = [...list, 'anatomy']
    return ['/requiredServices']
  })
  drop('app/settings', 35, (value) => {
    const agents = value.agents as Record<string, unknown> | undefined
    const own = shipped('app/settings')?.agents as Record<string, unknown> | undefined
    if (!agents || !own) return []
    const missing = ['modeling', 'modeling-pose', 'modeling-human'].filter((id) => !Object.hasOwn(agents, id) && Object.hasOwn(own, id))
    for (const id of missing) agents[id] = structuredClone(own[id])
    return missing.map((id) => `/agents/${id}`)
  })
  // Bit in 3D Humans starts on Video › Scratch's model, as 3D People's Bit does, so the plugin is ready without a setup step.
  drop('app/settings', 35, (value) => {
    const agents = value.agents as Record<string, { provider?: string; model?: string }> | undefined
    const scratch = agents?.['video-scratch']
    if (!agents || !scratch?.provider) return []
    const paths: string[] = []
    for (const id of ['modeling', 'modeling-pose', 'modeling-human']) {
      const own = agents[id]
      if (!own || own.provider) continue
      agents[id] = { ...own, provider: scratch.provider, model: scratch.model }
      paths.push(`/agents/${id}`)
    }
    return paths
  })
  drop('app/catalog', 149, (value) => {
    const catalog = shipped('app/catalog')
    const paths: string[] = []
    for (const key of ['agentProfiles', 'toolsets'] as const) {
      const have = (value[key] ?? []) as Named[]
      const missing = ((catalog?.[key] ?? []) as Named[]).filter((item) => (item.id === 'modeling' || item.id.startsWith('modeling-')) && !have.some((other) => other.id === item.id))
      if (!missing.length) continue
      value[key] = [...have, ...structuredClone(missing)]
      paths.push(`/${key}`)
    }
    return paths
  })
  // Drop the changes that only took a modeling part out and put it back.
  for (const id of ['app/plugins', 'app/services', 'app/startup', 'app/settings', 'app/catalog']) {
    const index = result.changes.findIndex((change) => change.id === id)
    const saved = current.find((item) => item.id === id)
    if (index >= 0 && saved && canonicalSettingsJson(result.changes[index].value) === canonicalSettingsJson(saved.value)) result.changes.splice(index, 1)
  }
  // Characters is installed (app/plugins 14): a saved install gets it, turned on.
  drop('app/plugins', 14, (value) => {
    const entries = value.entries as Record<string, unknown> | undefined
    if (!entries || Object.hasOwn(entries, 'characters')) return []
    entries.characters = { enabled: true }
    return ['/entries/characters']
  })
  // Characters replaces 3D People and 3D Humans (app/plugins 15, app/settings 36, app/catalog 151, app/policies 62): their switches,
  // agents, profiles and toolsets leave saved settings and their agent documents retire; Bit in Characters arrives with his profile,
  // toolset and agent (on the model the People agent had, else the 3D Humans one, so the plugin is ready without a setup step) and
  // the bound of his `wait`. Workspace files under `people/` and `modeling/` stay on disk, no longer shown.
  const retiredAgents = ['people', 'people-motion', 'modeling', 'modeling-pose', 'modeling-human']
  drop('app/plugins', 15, (value) => remove(value.entries, '/entries', 'people', 'modeling'))
  drop('app/settings', 36, (value) => {
    const agents = value.agents as Record<string, { provider?: string; model?: string }> | undefined
    if (!agents) return []
    // the agents as saved before this update (a step above may have taken the 3D Humans ones out already)
    const before = ((previous.find((item) => item.id === 'app/settings') ?? current.find((item) => item.id === 'app/settings'))?.value as { agents?: typeof agents } | undefined)?.agents ?? {}
    const from = [agents.people, before.people, agents.modeling, before.modeling].find((agent) => agent?.provider)
    const paths = remove(agents, '/agents', ...retiredAgents)
    const own = (shipped('app/settings')?.agents as Record<string, { provider?: string; model?: string }> | undefined)?.characters
    if (own && !Object.hasOwn(agents, 'characters')) {
      agents.characters = { ...structuredClone(own), ...from?.provider ? { provider: from.provider, model: from.model ?? '' } : {} }
      paths.push('/agents/characters')
    } else if (agents.characters && !agents.characters.provider && from?.provider) {
      agents.characters = { ...agents.characters, provider: from.provider, model: from.model ?? '' }
      paths.push('/agents/characters')
    }
    return paths
  })
  drop('app/catalog', 151, (value) => {
    const catalog = shipped('app/catalog')
    const paths: string[] = []
    for (const key of ['agentProfiles', 'toolsets'] as const) {
      let list = (value[key] ?? []) as Named[]
      const kept = list.filter((item) => !retiredAgents.includes(item.id))
      let changed = kept.length !== list.length
      list = kept
      const own = ((catalog?.[key] ?? []) as Named[]).find((item) => item.id === 'characters')
      if (own && !list.some((item) => item.id === 'characters')) { list = [...list, structuredClone(own)]; changed = true }
      if (changed) { value[key] = list; paths.push(`/${key}`) }
    }
    return paths
  })
  drop('app/policies', 62, (value) => {
    const own = shipped('app/policies')?.characters
    if (own === undefined || Object.hasOwn(value, 'characters')) return []
    value.characters = structuredClone(own)
    return ['/characters']
  })
  // One Bit for the whole of Characters (app/catalog 153, app/settings 38): the Characters page's own agent, `characters-home`, is gone and
  // Bit (`characters`) has the library as his subject, every tool and one conversation, the home chat's. In a saved catalog, `characters-home`
  // leaves the profiles and toolsets and the old `characters` profile and toolset (subject `character`) become the shipped ones; the agent
  // `characters-home` leaves the saved settings, and its model goes to `characters` when Bit had none. Its agent documents retire, and
  // the old per-character chats stay in the characters' folders, no longer read.
  drop('app/catalog', 153, (value) => {
    const catalog = shipped('app/catalog')
    const paths: string[] = []
    for (const key of ['agentProfiles', 'toolsets'] as const) {
      let list = (value[key] ?? []) as Named[]
      let changed = false
      if (list.some((item) => item.id === 'characters-home')) { list = list.filter((item) => item.id !== 'characters-home'); changed = true }
      const own = ((catalog?.[key] ?? []) as Named[]).find((item) => item.id === 'characters')
      const old = list.find((item) => item.id === 'characters')
      const onSubject = (item: Named) => JSON.stringify(item.subject ?? item.subjects ?? null).includes('characters-library')
      if (own && (!old || !onSubject(old))) { list = [...list.filter((item) => item.id !== 'characters'), structuredClone(own)]; changed = true }
      if (changed) { value[key] = list; paths.push(`/${key}`) }
    }
    return paths
  })
  drop('app/settings', 38, (value) => {
    const agents = value.agents as Record<string, { provider?: string; model?: string }> | undefined
    if (!agents || !Object.hasOwn(agents, 'characters-home')) return []
    const home = agents['characters-home']
    const bit = agents.characters
    const paths = ['/agents/characters-home']
    if (bit && !bit.provider && home?.provider) { agents.characters = { ...bit, provider: home.provider, model: home.model ?? '' }; paths.push('/agents/characters') }
    delete agents['characters-home']
    return paths
  })
  for (const id of [...retiredAgents, 'characters-home'].flatMap((name) => [`agents/profiles/${name}`, `agents/toolsets/${name}`])) {
    if (current.some((document) => document.id === id) && !incoming.some((document) => document.id === id) && !result.retire.includes(id)) result.retire.push(id)
  }
  // Sound plugin + Qwen3-TTS engine (app/plugins 16, app/catalog 158, app/settings 39, app/policies 64):
  // existing installs enable Sound, add `sound-make` & `sound-library` profiles/toolsets, inherit an already-configured
  // LLM provider/model so Bit in Sound works immediately, and receive Sound's policy bounds.
  drop('app/plugins', 16, (value) => {
    const entries = value.entries as Record<string, unknown> | undefined
    if (!entries || Object.hasOwn(entries, 'sound')) return []
    entries.sound = { enabled: true }
    return ['/entries/sound']
  })
  drop('app/catalog', 158, (value) => {
    const catalog = shipped('app/catalog')
    const paths: string[] = []
    for (const key of ['agentProfiles', 'toolsets'] as const) {
      const list = (value[key] ?? []) as Named[]
      const missing = ((catalog?.[key] ?? []) as Named[]).filter((item) => (item.id === 'sound-make' || item.id === 'sound-library') && !list.some((other) => other.id === item.id))
      if (!missing.length) continue
      value[key] = [...list, ...structuredClone(missing)]
      paths.push(`/${key}`)
    }
    return paths
  })
  drop('app/settings', 39, (value) => {
    const agents = value.agents as Record<string, { provider?: string; model?: string }> | undefined
    if (!agents) return []
    const from = [agents.characters, agents['video-scratch'], agents['image-scratchpad'], agents['image-edit']].find((agent) => agent?.provider)
    const shippedAgents = shipped('app/settings')?.agents as Record<string, { provider?: string; model?: string }> | undefined
    const paths: string[] = []
    for (const id of ['sound-make', 'sound-library'] as const) {
      const own = shippedAgents?.[id]
      if (!own) continue
      if (!Object.hasOwn(agents, id)) {
        agents[id] = { ...structuredClone(own), ...from?.provider ? { provider: from.provider, model: from.model ?? '' } : {} }
        paths.push(`/agents/${id}`)
      } else if (!agents[id]?.provider && from?.provider) {
        agents[id] = { ...agents[id], provider: from.provider, model: from.model ?? '' }
        paths.push(`/agents/${id}`)
      }
    }
    return paths
  })
  drop('app/policies', 64, (value) => {
    const own = shipped('app/policies')?.sound
    if (own === undefined || Object.hasOwn(value, 'sound')) return []
    value.sound = structuredClone(own)
    return ['/sound']
  })
  // app/catalog 161 & app/settings 41: ship `llm-gate`, drop any provider ids no longer shipped, ensure `customProviders` & `defaultModel`,
  // and clear any agent, proxy agent, judge, or defaultModel pointing at a removed provider.
  drop('app/catalog', 161, (value) => {
    const shippedProviders = (shipped('app/catalog')?.providers ?? []) as Named[]
    const shippedIds = new Set(shippedProviders.map((provider) => provider.id))
    const providers = value.providers as Named[] | undefined
    if (!Array.isArray(providers) || !shippedProviders.length) return []
    let next = providers.filter((provider) => shippedIds.has(provider.id))
    let changed = next.length !== providers.length
    const llmGate = shippedProviders.find((provider) => provider.id === 'llm-gate')
    if (llmGate && !next.some((provider) => provider.id === 'llm-gate')) {
      next = [structuredClone(llmGate), ...next]
      changed = true
    }
    if (!changed) return []
    value.providers = next
    return ['/providers']
  })
  drop('app/settings', 41, (value) => {
    const paths: string[] = []
    const shippedSettings = shipped('app/settings')
    const shippedProviders = (shippedSettings?.providers ?? {}) as Record<string, unknown>
    const shippedIds = new Set(Object.keys(shippedProviders))
    const providers = value.providers as Record<string, unknown> | undefined
    if (providers) {
      for (const id of Object.keys(providers)) {
        if (!shippedIds.has(id)) {
          delete providers[id]
          paths.push(`/providers/${id}`)
        }
      }
      if (Object.hasOwn(shippedProviders, 'llm-gate') && !Object.hasOwn(providers, 'llm-gate')) {
        providers['llm-gate'] = structuredClone(shippedProviders['llm-gate'])
        paths.push('/providers/llm-gate')
      }
    }
    if (!Array.isArray(value.customProviders)) {
      value.customProviders = []
      paths.push('/customProviders')
    }
    if (!Object.hasOwn(value, 'defaultModel')) {
      value.defaultModel = null
      paths.push('/defaultModel')
    }
    const customIds = new Set(
      ((value.customProviders ?? []) as { id?: unknown }[])
        .map((entry) => typeof entry?.id === 'string' ? entry.id : '')
        .filter(Boolean),
    )
    const known = (id: string | undefined) => !id || shippedIds.has(id) || customIds.has(id)
    for (const group of ['agents', 'proxyAgents'] as const) {
      const map = value[group] as Record<string, { provider?: string; model?: string }> | undefined
      if (!map) continue
      for (const [id, entry] of Object.entries(map)) {
        if (entry?.provider && !known(entry.provider)) {
          map[id] = { ...entry, provider: '', model: '' }
          paths.push(`/${group}/${id}`)
        }
      }
    }
    const judge = value.judge as { provider?: string } | null | undefined
    if (judge?.provider && !known(judge.provider)) {
      value.judge = null
      paths.push('/judge')
    }
    const defaultModel = value.defaultModel as { provider?: string } | null | undefined
    if (defaultModel?.provider && !known(defaultModel.provider)) {
      value.defaultModel = null
      paths.push('/defaultModel')
    }
    return paths
  })
  // app/catalog 162 & app/settings 42: lock `llm-gate` to per-model metadata concurrency (no global maxParallel slider),
  // normalize any saved `llm-gate` concurrency flags to match, and remove legacy `custom-radiance*` endpoints & agent pointers.
  drop('app/catalog', 162, (value) => {
    const shippedProviders = (shipped('app/catalog')?.providers ?? []) as Named[]
    const shippedGate = shippedProviders.find((provider) => provider.id === 'llm-gate')
    const providers = value.providers as Named[] | undefined
    if (!shippedGate || !Array.isArray(providers)) return []
    const index = providers.findIndex((provider) => provider.id === 'llm-gate')
    if (index < 0) {
      value.providers = [structuredClone(shippedGate), ...providers]
      return ['/providers']
    }
    if (JSON.stringify(providers[index]) === JSON.stringify(shippedGate)) return []
    providers[index] = structuredClone(shippedGate)
    return [`/providers/${index}`]
  })
  drop('app/settings', 42, (value) => {
    const paths: string[] = []
    const shippedGate = (shipped('app/settings')?.providers as Record<string, { parallel?: boolean; maxParallel?: number }> | undefined)?.['llm-gate']
    const providers = value.providers as Record<string, Record<string, unknown>> | undefined
    if (providers?.['llm-gate'] && shippedGate) {
      if (providers['llm-gate'].parallel !== shippedGate.parallel || providers['llm-gate'].maxParallel !== shippedGate.maxParallel) {
        providers['llm-gate'] = { ...providers['llm-gate'], parallel: shippedGate.parallel, maxParallel: shippedGate.maxParallel }
        paths.push('/providers/llm-gate')
      }
    }
    const isLegacyRadiance = (id: unknown): id is string => typeof id === 'string' && (id === 'custom-radiance' || id.startsWith('custom-radiance-'))
    if (Array.isArray(value.customProviders)) {
      const before = value.customProviders as { id?: unknown }[]
      const kept = before.filter((entry) => !isLegacyRadiance(entry?.id))
      if (kept.length !== before.length) {
        value.customProviders = kept
        paths.push('/customProviders')
      }
    }
    for (const group of ['agents', 'proxyAgents'] as const) {
      const map = value[group] as Record<string, { provider?: string; model?: string; effort?: unknown; speed?: unknown }> | undefined
      if (!map) continue
      for (const [id, entry] of Object.entries(map)) {
        if (isLegacyRadiance(entry?.provider)) {
          const { effort: _effort, speed: _speed, ...rest } = entry
          map[id] = { ...rest, provider: '', model: '' }
          paths.push(`/${group}/${id}`)
        }
      }
    }
    const judge = value.judge as { provider?: string } | null | undefined
    if (isLegacyRadiance(judge?.provider)) {
      value.judge = null
      paths.push('/judge')
    }
    const defaultModel = value.defaultModel as { provider?: string } | null | undefined
    if (isLegacyRadiance(defaultModel?.provider)) {
      value.defaultModel = null
      paths.push('/defaultModel')
    }
    return paths
  })
  // New open-weight image engines (Ideogram 4.6 Dev, Ming-Image 0.2 Design, SenseNova-U1.6) and unblocking ModelScope/Civitai on Ideogram 4.
  drop('app/catalog', 160, (value) => {
    const engines = (value.engines ?? []) as (Named & { roles?: { role?: string; sources?: string[] }[] })[]
    const paths: string[] = []
    const shippedCatalog = shipped('app/catalog')
    const added = ((shippedCatalog?.engines ?? []) as Named[]).filter(
      (item) => (item.id === 'ideogram46' || item.id === 'ming-image' || item.id === 'sensenova-u16') && !engines.some((other) => other.id === item.id),
    )
    if (added.length) {
      engines.push(...structuredClone(added))
      value.engines = engines
      paths.push('/engines')
    }
    const ideogram4 = engines.find((engine) => engine.id === 'ideogram4')
    if (ideogram4?.roles) {
      let changed = false
      for (const role of ideogram4.roles) {
        if ((role.role === 'model' || role.role === 'uncond' || role.role === 'lora') && Object.hasOwn(role, 'sources')) {
          delete role.sources
          changed = true
        }
      }
      if (changed && !paths.includes('/engines')) paths.push('/engines')
    }
    return paths
  })
  return result
}
