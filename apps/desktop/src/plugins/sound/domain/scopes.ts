import type { SoundEngine } from '~/lib/engines/types'
import type { SoundFolder, SoundLibrary, SoundNormalize, SoundSampling, SoundScopeConfig, SoundSession } from '../contracts/types'

/**
 * Inherited scope resolution for Sound › Make:
 *   engine built-in defaults -> library root defaults -> outermost ancestor folder -> ... -> immediate folder -> session.
 * Mirrors Image › Make's scope model: a field left undefined inherits from above, and switching engines resets engine-bound fields.
 */

export type SoundResolvedField<T> = { value: T; from: string }

export type ResolvedSoundRule = { text: string; source: string; inherited: boolean; hidden: boolean }

export type ResolvedSoundScope = {
  engine: SoundResolvedField<string>
  variant: SoundResolvedField<string>
  model: SoundResolvedField<string | null>
  mode: SoundResolvedField<'custom' | 'design' | 'clone' | 'design-clone'>
  language: SoundResolvedField<string>
  speaker: SoundResolvedField<string>
  voiceId: SoundResolvedField<string | null>
  instruct: SoundResolvedField<string>
  normalize: SoundResolvedField<SoundNormalize>
  trimSilence: SoundResolvedField<boolean>
  sampling: Required<SoundSampling>
  rules: ResolvedSoundRule[]
  activeRules: string[]
}

const ENGINE_BOUND_FIELDS = new Set<keyof SoundScopeConfig>(['variant', 'model', 'mode', 'speaker'])

/** Ancestor folders from outermost to `folderId`, safe against malformed parent cycles. */
export function folderPath(library: Pick<SoundLibrary, 'folders'>, folderId: string | null | undefined): SoundFolder[] {
  if (!folderId) return []
  const byId = new Map(library.folders.map((folder) => [folder.id, folder]))
  const chain: SoundFolder[] = []
  const seen = new Set<string>()
  let cursor: string | null = folderId
  while (cursor && !seen.has(cursor)) {
    seen.add(cursor)
    const folder = byId.get(cursor)
    if (!folder) break
    chain.unshift(folder)
    cursor = folder.parent
  }
  return chain
}

/** Whether moving `folderId` under `targetParentId` would create a cycle. */
export function wouldCycleFolder(library: Pick<SoundLibrary, 'folders'>, folderId: string, targetParentId: string | null): boolean {
  if (!targetParentId) return false
  if (folderId === targetParentId) return true
  return folderPath(library, targetParentId).some((ancestor) => ancestor.id === folderId)
}

export function engineBuiltInSetup(engine: SoundEngine): Required<Omit<SoundScopeConfig, 'sampling'>> & { sampling: Required<SoundSampling> } {
  const defaultVariant = engine.variants.find((v) => v.id === engine.defaultVariant) ?? engine.variants[0]!
  return {
    engine: engine.id,
    variant: defaultVariant.id,
    model: null,
    mode: defaultVariant.modes.includes('design') ? 'design' : defaultVariant.modes[0]!,
    language: 'Auto',
    speaker: engine.speakers[0]?.id ?? '',
    voiceId: null,
    instruct: '',
    normalize: 'lufs-16',
    trimSilence: true,
    sampling: { ...engine.defaults },
  }
}

type LevelEntry = { label: string; setup: SoundScopeConfig; rules: string[]; hiddenRules: string[]; own: boolean }

/** Merge levels from built-in engine defaults down to the target scope (library, folder or session). */
export function resolveSoundScope(input: {
  engines: readonly SoundEngine[]
  library: SoundLibrary
  folderId?: string | null
  session?: Pick<SoundSession, 'name' | 'folder' | 'setup' | 'rules' | 'hiddenRules'> | null
}): ResolvedSoundScope {
  const fallbackEngine = input.engines[0]
  if (!fallbackEngine) throw new Error('No sound engine is installed.')

  const levels: LevelEntry[] = [
    { label: 'Library defaults', setup: input.library.defaults, rules: input.library.rules, hiddenRules: [], own: !input.folderId && !input.session },
  ]
  const folders = folderPath(input.library, input.session ? input.session.folder : input.folderId)
  for (const [index, folder] of folders.entries()) {
    levels.push({
      label: folder.name,
      setup: folder.setup,
      rules: folder.rules,
      hiddenRules: folder.hiddenRules,
      own: !input.session && index === folders.length - 1,
    })
  }
  if (input.session) {
    levels.push({
      label: input.session.name || 'This session',
      setup: input.session.setup,
      rules: input.session.rules,
      hiddenRules: input.session.hiddenRules,
      own: true,
    })
  }

  // First decide effective engine
  let engineId = fallbackEngine.id
  let engineFrom = 'Built-in'
  for (const level of levels) {
    if (level.setup.engine && input.engines.some((candidate) => candidate.id === level.setup.engine)) {
      engineId = level.setup.engine
      engineFrom = level.label
    }
  }
  const activeEngine = input.engines.find((candidate) => candidate.id === engineId) ?? fallbackEngine
  const builtIn = engineBuiltInSetup(activeEngine)

  let variant: SoundResolvedField<string> = { value: builtIn.variant, from: 'Built-in' }
  let model: SoundResolvedField<string | null> = { value: builtIn.model, from: 'Built-in' }
  let mode: SoundResolvedField<'custom' | 'design' | 'clone' | 'design-clone'> = { value: builtIn.mode, from: 'Built-in' }
  let language: SoundResolvedField<string> = { value: builtIn.language, from: 'Built-in' }
  let speaker: SoundResolvedField<string> = { value: builtIn.speaker, from: 'Built-in' }
  let voiceId: SoundResolvedField<string | null> = { value: builtIn.voiceId, from: 'Built-in' }
  let instruct: SoundResolvedField<string> = { value: builtIn.instruct, from: 'Built-in' }
  let normalize: SoundResolvedField<SoundNormalize> = { value: builtIn.normalize, from: 'Built-in' }
  let trimSilence: SoundResolvedField<boolean> = { value: builtIn.trimSilence, from: 'Built-in' }
  let sampling: Required<SoundSampling> = { ...builtIn.sampling }

  let runningEngine = fallbackEngine.id
  for (const level of levels) {
    const s = level.setup
    if (s.engine && s.engine !== runningEngine && input.engines.some((e) => e.id === s.engine)) {
      runningEngine = s.engine
      // Reset engine-bound fields when a level changes the engine
      const nextBuiltIn = engineBuiltInSetup(input.engines.find((e) => e.id === runningEngine)!)
      variant = { value: nextBuiltIn.variant, from: 'Built-in' }
      model = { value: nextBuiltIn.model, from: 'Built-in' }
      mode = { value: nextBuiltIn.mode, from: 'Built-in' }
      speaker = { value: nextBuiltIn.speaker, from: 'Built-in' }
      sampling = { ...nextBuiltIn.sampling }
    }
    const skipEngineBound = runningEngine !== engineId
    if (!skipEngineBound || !ENGINE_BOUND_FIELDS.has('variant')) {
      if (s.variant !== undefined && activeEngine.variants.some((item) => item.id === s.variant)) variant = { value: s.variant, from: level.label }
    }
    if (!skipEngineBound && s.model !== undefined) model = { value: s.model, from: level.label }
    if (!skipEngineBound && s.mode !== undefined) mode = { value: s.mode, from: level.label }
    if (!skipEngineBound && s.speaker !== undefined) speaker = { value: s.speaker, from: level.label }
    if (s.language !== undefined) language = { value: s.language, from: level.label }
    if (s.voiceId !== undefined) voiceId = { value: s.voiceId, from: level.label }
    if (s.instruct !== undefined) instruct = { value: s.instruct, from: level.label }
    if (s.normalize !== undefined) normalize = { value: s.normalize, from: level.label }
    if (s.trimSilence !== undefined) trimSilence = { value: s.trimSilence, from: level.label }
    if (s.sampling) {
      for (const [key, value] of Object.entries(s.sampling)) {
        if (value !== undefined) (sampling as Record<string, unknown>)[key] = value
      }
    }
  }

  // Clamp mode to what the resolved variant actually supports
  const resolvedVariant = activeEngine.variants.find((v) => v.id === variant.value) ?? activeEngine.variants[0]!
  if (!resolvedVariant.modes.includes(mode.value)) {
    mode = { value: resolvedVariant.modes[0]!, from: 'Built-in' }
  }

  // Merge rules nearest-first, respecting hiddenRules
  const hidden = new Set(levels.flatMap((level) => level.hiddenRules))
  const seenRules = new Set<string>()
  const rules: ResolvedSoundRule[] = []
  for (const level of [...levels].reverse()) {
    for (const raw of level.rules) {
      const text = raw.trim()
      if (!text || seenRules.has(text)) continue
      seenRules.add(text)
      rules.push({ text, source: level.label, inherited: !level.own, hidden: !level.own && hidden.has(text) })
    }
  }

  return {
    engine: { value: engineId, from: engineFrom },
    variant,
    model,
    mode,
    language,
    speaker,
    voiceId,
    instruct,
    normalize,
    trimSilence,
    sampling,
    rules,
    activeRules: rules.filter((rule) => !rule.hidden).map((rule) => rule.text),
  }
}

/** Strips fields from `draft` that simply duplicate the inherited values, keeping storage compact. */
export function ownSoundOverrides(draft: SoundScopeConfig, inherited: ResolvedSoundScope): SoundScopeConfig {
  const out: SoundScopeConfig = {}
  if (draft.engine !== undefined && draft.engine !== inherited.engine.value) out.engine = draft.engine
  if (draft.variant !== undefined && draft.variant !== inherited.variant.value) out.variant = draft.variant
  if (draft.model !== undefined && draft.model !== inherited.model.value) out.model = draft.model
  if (draft.mode !== undefined && draft.mode !== inherited.mode.value) out.mode = draft.mode
  if (draft.language !== undefined && draft.language !== inherited.language.value) out.language = draft.language
  if (draft.speaker !== undefined && draft.speaker !== inherited.speaker.value) out.speaker = draft.speaker
  if (draft.voiceId !== undefined && draft.voiceId !== inherited.voiceId.value) out.voiceId = draft.voiceId
  if (draft.instruct !== undefined && draft.instruct !== inherited.instruct.value) out.instruct = draft.instruct
  if (draft.normalize !== undefined && draft.normalize !== inherited.normalize.value) out.normalize = draft.normalize
  if (draft.trimSilence !== undefined && draft.trimSilence !== inherited.trimSilence.value) out.trimSilence = draft.trimSilence
  if (draft.sampling) {
    const ownSampling: SoundSampling = {}
    for (const [key, value] of Object.entries(draft.sampling)) {
      if (value !== undefined && value !== (inherited.sampling as Record<string, unknown>)[key]) {
        (ownSampling as Record<string, unknown>)[key] = value
      }
    }
    if (Object.keys(ownSampling).length) out.sampling = ownSampling
  }
  return out
}
