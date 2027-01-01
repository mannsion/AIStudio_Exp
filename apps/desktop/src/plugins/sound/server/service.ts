import type { AppCatalog } from '~/lib/catalog/schema'
import { engineRegistry } from '~/lib/engines'
import type { SoundEngine } from '~/lib/engines/types'
import type { AppPolicies } from '~/lib/policies/schema'
import { readCatalog } from '~/server/catalog/store'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import type { FileStore } from '~/server/storage/file-store'
import { activeFileStore, activeWorkspace, beforeWorkspaceChange } from '~/server/workspaces/session'
import type {
  SoundAcousticMetrics, SoundClip, SoundClipSummary, SoundDialogueCue, SoundDialogueInput,
  SoundEngineStatus, SoundExportFormat, SoundFolder, SoundGenerateInput, SoundLibrary, SoundLiveJob,
  SoundPostProcess, SoundProcessInput, SoundReviewInput, SoundScopeConfig, SoundSession,
  SoundSessionSummary, SoundStitchInput, SoundVoice,
} from '../contracts/types'
import { ownSoundOverrides, resolveSoundScope, type ResolvedSoundScope } from '../domain/scopes'
import { stagesForDialogue, stagesForGenerate, stagesForTokenize } from '../domain/stages'
import {
  checkPostProcess, cloneReferenceAdvisories, resolveLanguage, resolveSpeaker, resolveVariant,
  validateDialogueLines, validateGenerationRequest,
} from '../domain/validation'
import { decodeWav, encodeWavPcm16, measureDecodedWav } from '../domain/wav'
import { inspectSoundEngineModels, type SoundModelDiscoveryDeps } from './models'
import { soundRunner, type SoundRunner } from './runner'
import { createSoundStore, newSoundId, soundLimitsFromPolicies, summarizeSession, type SoundStore } from './store'

/**
 * Single authoritative service for the Sound plugin: used identically by TanStack server functions,
 * HTTP upload routes, and Bit's `sound-make` / `sound-library` tools.
 */

export type SoundWorkspaceContext = {
  workspaceId: string
  store: SoundStore
  catalog: AppCatalog
  policies: AppPolicies
}

export type SoundServiceDeps = {
  workspace: () => Promise<SoundWorkspaceContext>
  runner: SoundRunner
  modelDiscovery?: SoundModelDiscoveryDeps
}

export type SoundScopeTarget =
  | { kind: 'library' }
  | { kind: 'folder'; folderId: string }
  | { kind: 'session'; sessionId: string }

export type SoundScopeView = {
  target: SoundScopeTarget
  label: string
  own: SoundScopeConfig
  ownRules: string[]
  hiddenRules: string[]
  inherited: ResolvedSoundScope
  resolved: ResolvedSoundScope
}

function defaultPolicyBounds(policies: AppPolicies) {
  const s = policies.sound
  return {
    maxTakes: s?.maxTakes ?? 4,
    maxDialogueLines: s?.maxDialogueLines ?? 40,
    uploadMaxBytes: s?.uploadMaxBytes ?? 50_000_000,
    maxTextChars: s?.maxTextChars ?? 4000,
    maxInstructChars: s?.maxInstructChars ?? 1200,
  }
}

function parseMetrics(raw: unknown, wavBytes?: Uint8Array): SoundAcousticMetrics {
  const obj = (raw && typeof raw === 'object' ? raw : {}) as Partial<SoundAcousticMetrics>
  if (typeof obj.seconds === 'number' && Array.isArray(obj.peaks) && obj.peaks.length > 0) {
    return {
      seconds: obj.seconds,
      sampleRate: obj.sampleRate ?? 24000,
      channels: obj.channels ?? 1,
      peakDbfs: obj.peakDbfs ?? -1,
      rmsDbfs: obj.rmsDbfs ?? -16,
      lufs: obj.lufs ?? -16,
      leadingSilenceMs: obj.leadingSilenceMs ?? 0,
      trailingSilenceMs: obj.trailingSilenceMs ?? 0,
      clippedSamples: obj.clippedSamples ?? 0,
      peaks: obj.peaks,
      generationSeconds: obj.generationSeconds,
      rtf: obj.rtf,
      vramPeakGb: obj.vramPeakGb,
      frames: obj.frames,
      codebooks: obj.codebooks,
      frameRateHz: obj.frameRateHz,
    }
  }
  if (wavBytes) {
    const decoded = decodeWav(wavBytes)
    if (decoded) return { ...measureDecodedWav(decoded), ...obj }
  }
  return {
    seconds: 0, sampleRate: 24000, channels: 1, peakDbfs: -96, rmsDbfs: -96, lufs: -96,
    leadingSilenceMs: 0, trailingSilenceMs: 0, clippedSamples: 0, peaks: Array.from({ length: 128 }, () => 0),
  }
}

function defaultClipLabel(mode: string, speakerLabel: string, text: string, takeIndex: number, takeTotal: number): string {
  const snippet = text.replace(/\s+/g, ' ').trim().slice(0, 44)
  const suffix = takeTotal > 1 ? ` · take ${takeIndex + 1}` : ''
  const prefix = speakerLabel || mode
  return `${prefix}: ${snippet}${text.trim().length > 44 ? '…' : ''}${suffix}`
}

function soundEnginesFrom(catalog: AppCatalog): readonly SoundEngine[] {
  const engines = engineRegistry(catalog).sound
  if (!engines.length) throw new Error('No sound engine is enabled.')
  return engines
}

function pickSoundEngine(catalog: AppCatalog, engineId?: string | null): SoundEngine {
  const engines = soundEnginesFrom(catalog)
  if (!engineId) return engines[0]!
  const found = engines.find((e) => e.id === engineId)
  if (!found) throw new Error(`Unknown sound engine "${engineId}". Installed: ${engines.map((e) => e.id).join(', ')}.`)
  return found
}

function effectiveModelPath(variant: ReturnType<typeof resolveVariant>, mode: 'custom' | 'design' | 'clone', override?: string | null): string | undefined {
  const cleaned = (override ?? '').trim().replace(/^\/+/, '')
  if (cleaned) return cleaned
  return variant.defaultModels[mode]
}

export type SoundService = ReturnType<typeof createSoundService>

export function createSoundService(deps: SoundServiceDeps) {
  const { runner } = deps

  async function ctx(): Promise<SoundWorkspaceContext> {
    return await deps.workspace()
  }

  async function resolveForSession(c: SoundWorkspaceContext, session: SoundSession) {
    const library = await c.store.getLibrary()
    const engines = soundEnginesFrom(c.catalog)
    return {
      library,
      engines,
      resolved: resolveSoundScope({ engines, library, session }),
    }
  }

  async function normalizeUploadedAudio(
    c: SoundWorkspaceContext,
    sessionId: string,
    fileName: string,
    bytes: Uint8Array,
    signal?: AbortSignal,
  ): Promise<{ wavBytes: Uint8Array; metrics: SoundAcousticMetrics }> {
    const bounds = defaultPolicyBounds(c.policies)
    if (bytes.byteLength === 0) throw new Error('Audio file is empty.')
    if (bytes.byteLength > bounds.uploadMaxBytes) {
      throw new Error(`Audio file exceeds the ${Math.floor(bounds.uploadMaxBytes / 1_000_000)} MB upload limit.`)
    }
    const decoded = decodeWav(bytes)
    if (decoded) {
      const wavBytes = decoded.channels === 1 && decoded.bitsPerSample === 16 ? bytes : encodeWavPcm16(decoded.samples, decoded.sampleRate)
      return { wavBytes, metrics: measureDecodedWav(decoded) }
    }
    // Non-WAV audio (MP3/M4A/FLAC/OGG/WebM): normalize via engine container on CPU
    const engine = soundEnginesFrom(c.catalog)[0]!
    const safeName = fileName.replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 80) || 'upload.audio'
    return await runner.execute({
      workspaceId: c.workspaceId,
      sessionId,
      operation: 'upload',
      engineLabel: engine.label,
      engineContainer: engine.engine,
      tool: 'analyze',
      card: 'cpu',
      label: `Decoding & analyzing ${safeName}`,
      stages: [],
      args: { input: safeName },
      inputs: [{ name: safeName, bytes }],
      signal,
      onDone: async (exec) => {
        const outName = typeof exec.result.file === 'string' ? exec.result.file : 'normalized.wav'
        const wavBytes = exec.files[outName]
        if (!wavBytes) throw new Error('Audio analyzer did not return normalized WAV audio.')
        return { wavBytes, metrics: parseMetrics(exec.result.metrics, wavBytes) }
      },
    })
  }

  return {
    // --- Engine discovery (Weightroom) ----------------------------------------------------------

    async engines(): Promise<SoundEngine[]> {
      const c = await ctx()
      return [...soundEnginesFrom(c.catalog)]
    },

    async engineStatuses(): Promise<SoundEngineStatus[]> {
      const c = await ctx()
      const engines = soundEnginesFrom(c.catalog)
      return await Promise.all(engines.map((engine) => inspectSoundEngineModels(engine, deps.modelDiscovery)))
    },

    async engineStatus(engineId?: string): Promise<SoundEngineStatus> {
      const c = await ctx()
      const engine = pickSoundEngine(c.catalog, engineId)
      return await inspectSoundEngineModels(engine, deps.modelDiscovery)
    },

    // --- Library & Folders ----------------------------------------------------------------------

    async getLibrary(): Promise<SoundLibrary> {
      return await (await ctx()).store.getLibrary()
    },

    async setLibraryDefaults(setup: SoundScopeConfig): Promise<SoundLibrary> {
      const c = await ctx()
      const engines = soundEnginesFrom(c.catalog)
      const builtIn = resolveSoundScope({ engines, library: { version: 1, defaults: {}, rules: [], folders: [] } })
      const own = ownSoundOverrides(setup, builtIn)
      return await c.store.updateLibrary((lib) => ({ ...lib, defaults: own }))
    },

    async setLibraryRules(rules: string[]): Promise<SoundLibrary> {
      const c = await ctx()
      const clean = rules.map((r) => r.trim()).filter(Boolean)
      return await c.store.updateLibrary((lib) => ({ ...lib, rules: clean }))
    },

    async createFolder(input: { name: string; description?: string; parent?: string | null; setup?: SoundScopeConfig; rules?: string[] }): Promise<SoundFolder> {
      return await (await ctx()).store.createFolder(input)
    },

    async updateFolder(
      folderId: string,
      patch: { name?: string; description?: string; parent?: string | null; setup?: SoundScopeConfig; rules?: string[]; hiddenRules?: string[] },
    ): Promise<SoundFolder> {
      return await (await ctx()).store.updateFolder(folderId, patch)
    },

    async deleteFolder(folderId: string) {
      return await (await ctx()).store.deleteFolder(folderId)
    },

    // --- Scope resolution (for /config and /rules dialogs + Bit) --------------------------------

    async scopeView(target: SoundScopeTarget): Promise<SoundScopeView> {
      const c = await ctx()
      const library = await c.store.getLibrary()
      const engines = soundEnginesFrom(c.catalog)
      if (target.kind === 'library') {
        const inherited = resolveSoundScope({ engines, library: { version: 1, defaults: {}, rules: [], folders: [] } })
        const resolved = resolveSoundScope({ engines, library })
        return { target, label: 'Sound › Make defaults', own: library.defaults, ownRules: library.rules, hiddenRules: [], inherited, resolved }
      }
      if (target.kind === 'folder') {
        const folder = library.folders.find((f) => f.id === target.folderId)
        if (!folder) throw new Error('Folder not found.')
        const inherited = resolveSoundScope({ engines, library, folderId: folder.parent })
        const resolved = resolveSoundScope({ engines, library, folderId: folder.id })
        return { target, label: folder.name, own: folder.setup, ownRules: folder.rules, hiddenRules: folder.hiddenRules, inherited, resolved }
      }
      const session = await c.store.getSession(target.sessionId)
      const inherited = resolveSoundScope({ engines, library, folderId: session.folder })
      const resolved = resolveSoundScope({ engines, library, session })
      return { target, label: session.name, own: session.setup, ownRules: session.rules, hiddenRules: session.hiddenRules, inherited, resolved }
    },

    async setScopeSetup(target: SoundScopeTarget, draft: SoundScopeConfig): Promise<SoundScopeView> {
      const c = await ctx()
      const before = await this.scopeView(target)
      const own = ownSoundOverrides(draft, before.inherited)
      if (target.kind === 'library') {
        await c.store.updateLibrary((lib) => ({ ...lib, defaults: own }))
      } else if (target.kind === 'folder') {
        await c.store.updateFolder(target.folderId, { setup: own })
      } else {
        await c.store.updateSession(target.sessionId, (session) => ({ ...session, setup: own }))
      }
      return await this.scopeView(target)
    },

    async setScopeRules(target: SoundScopeTarget, rules: string[], hiddenRules?: string[]): Promise<SoundScopeView> {
      const c = await ctx()
      const clean = rules.map((r) => r.trim()).filter(Boolean)
      const cleanHidden = hiddenRules ? hiddenRules.map((r) => r.trim()).filter(Boolean) : undefined
      if (target.kind === 'library') {
        await c.store.updateLibrary((lib) => ({ ...lib, rules: clean }))
      } else if (target.kind === 'folder') {
        await c.store.updateFolder(target.folderId, { rules: clean, ...(cleanHidden ? { hiddenRules: cleanHidden } : {}) })
      } else {
        await c.store.updateSession(target.sessionId, (session) => ({
          ...session,
          rules: clean,
          ...(cleanHidden ? { hiddenRules: cleanHidden } : {}),
        }))
      }
      return await this.scopeView(target)
    },

    // --- Sessions -------------------------------------------------------------------------------

    async listSessions(): Promise<SoundSessionSummary[]> {
      const c = await ctx()
      const [library, sessions] = await Promise.all([c.store.getLibrary(), c.store.listSessions()])
      const engines = soundEnginesFrom(c.catalog)
      return sessions.map((session) => {
        const resolved = resolveSoundScope({ engines, library, session })
        return summarizeSession(session, resolved.engine.value, resolved.variant.value)
      })
    },

    async getSession(sessionId: string): Promise<{
      session: SoundSession
      resolved: ResolvedSoundScope
      clips: SoundClipSummary[]
      live: SoundLiveJob | null
    }> {
      const c = await ctx()
      const session = await c.store.getSession(sessionId)
      const [{ resolved }, clips] = await Promise.all([
        resolveForSession(c, session),
        c.store.listClips(sessionId),
      ])
      return { session, resolved, clips, live: runner.live(c.workspaceId, sessionId) }
    },

    async createSession(input: {
      name: string
      concept?: string
      description?: string
      tags?: string[]
      folder?: string | null
      setup?: SoundScopeConfig
      rules?: string[]
    }): Promise<SoundSession> {
      const c = await ctx()
      return await c.store.createSession(input)
    },

    async updateSession(
      sessionId: string,
      patch: { name?: string; concept?: string; description?: string; tags?: string[]; folder?: string | null; setup?: SoundScopeConfig; rules?: string[]; hiddenRules?: string[] },
    ): Promise<SoundSession> {
      const c = await ctx()
      if (patch.folder) {
        const lib = await c.store.getLibrary()
        if (!lib.folders.some((f) => f.id === patch.folder)) throw new Error('Target folder not found.')
      }
      return await c.store.updateSession(sessionId, (session) => ({
        ...session,
        name: patch.name !== undefined ? (patch.name.trim().slice(0, 120) || session.name) : session.name,
        concept: patch.concept !== undefined ? patch.concept.trim().slice(0, 1000) : session.concept,
        description: patch.description !== undefined ? patch.description.trim().slice(0, 1000) : session.description,
        tags: patch.tags !== undefined ? [...new Set(patch.tags.map((t) => t.trim()).filter(Boolean))].slice(0, 24) : session.tags,
        folder: patch.folder !== undefined ? patch.folder : session.folder,
        setup: patch.setup !== undefined ? patch.setup : session.setup,
        rules: patch.rules !== undefined ? patch.rules.map((r) => r.trim()).filter(Boolean) : session.rules,
        hiddenRules: patch.hiddenRules !== undefined ? patch.hiddenRules.map((r) => r.trim()).filter(Boolean) : session.hiddenRules,
      }))
    },

    async deleteSession(sessionId: string) {
      const c = await ctx()
      runner.cancel(c.workspaceId, sessionId)
      return await c.store.deleteSession(sessionId)
    },

    // --- Clips ----------------------------------------------------------------------------------

    async listClips(sessionId: string): Promise<SoundClipSummary[]> {
      return await (await ctx()).store.listClips(sessionId)
    },

    async getClip(sessionId: string, clipId: string): Promise<SoundClip> {
      return await (await ctx()).store.getClip(sessionId, clipId)
    },

    async selectClip(sessionId: string, clipId: string): Promise<SoundSession> {
      const c = await ctx()
      await c.store.getClip(sessionId, clipId)
      return await c.store.updateSession(sessionId, (s) => ({ ...s, currentClipId: clipId }))
    },

    async updateClip(sessionId: string, clipId: string, patch: { label?: string; tags?: string[]; notes?: string; kept?: boolean }): Promise<SoundClip> {
      return await (await ctx()).store.updateClip(sessionId, clipId, patch)
    },

    async reviewClips(input: SoundReviewInput) {
      return await (await ctx()).store.reviewClips(input.sessionId, input)
    },

    async deleteClips(sessionId: string, clipIds: string[]) {
      return await (await ctx()).store.deleteClips(sessionId, clipIds)
    },

    // --- Synthesis & Audio Operations -----------------------------------------------------------

    async generate(input: SoundGenerateInput, signal?: AbortSignal): Promise<{
      clips: SoundClip[]
      savedVoice: SoundVoice | null
      advisories: string[]
      vramPeakGb?: number
    }> {
      const c = await ctx()
      const bounds = defaultPolicyBounds(c.policies)
      const session = await c.store.getSession(input.sessionId)
      const { resolved } = await resolveForSession(c, session)

      const engine = pickSoundEngine(c.catalog, input.engine ?? resolved.engine.value)
      const effectiveVariantId = input.mode === 'design' || input.mode === 'design-clone'
        ? (input.variant ?? '1.7b')
        : (input.variant ?? resolved.variant.value)
      const variant = resolveVariant(engine, effectiveVariantId)
      const language = resolveLanguage(engine, input.language ?? resolved.language.value)

      const sampling = { ...resolved.sampling, ...(input.sampling ?? {}) }
      const postprocess: SoundPostProcess = {
        normalize: resolved.normalize.value,
        trimSilence: resolved.trimSilence.value,
        ...(input.postprocess ?? {}),
      }

      // Resolve clone reference audio if mode === 'clone'
      let refWavBytes: Uint8Array | null = null
      let refText = (input.refText ?? '').trim()
      let refVoiceName: string | null = null
      let refVoiceId: string | null = input.voiceId ?? null
      let refSourceClipId: string | null = input.sourceClipId ?? null
      const advisories: string[] = []

      if (input.mode === 'clone') {
        if (!refVoiceId && !refSourceClipId && resolved.voiceId.value) {
          refVoiceId = resolved.voiceId.value
        }
        if (refVoiceId) {
          const voice = await c.store.getVoice(refVoiceId)
          refWavBytes = await c.store.readVoiceSample(voice.id)
          if (!refText) refText = voice.refText
          refVoiceName = voice.name
          advisories.push(...cloneReferenceAdvisories(voice.metrics))
        } else if (refSourceClipId) {
          const sourceClip = await c.store.getClip(input.sessionId, refSourceClipId)
          refWavBytes = await c.store.readClipAudio(input.sessionId, sourceClip.id, 'wav')
          if (!refText) refText = sourceClip.text
          refVoiceName = sourceClip.label
          advisories.push(...cloneReferenceAdvisories(sourceClip.metrics))
        }
      }

      const checked = validateGenerationRequest({
        engine,
        variant,
        mode: input.mode,
        text: input.text,
        texts: input.texts,
        speaker: input.mode === 'custom' ? (input.speaker ?? resolved.speaker.value) : input.speaker,
        instruct: input.instruct ?? (input.mode === 'design' || input.mode === 'design-clone' ? resolved.instruct.value : undefined),
        hasReference: Boolean(refWavBytes),
        refText,
        xVectorOnly: input.xVectorOnly,
        count: input.count ?? 1,
        maxTakes: bounds.maxTakes,
        maxTextChars: bounds.maxTextChars,
        maxInstructChars: bounds.maxInstructChars,
        sampling,
        postprocess,
      })

      const modelOverride = input.modelPath !== undefined ? input.modelPath : resolved.model.value
      const stages = stagesForGenerate({
        engine,
        variantId: variant.id,
        mode: input.mode,
        modelPath: modelOverride,
        cloneModelPath: input.cloneModelPath,
      })

      const usedModelPaths: string[] = []
      const engineArgs: Record<string, unknown> = {
        mode: input.mode,
        variant: variant.id,
        text: input.text.trim(),
        ...(input.texts?.length ? { texts: input.texts.map((t) => t.trim()).filter(Boolean) } : {}),
        language,
        count: input.count ?? 1,
        ...(input.seed !== undefined && input.seed !== null ? { seed: Math.trunc(input.seed) } : {}),
        ...(input.designSeed !== undefined && input.designSeed !== null ? { designSeed: Math.trunc(input.designSeed) } : {}),
        sampling,
        postprocess,
      }

      const inputs: { name: string; bytes: Uint8Array }[] = []

      if (input.mode === 'custom') {
        const path = effectiveModelPath(variant, 'custom', modelOverride)
        if (path) { engineArgs.modelPath = path; usedModelPaths.push(path) }
        engineArgs.speaker = checked.speaker
        if (input.instruct?.trim() && variant.instruct) engineArgs.instruct = input.instruct.trim()
      } else if (input.mode === 'design') {
        const path = effectiveModelPath(variant, 'design', modelOverride)
        if (path) { engineArgs.modelPath = path; usedModelPaths.push(path) }
        engineArgs.instruct = (input.instruct ?? resolved.instruct.value).trim()
      } else if (input.mode === 'clone') {
        const path = effectiveModelPath(variant, 'clone', modelOverride)
        if (path) { engineArgs.modelPath = path; usedModelPaths.push(path) }
        engineArgs.refAudio = 'reference.wav'
        if (refText) engineArgs.refText = refText
        engineArgs.xVectorOnly = Boolean(input.xVectorOnly)
        inputs.push({ name: 'reference.wav', bytes: refWavBytes! })
      } else if (input.mode === 'design-clone') {
        const designVariant = resolveVariant(engine, '1.7b')
        const dPath = effectiveModelPath(designVariant, 'design', modelOverride)
        const cPath = effectiveModelPath(designVariant, 'clone', input.cloneModelPath)
        if (dPath) { engineArgs.designModelPath = dPath; usedModelPaths.push(dPath) }
        if (cPath) { engineArgs.cloneModelPath = cPath; usedModelPaths.push(cPath) }
        engineArgs.instruct = (input.instruct ?? resolved.instruct.value).trim()
        if (refText) engineArgs.refText = refText
        if (input.refLanguage) engineArgs.refLanguage = resolveLanguage(engine, input.refLanguage)
        engineArgs.xVectorOnly = Boolean(input.xVectorOnly)
      }

      const speakerLabel = input.mode === 'custom'
        ? (checked.speaker ?? 'Custom')
        : input.mode === 'clone'
          ? (refVoiceName ?? 'Cloned voice')
          : input.saveVoice?.name?.trim() || (input.mode === 'design-clone' ? 'Designed + Cloned' : 'Voice Design')

      return await runner.execute({
        workspaceId: c.workspaceId,
        sessionId: input.sessionId,
        operation: input.mode,
        engineLabel: engine.label,
        engineContainer: engine.engine,
        tool: 'generate',
        card: engine.card,
        label: `Synthesizing ${input.mode} with ${engine.label} (${variant.short})`,
        stages,
        usedModelPaths,
        args: engineArgs,
        inputs,
        signal,
        onEnded: async (status, error) => {
          await c.store.updateSession(input.sessionId, (s) => ({ ...s, lastRunEnded: { status, error, at: Date.now() } }))
        },
        onDone: async (exec) => {
          const rawTakes = Array.isArray(exec.result.takes) ? exec.result.takes as Array<Record<string, unknown>> : []
          if (!rawTakes.length) throw new Error('Engine returned no audio takes.')
          const runMetrics = (exec.result.metrics && typeof exec.result.metrics === 'object' ? exec.result.metrics : {}) as { vramPeakGb?: number }
          const clips: SoundClip[] = []
          for (const [idx, take] of rawTakes.entries()) {
            const fileName = typeof take.file === 'string' ? take.file : ''
            const wavBytes = exec.files[fileName]
            if (!wavBytes) throw new Error(`Missing output audio file "${fileName}".`)
            const exportFileName = typeof take.exportFile === 'string' ? take.exportFile : null
            const exportBytes = exportFileName ? exec.files[exportFileName] : undefined
            const exportFormat = (exportFileName && postprocess.exportFormat && postprocess.exportFormat !== 'wav')
              ? postprocess.exportFormat
              : undefined
            const metrics = parseMetrics(take.metrics, wavBytes)
            if (runMetrics.vramPeakGb !== undefined && metrics.vramPeakGb === undefined) metrics.vramPeakGb = runMetrics.vramPeakGb
            const takeText = typeof take.text === 'string' && take.text.trim() ? take.text.trim() : input.text.trim()
            const takeSeed = typeof take.seed === 'number' ? take.seed : (input.seed ?? null)
            const baseLabel = input.label?.trim()
              ? (rawTakes.length > 1 ? `${input.label.trim()} · take ${idx + 1}` : input.label.trim())
              : defaultClipLabel(input.mode, speakerLabel, takeText, idx, rawTakes.length)
            const added = await c.store.addClip(input.sessionId, {
              label: baseLabel,
              operation: input.mode,
              engine: engine.id,
              variant: variant.id,
              text: takeText,
              speakerLabel,
              language,
              seed: takeSeed,
              tags: input.tags,
              recipe: {
                engine: engine.id,
                variant: variant.id,
                modelPath: modelOverride ?? null,
                mode: input.mode,
                text: takeText,
                language,
                speaker: checked.speaker,
                voiceId: refVoiceId,
                voiceName: refVoiceName,
                sourceClipId: refSourceClipId,
                instruct: engineArgs.instruct as string | undefined,
                refText: refText || undefined,
                xVectorOnly: input.xVectorOnly,
                seed: takeSeed,
                designSeed: input.designSeed ?? null,
                sampling,
                postprocess,
              },
              metrics,
              wavBytes,
              exportFile: exportBytes && exportFormat ? { format: exportFormat, bytes: exportBytes } : null,
              selectAsCurrent: idx === 0,
            })
            clips.push(added.clip)
          }

          let savedVoice: SoundVoice | null = null
          if (input.saveVoice?.name?.trim()) {
            const voiceRef = (exec.result.voiceReference && typeof exec.result.voiceReference === 'object'
              ? exec.result.voiceReference
              : null) as { file?: string; text?: string; language?: string; instruct?: string; metrics?: unknown } | null
            const refBytes = voiceRef?.file ? exec.files[voiceRef.file] : await c.store.readClipAudio(input.sessionId, clips[0]!.id, 'wav')
            if (refBytes) {
              savedVoice = await c.store.saveVoice({
                name: input.saveVoice.name.trim(),
                description: input.saveVoice.description ?? (engineArgs.instruct as string | undefined) ?? '',
                origin: input.mode === 'design' || input.mode === 'design-clone' ? 'design' : 'clip',
                engine: engine.id,
                refText: voiceRef?.text?.trim() || clips[0]!.text,
                designInstruct: voiceRef?.instruct ?? (engineArgs.instruct as string | undefined),
                language: voiceRef?.language ?? language,
                tags: input.saveVoice.tags,
                notes: input.saveVoice.notes,
                metrics: parseMetrics(voiceRef?.metrics, refBytes),
                sourceSessionId: input.sessionId,
                sourceClipId: clips[0]!.id,
                wavBytes: refBytes,
              })
            }
          }

          return { clips, savedVoice, advisories, vramPeakGb: runMetrics.vramPeakGb }
        },
      })
    },

    async dialogue(input: SoundDialogueInput, signal?: AbortSignal): Promise<{
      clip: SoundClip
      lineClips: SoundClip[]
      cues: SoundDialogueCue[]
      advisories: string[]
    }> {
      const c = await ctx()
      const bounds = defaultPolicyBounds(c.policies)
      const session = await c.store.getSession(input.sessionId)
      const { resolved } = await resolveForSession(c, session)
      const engine = pickSoundEngine(c.catalog, input.engine ?? resolved.engine.value)
      const defaultVariant = resolveVariant(engine, input.variant ?? resolved.variant.value)
      validateDialogueLines(engine, defaultVariant, input.lines, {
        maxLines: bounds.maxDialogueLines,
        maxTextChars: bounds.maxTextChars,
        maxInstructChars: bounds.maxInstructChars,
      })
      const postprocess: SoundPostProcess = {
        normalize: resolved.normalize.value,
        trimSilence: false,
        ...(input.postprocess ?? {}),
      }
      checkPostProcess(postprocess)

      const stages = stagesForDialogue({ engine, defaultVariantId: defaultVariant.id, lines: input.lines })
      const inputs: { name: string; bytes: Uint8Array }[] = []
      const refMap = new Map<string, string>()
      const usedModelPaths = new Set<string>()
      const advisories: string[] = []
      const payloadLines: Record<string, unknown>[] = []

      for (const [idx, line] of input.lines.entries()) {
        const lineVariant = line.mode === 'design' && (line.variant ?? defaultVariant.id) === '0.6b'
          ? resolveVariant(engine, '1.7b')
          : resolveVariant(engine, line.variant ?? defaultVariant.id)
        const modelPath = effectiveModelPath(lineVariant, line.mode, line.modelPath)
        if (modelPath) usedModelPaths.add(modelPath)
        const lang = resolveLanguage(engine, line.language ?? resolved.language.value)
        const outLine: Record<string, unknown> = {
          id: line.id || `line-${idx + 1}`,
          mode: line.mode,
          variant: lineVariant.id,
          ...(modelPath ? { modelPath } : {}),
          text: line.text.trim(),
          language: lang,
          pauseAfterMs: line.pauseAfterMs ?? 350,
          gainDb: line.gainDb ?? 0,
          ...(line.seed !== undefined && line.seed !== null ? { seed: Math.trunc(line.seed) } : {}),
          ...(line.sampling ? { sampling: line.sampling } : {}),
        }
        if (line.mode === 'custom') {
          const spk = resolveSpeaker(engine, line.speaker!)
          outLine.speaker = spk
          outLine.speakerLabel = line.speakerLabel?.trim() || spk
          if (line.instruct?.trim() && lineVariant.instruct) outLine.instruct = line.instruct.trim()
        } else if (line.mode === 'design') {
          outLine.instruct = line.instruct!.trim()
          outLine.speakerLabel = line.speakerLabel?.trim() || `Voice ${idx + 1}`
        } else if (line.mode === 'clone') {
          const refKey = line.voiceId ? `voice:${line.voiceId}` : `clip:${line.sourceClipId}`
          let refName = refMap.get(refKey)
          let refText = (line.refText ?? '').trim()
          let label = line.speakerLabel?.trim() || ''
          if (line.voiceId) {
            const voice = await c.store.getVoice(line.voiceId)
            if (!refText) refText = voice.refText
            if (!label) label = voice.name
            if (!refName) {
              refName = `ref_${refMap.size + 1}.wav`
              refMap.set(refKey, refName)
              inputs.push({ name: refName, bytes: await c.store.readVoiceSample(voice.id) })
              advisories.push(...cloneReferenceAdvisories(voice.metrics))
            }
          } else if (line.sourceClipId) {
            const clip = await c.store.getClip(input.sessionId, line.sourceClipId)
            if (!refText) refText = clip.text
            if (!label) label = clip.speakerLabel || clip.label
            if (!refName) {
              refName = `ref_${refMap.size + 1}.wav`
              refMap.set(refKey, refName)
              inputs.push({ name: refName, bytes: await c.store.readClipAudio(input.sessionId, clip.id, 'wav') })
              advisories.push(...cloneReferenceAdvisories(clip.metrics))
            }
          }
          if (!line.xVectorOnly && !refText) {
            throw new Error(`Line ${idx + 1}: clone reference has no transcript; provide refText or set xVectorOnly: true.`)
          }
          outLine.refAudio = refName
          if (refText) outLine.refText = refText
          outLine.xVectorOnly = Boolean(line.xVectorOnly)
          outLine.speakerLabel = label || `Clone ${idx + 1}`
        }
        payloadLines.push(outLine)
      }

      const sampling = { ...resolved.sampling, ...(input.sampling ?? {}) }

      return await runner.execute({
        workspaceId: c.workspaceId,
        sessionId: input.sessionId,
        operation: 'dialogue',
        engineLabel: engine.label,
        engineContainer: engine.engine,
        tool: 'dialogue',
        card: engine.card,
        label: `Synthesizing ${input.lines.length}-line dialogue`,
        stages,
        usedModelPaths: [...usedModelPaths],
        args: {
          variant: defaultVariant.id,
          lines: payloadLines,
          crossfadeMs: input.crossfadeMs ?? 0,
          ...(input.seed !== undefined && input.seed !== null ? { seed: Math.trunc(input.seed) } : {}),
          sampling,
          postprocess,
        },
        inputs,
        signal,
        onEnded: async (status, error) => {
          await c.store.updateSession(input.sessionId, (s) => ({ ...s, lastRunEnded: { status, error, at: Date.now() } }))
        },
        onDone: async (exec) => {
          const sceneFile = typeof exec.result.file === 'string' ? exec.result.file : 'scene.wav'
          const sceneBytes = exec.files[sceneFile]
          if (!sceneBytes) throw new Error('Dialogue engine did not return assembled scene audio.')
          const exportName = typeof exec.result.exportFile === 'string' ? exec.result.exportFile : null
          const exportBytes = exportName ? exec.files[exportName] : undefined
          const exportFormat = (exportName && postprocess.exportFormat && postprocess.exportFormat !== 'wav') ? postprocess.exportFormat : undefined
          const cues = Array.isArray(exec.result.cues) ? exec.result.cues as SoundDialogueCue[] : []
          const metrics = parseMetrics(exec.result.metrics, sceneBytes)
          const speakerNames = [...new Set(cues.map((cue) => cue.speaker))]
          const fullText = cues.map((cue) => `${cue.speaker}: ${cue.text}`).join('\n')

          const lineClips: SoundClip[] = []
          if (input.keepLineClips && Array.isArray(exec.result.lines)) {
            for (const item of exec.result.lines as Array<Record<string, unknown>>) {
              const lFile = typeof item.file === 'string' ? item.file : ''
              const lBytes = exec.files[lFile]
              const idx = typeof item.index === 'number' ? item.index : 0
              const cue = cues[idx]
              if (!lBytes || !cue) continue
              const savedLine = await c.store.addClip(input.sessionId, {
                label: `${cue.speaker}: ${cue.text.slice(0, 42)}`,
                operation: input.lines[idx]!.mode,
                engine: engine.id,
                variant: defaultVariant.id,
                text: cue.text,
                speakerLabel: cue.speaker,
                language: input.lines[idx]!.language ?? resolved.language.value,
                seed: typeof item.seed === 'number' ? item.seed : null,
                tags: [...(input.tags ?? []), 'dialogue-line'],
                recipe: {
                  engine: engine.id,
                  variant: defaultVariant.id,
                  mode: input.lines[idx]!.mode,
                  text: cue.text,
                  language: input.lines[idx]!.language ?? resolved.language.value,
                  speaker: input.lines[idx]!.speaker,
                  voiceId: input.lines[idx]!.voiceId ?? null,
                  instruct: input.lines[idx]!.instruct,
                  seed: typeof item.seed === 'number' ? item.seed : null,
                },
                metrics: parseMetrics(item.metrics, lBytes),
                wavBytes: lBytes,
                selectAsCurrent: false,
              })
              lineClips.push(savedLine.clip)
            }
          }

          const sceneAdded = await c.store.addClip(input.sessionId, {
            label: input.label?.trim() || `Dialogue (${speakerNames.slice(0, 3).join(', ')})`,
            operation: 'dialogue',
            engine: engine.id,
            variant: defaultVariant.id,
            text: fullText,
            speakerLabel: speakerNames.join(' & ') || 'Dialogue',
            language: 'Auto',
            seed: input.seed ?? null,
            tags: [...(input.tags ?? []), 'dialogue'],
            recipe: {
              engine: engine.id,
              variant: defaultVariant.id,
              mode: 'dialogue',
              text: fullText,
              dialogueLines: input.lines,
              crossfadeMs: input.crossfadeMs ?? 0,
              seed: input.seed ?? null,
              sampling,
              postprocess,
            },
            metrics,
            cues,
            wavBytes: sceneBytes,
            exportFile: exportBytes && exportFormat ? { format: exportFormat, bytes: exportBytes } : null,
            selectAsCurrent: true,
          })

          return { clip: sceneAdded.clip, lineClips, cues, advisories }
        },
      })
    },

    async processClip(input: SoundProcessInput, signal?: AbortSignal): Promise<SoundClip> {
      const c = await ctx()
      checkPostProcess(input.postprocess)
      const source = await c.store.getClip(input.sessionId, input.clipId)
      const wav = await c.store.readClipAudio(input.sessionId, input.clipId, 'wav')
      const engine = pickSoundEngine(c.catalog, source.engine)

      return await runner.execute({
        workspaceId: c.workspaceId,
        sessionId: input.sessionId,
        operation: 'process',
        engineLabel: engine.label,
        engineContainer: engine.engine,
        tool: 'postprocess',
        card: 'cpu',
        label: `Processing "${source.label}"`,
        stages: [],
        args: {
          op: 'process',
          input: 'source.wav',
          ...(input.trimStartSec !== undefined ? { trimStartSec: input.trimStartSec } : {}),
          ...(input.trimEndSec !== undefined ? { trimEndSec: input.trimEndSec } : {}),
          postprocess: input.postprocess,
        },
        inputs: [{ name: 'source.wav', bytes: wav }],
        signal,
        onDone: async (exec) => {
          const outName = typeof exec.result.file === 'string' ? exec.result.file : 'processed.wav'
          const outWav = exec.files[outName]
          if (!outWav) throw new Error('Audio processor did not produce output WAV.')
          const expName = typeof exec.result.exportFile === 'string' ? exec.result.exportFile : null
          const expBytes = expName ? exec.files[expName] : undefined
          const exportFormat = (expName && input.postprocess.exportFormat && input.postprocess.exportFormat !== 'wav')
            ? input.postprocess.exportFormat
            : undefined
          const added = await c.store.addClip(input.sessionId, {
            label: input.label?.trim() || `${source.label} (processed)`,
            operation: 'process',
            engine: source.engine,
            variant: source.variant,
            text: source.text,
            speakerLabel: source.speakerLabel,
            language: source.language,
            seed: source.seed,
            tags: [...new Set([...source.tags, 'processed'])],
            parentClipId: source.id,
            recipe: {
              ...source.recipe,
              mode: 'process',
              sourceClipId: source.id,
              trimStartSec: input.trimStartSec,
              trimEndSec: input.trimEndSec,
              postprocess: input.postprocess,
            },
            metrics: parseMetrics(exec.result.metrics, outWav),
            wavBytes: outWav,
            exportFile: expBytes && exportFormat ? { format: exportFormat, bytes: expBytes } : null,
            selectAsCurrent: true,
          })
          return added.clip
        },
      })
    },

    async stitchClips(input: SoundStitchInput, signal?: AbortSignal): Promise<SoundClip> {
      const c = await ctx()
      if (!input.clips.length) throw new Error('Select at least one clip to stitch.')
      const postprocess: SoundPostProcess = { normalize: 'lufs-16', ...(input.postprocess ?? {}) }
      checkPostProcess(postprocess)
      const engine = soundEnginesFrom(c.catalog)[0]!
      const inputs: { name: string; bytes: Uint8Array }[] = []
      const payloadClips: Record<string, unknown>[] = []
      const labels: string[] = []
      const texts: string[] = []

      for (const [idx, entry] of input.clips.entries()) {
        const clip = await c.store.getClip(input.sessionId, entry.clipId)
        const bytes = await c.store.readClipAudio(input.sessionId, entry.clipId, 'wav')
        const inName = `clip_${idx + 1}.wav`
        inputs.push({ name: inName, bytes })
        labels.push(clip.speakerLabel || clip.label)
        texts.push(clip.text)
        payloadClips.push({
          id: clip.id,
          input: inName,
          label: clip.speakerLabel || clip.label,
          text: clip.text,
          trimStartSec: entry.trimStartSec ?? 0,
          ...(entry.trimEndSec !== undefined ? { trimEndSec: entry.trimEndSec } : {}),
          pauseAfterMs: entry.pauseAfterMs ?? 250,
          gainDb: entry.gainDb ?? 0,
        })
      }

      return await runner.execute({
        workspaceId: c.workspaceId,
        sessionId: input.sessionId,
        operation: 'stitch',
        engineLabel: engine.label,
        engineContainer: engine.engine,
        tool: 'postprocess',
        card: 'cpu',
        label: `Stitching ${input.clips.length} clips`,
        stages: [],
        args: {
          op: 'stitch',
          clips: payloadClips,
          crossfadeMs: input.crossfadeMs ?? 0,
          postprocess,
        },
        inputs,
        signal,
        onDone: async (exec) => {
          const outName = typeof exec.result.file === 'string' ? exec.result.file : 'stitched.wav'
          const outWav = exec.files[outName]
          if (!outWav) throw new Error('Stitch did not produce output WAV.')
          const expName = typeof exec.result.exportFile === 'string' ? exec.result.exportFile : null
          const expBytes = expName ? exec.files[expName] : undefined
          const exportFormat = (expName && postprocess.exportFormat && postprocess.exportFormat !== 'wav') ? postprocess.exportFormat : undefined
          const cues = Array.isArray(exec.result.cues) ? exec.result.cues as SoundDialogueCue[] : undefined
          const added = await c.store.addClip(input.sessionId, {
            label: input.label?.trim() || `Stitched (${input.clips.length} clips)`,
            operation: 'stitch',
            engine: engine.id,
            variant: engine.defaultVariant,
            text: texts.join('\n'),
            speakerLabel: [...new Set(labels)].slice(0, 3).join(' + '),
            language: 'Auto',
            seed: null,
            tags: ['stitched'],
            recipe: {
              engine: engine.id,
              variant: engine.defaultVariant,
              mode: 'stitch',
              text: texts.join('\n'),
              sourceClipIds: input.clips.map((item) => item.clipId),
              crossfadeMs: input.crossfadeMs ?? 0,
              postprocess,
            },
            metrics: parseMetrics(exec.result.metrics, outWav),
            cues,
            wavBytes: outWav,
            exportFile: expBytes && exportFormat ? { format: exportFormat, bytes: expBytes } : null,
            selectAsCurrent: true,
          })
          return added.clip
        },
      })
    },

    async tokenizeCheck(input: { sessionId: string; clipId: string; tokenizerPath?: string | null }, signal?: AbortSignal): Promise<SoundClip> {
      const c = await ctx()
      const source = await c.store.getClip(input.sessionId, input.clipId)
      const wav = await c.store.readClipAudio(input.sessionId, input.clipId, 'wav')
      const engine = pickSoundEngine(c.catalog, source.engine)
      const stages = stagesForTokenize(engine, source.variant, input.tokenizerPath)
      const tokPath = input.tokenizerPath?.trim() || resolveVariant(engine, source.variant).defaultModels.tokenizer

      return await runner.execute({
        workspaceId: c.workspaceId,
        sessionId: input.sessionId,
        operation: 'tokenize',
        engineLabel: engine.label,
        engineContainer: engine.engine,
        tool: 'tokenize',
        card: engine.card,
        label: 'Inspecting 12Hz speech codec round-trip',
        stages,
        usedModelPaths: tokPath ? [tokPath] : [],
        args: { input: 'source.wav', ...(tokPath ? { tokenizerPath: tokPath } : {}) },
        inputs: [{ name: 'source.wav', bytes: wav }],
        signal,
        onDone: async (exec) => {
          const outName = typeof exec.result.file === 'string' ? exec.result.file : 'decoded.wav'
          const outWav = exec.files[outName]
          if (!outWav) throw new Error('Tokenizer did not return decoded WAV.')
          const added = await c.store.addClip(input.sessionId, {
            label: `${source.label} (12Hz codec round-trip)`,
            operation: 'tokenize',
            engine: engine.id,
            variant: source.variant,
            text: source.text,
            speakerLabel: source.speakerLabel,
            language: source.language,
            seed: null,
            tags: ['tokenizer-12hz'],
            parentClipId: source.id,
            recipe: {
              engine: engine.id,
              variant: source.variant,
              modelPath: tokPath ?? null,
              mode: 'tokenize',
              text: source.text,
              sourceClipId: source.id,
            },
            metrics: parseMetrics(exec.result.metrics, outWav),
            wavBytes: outWav,
            selectAsCurrent: true,
          })
          return added.clip
        },
      })
    },

    async rerunClip(input: { sessionId: string; clipId: string; mode: 'variation' | 'replay' }, signal?: AbortSignal) {
      const c = await ctx()
      const clip = await c.store.getClip(input.sessionId, input.clipId)
      const r = clip.recipe
      if (r.mode === 'dialogue' && r.dialogueLines?.length) {
        return await this.dialogue({
          sessionId: input.sessionId,
          label: input.mode === 'replay' ? `${clip.label} (replay)` : `${clip.label} (variation)`,
          engine: r.engine,
          variant: r.variant,
          lines: r.dialogueLines,
          crossfadeMs: r.crossfadeMs,
          seed: input.mode === 'replay' ? (r.seed ?? undefined) : undefined,
          sampling: r.sampling,
          postprocess: r.postprocess,
        }, signal)
      }
      if (r.mode === 'custom' || r.mode === 'design' || r.mode === 'clone' || r.mode === 'design-clone') {
        return await this.generate({
          sessionId: input.sessionId,
          engine: r.engine,
          variant: r.variant,
          modelPath: r.modelPath,
          mode: r.mode,
          text: r.text,
          language: r.language,
          speaker: r.speaker,
          instruct: r.instruct,
          voiceId: r.voiceId,
          sourceClipId: r.sourceClipId,
          refText: r.refText,
          xVectorOnly: r.xVectorOnly,
          seed: input.mode === 'replay' ? r.seed : undefined,
          designSeed: input.mode === 'replay' ? r.designSeed : undefined,
          sampling: r.sampling,
          postprocess: r.postprocess,
          label: input.mode === 'replay' ? `${clip.label} (replay)` : undefined,
        }, signal)
      }
      throw new Error(`Clips created by "${r.mode}" cannot be re-synthesized directly.`)
    },

    async uploadSessionAudio(input: {
      sessionId: string
      fileName: string
      bytes: Uint8Array
      origin: 'upload' | 'record'
      label?: string
      refText?: string
      language?: string
    }, signal?: AbortSignal): Promise<{ clip: SoundClip; advisories: string[] }> {
      const c = await ctx()
      await c.store.getSession(input.sessionId)
      const { wavBytes, metrics } = await normalizeUploadedAudio(c, input.sessionId, input.fileName, input.bytes, signal)
      const advisories = cloneReferenceAdvisories(metrics)
      const engine = soundEnginesFrom(c.catalog)[0]!
      const label = input.label?.trim() || input.fileName.replace(/\.[^.]+$/, '') || (input.origin === 'record' ? 'Mic recording' : 'Uploaded audio')
      const added = await c.store.addClip(input.sessionId, {
        label,
        operation: input.origin,
        engine: engine.id,
        variant: engine.defaultVariant,
        text: (input.refText ?? '').trim(),
        speakerLabel: input.origin === 'record' ? 'Mic recording' : 'Uploaded audio',
        language: input.language?.trim() || 'Auto',
        seed: null,
        tags: [input.origin],
        recipe: {
          engine: engine.id,
          variant: engine.defaultVariant,
          mode: input.origin,
          text: (input.refText ?? '').trim(),
          language: input.language?.trim() || 'Auto',
          refText: (input.refText ?? '').trim() || undefined,
        },
        metrics,
        wavBytes,
        selectAsCurrent: true,
      })
      return { clip: added.clip, advisories }
    },

    // --- Workspace Voice Bank -------------------------------------------------------------------

    async listVoices(): Promise<SoundVoice[]> {
      return await (await ctx()).store.listVoices()
    },

    async getVoice(voiceId: string): Promise<SoundVoice> {
      return await (await ctx()).store.getVoice(voiceId)
    },

    async saveVoiceFromClip(input: {
      sessionId: string
      clipId: string
      name: string
      description?: string
      refText?: string
      language?: string
      tags?: string[]
      notes?: string
    }): Promise<{ voice: SoundVoice; advisories: string[] }> {
      const c = await ctx()
      const clip = await c.store.getClip(input.sessionId, input.clipId)
      const wavBytes = await c.store.readClipAudio(input.sessionId, input.clipId, 'wav')
      const voice = await c.store.saveVoice({
        name: input.name,
        description: input.description ?? clip.recipe.instruct ?? clip.notes ?? '',
        origin: clip.operation === 'design' || clip.operation === 'design-clone'
          ? 'design'
          : clip.operation === 'record'
            ? 'record'
            : clip.operation === 'upload'
              ? 'upload'
              : 'clip',
        engine: clip.engine,
        refText: (input.refText ?? clip.text ?? clip.recipe.refText ?? '').trim(),
        designInstruct: clip.recipe.instruct,
        language: input.language ?? clip.language,
        tags: input.tags ?? clip.tags,
        notes: input.notes ?? clip.notes ?? '',
        metrics: clip.metrics,
        sourceSessionId: input.sessionId,
        sourceClipId: clip.id,
        wavBytes,
      })
      return { voice, advisories: cloneReferenceAdvisories(voice.metrics) }
    },

    async uploadVoice(input: {
      name: string
      description?: string
      origin: 'upload' | 'record'
      fileName: string
      bytes: Uint8Array
      refText?: string
      language?: string
      tags?: string[]
      notes?: string
    }, signal?: AbortSignal): Promise<{ voice: SoundVoice; advisories: string[] }> {
      const c = await ctx()
      const { wavBytes, metrics } = await normalizeUploadedAudio(c, `voice-upload-${newSoundId()}`, input.fileName, input.bytes, signal)
      const engine = soundEnginesFrom(c.catalog)[0]!
      const voice = await c.store.saveVoice({
        name: input.name,
        description: input.description ?? '',
        origin: input.origin,
        engine: engine.id,
        refText: (input.refText ?? '').trim(),
        language: input.language?.trim() || 'Auto',
        tags: input.tags,
        notes: input.notes,
        metrics,
        wavBytes,
      })
      return { voice, advisories: cloneReferenceAdvisories(metrics) }
    },

    async designVoiceToBank(input: {
      name: string
      instruct: string
      sampleText: string
      description?: string
      language?: string
      seed?: number | null
      tags?: string[]
      notes?: string
      engine?: string
      modelPath?: string | null
    }, signal?: AbortSignal): Promise<{ voice: SoundVoice; advisories: string[] }> {
      const c = await ctx()
      const bounds = defaultPolicyBounds(c.policies)
      const engine = pickSoundEngine(c.catalog, input.engine)
      const variant = resolveVariant(engine, '1.7b')
      const language = resolveLanguage(engine, input.language ?? 'Auto')
      validateGenerationRequest({
        engine,
        variant,
        mode: 'design',
        text: input.sampleText,
        instruct: input.instruct,
        hasReference: false,
        count: 1,
        maxTakes: bounds.maxTakes,
        maxTextChars: bounds.maxTextChars,
        maxInstructChars: bounds.maxInstructChars,
      })
      const modelPath = effectiveModelPath(variant, 'design', input.modelPath)
      const stages = stagesForGenerate({ engine, variantId: variant.id, mode: 'design', modelPath: input.modelPath })
      const jobSessionKey = `voice-bank-design`

      return await runner.execute({
        workspaceId: c.workspaceId,
        sessionId: jobSessionKey,
        operation: 'design',
        engineLabel: engine.label,
        engineContainer: engine.engine,
        tool: 'generate',
        card: engine.card,
        label: `Designing voice "${input.name.trim()}"`,
        stages,
        usedModelPaths: modelPath ? [modelPath] : [],
        args: {
          mode: 'design',
          variant: variant.id,
          ...(modelPath ? { modelPath } : {}),
          text: input.sampleText.trim(),
          language,
          instruct: input.instruct.trim(),
          count: 1,
          ...(input.seed !== undefined && input.seed !== null ? { seed: Math.trunc(input.seed) } : {}),
          postprocess: { normalize: 'peak', trimSilence: true },
        },
        inputs: [],
        signal,
        onDone: async (exec) => {
          const takes = Array.isArray(exec.result.takes) ? exec.result.takes as Array<Record<string, unknown>> : []
          const first = takes[0]
          const fileName = typeof first?.file === 'string' ? first.file : ''
          const wavBytes = exec.files[fileName]
          if (!wavBytes) throw new Error('Voice Design did not return audio.')
          const metrics = parseMetrics(first?.metrics, wavBytes)
          const voice = await c.store.saveVoice({
            name: input.name,
            description: input.description?.trim() || input.instruct.trim(),
            origin: 'design',
            engine: engine.id,
            refText: input.sampleText.trim(),
            designInstruct: input.instruct.trim(),
            language,
            tags: input.tags,
            notes: input.notes,
            metrics,
            wavBytes,
          })
          return { voice, advisories: cloneReferenceAdvisories(metrics) }
        },
      })
    },

    async updateVoice(voiceId: string, patch: { name?: string; description?: string; refText?: string; language?: string; tags?: string[]; notes?: string }): Promise<SoundVoice> {
      return await (await ctx()).store.updateVoice(voiceId, patch)
    },

    async deleteVoice(voiceId: string) {
      return await (await ctx()).store.deleteVoice(voiceId)
    },

    // --- Live & Cancellation --------------------------------------------------------------------

    async live(sessionId: string): Promise<SoundLiveJob | null> {
      const c = await ctx()
      return runner.live(c.workspaceId, sessionId)
    },

    async cancel(sessionId: string): Promise<{ cancelled: boolean }> {
      const c = await ctx()
      return { cancelled: runner.cancel(c.workspaceId, sessionId) }
    },

    async stopAll(): Promise<{ stopped: true }> {
      const c = await ctx()
      await runner.stopWorkspace(c.workspaceId)
      return { stopped: true }
    },

    async store(): Promise<SoundStore> {
      return (await ctx()).store
    },
  }
}

// Stop running Sound jobs whenever the active workspace is released or deleted (one registration per process).
const registered = processSingleton('sound.before-change', () => ({ done: false }))
if (!registered.done) {
  registered.done = true
  beforeWorkspaceChange((storeId) => soundRunner.stopWorkspace(storeId))
}

async function activeSoundWorkspace(): Promise<SoundWorkspaceContext> {
  const active = activeWorkspace()
  const fileStore: FileStore = activeFileStore()
  const workspaceId = active?.storeId ?? fileStore.key
  const [catalog, policies] = await Promise.all([readCatalog(), readPolicies()])
  return {
    workspaceId,
    store: createSoundStore(fileStore, soundLimitsFromPolicies(policies)),
    catalog,
    policies,
  }
}

export const soundService = createSoundService({
  workspace: activeSoundWorkspace,
  runner: soundRunner,
})
