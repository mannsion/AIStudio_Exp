import * as v from 'valibot'
import { engineRegistry } from '~/lib/engines'
import {
  defineTool, errorText, once, useConfiguredTool,
  type AgentTool, type AgentToolResult, type JsonValue,
} from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { soundFolderPage, soundSessionPage } from '../../contracts/paths'
import { SOUND_LIBRARY_TOOLSET, SOUND_MAKE_TOOLSET } from '../../contracts/targets'
import {
  SOUND_EXPORT_FORMATS, SOUND_NORMALIZE_MODES,
  type SoundClip, type SoundClipSummary, type SoundDialogueLineInput, type SoundExportFormat,
  type SoundNormalize, type SoundPostProcess, type SoundSampling, type SoundScopeConfig, type SoundVoice,
} from '../../contracts/types'
import { renderSoundEngineGuide } from '../../domain/prompting'
import { cloneReferenceAdvisories } from '../../domain/validation'
import type { SoundScopeTarget, SoundService } from '../service'
import { soundServiceLoader } from './profile'

/**
 * Bit's Sound toolsets (`sound-make` for sessions and `sound-library` for Home/Folders/Voices).
 * Every tool calls the exact same `SoundService` methods as the Studio UI and returns structured,
 * playable clip/voice metadata so the Sound Bit dock renders interactive inline waveform players
 * right inside Bit's replies.
 */

const normalizeSchema = v.optional(v.picklist(SOUND_NORMALIZE_MODES as [SoundNormalize, ...SoundNormalize[]]))
const exportFormatSchema = v.optional(v.picklist(SOUND_EXPORT_FORMATS as [SoundExportFormat, ...SoundExportFormat[]]))

const samplingSchema = v.optional(v.object({
  doSample: v.optional(v.boolean()),
  temperature: v.optional(v.number()),
  topK: v.optional(v.number()),
  topP: v.optional(v.number()),
  repetitionPenalty: v.optional(v.number()),
  subtalkerDoSample: v.optional(v.boolean()),
  subtalkerTopK: v.optional(v.number()),
  subtalkerTopP: v.optional(v.number()),
  subtalkerTemperature: v.optional(v.number()),
  maxNewTokens: v.optional(v.number()),
  nonStreamingMode: v.optional(v.boolean()),
}))

const postprocessSchema = v.optional(v.object({
  normalize: normalizeSchema,
  trimSilence: v.optional(v.boolean()),
  speed: v.optional(v.number()),
  fadeInMs: v.optional(v.number()),
  fadeOutMs: v.optional(v.number()),
  exportFormat: exportFormatSchema,
}))

const saveVoiceSchema = v.optional(v.object({
  name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
  description: v.optional(v.pipe(v.string(), v.maxLength(600))),
  tags: v.optional(v.array(v.string())),
  notes: v.optional(v.pipe(v.string(), v.maxLength(2000))),
}))

const setupPatchSchema = v.object({
  engine: v.optional(v.string()),
  variant: v.optional(v.string()),
  model: v.optional(v.nullable(v.string())),
  mode: v.optional(v.picklist(['custom', 'design', 'clone', 'design-clone'])),
  language: v.optional(v.string()),
  speaker: v.optional(v.string()),
  voiceId: v.optional(v.nullable(v.string())),
  instruct: v.optional(v.string()),
  normalize: normalizeSchema,
  trimSilence: v.optional(v.boolean()),
  sampling: samplingSchema,
})

function clipPlayCard(clip: SoundClip | SoundClipSummary): JsonValue {
  const full = 'recipe' in clip ? clip : null
  return {
    id: clip.id,
    sessionId: clip.sessionId,
    label: clip.label,
    operation: clip.operation,
    engine: clip.engine,
    variant: clip.variant,
    speakerLabel: clip.speakerLabel,
    language: clip.language,
    seconds: clip.seconds,
    lufs: clip.lufs,
    peakDbfs: clip.peakDbfs,
    clippedSamples: clip.clippedSamples,
    seed: clip.seed,
    kept: clip.kept,
    text: clip.text.slice(0, 240),
    peaks: clip.peaks,
    audioUrl: `/api/sound/sessions/${encodeURIComponent(clip.sessionId)}/clips/${encodeURIComponent(clip.id)}/file`,
    ...(clip.exportFormat ? { exportFormat: clip.exportFormat, exportUrl: `/api/sound/sessions/${encodeURIComponent(clip.sessionId)}/clips/${encodeURIComponent(clip.id)}/file?format=${clip.exportFormat}&download=1` } : {}),
    ...(full?.cues?.length ? { cues: full.cues as unknown as JsonValue } : {}),
  }
}

function voiceCard(voice: SoundVoice): JsonValue {
  return {
    id: voice.id,
    name: voice.name,
    origin: voice.origin,
    engine: voice.engine,
    language: voice.language,
    description: voice.description,
    refText: voice.refText,
    seconds: voice.metrics.seconds,
    lufs: voice.metrics.lufs,
    peakDbfs: voice.metrics.peakDbfs,
    peaks: voice.metrics.peaks,
    tags: voice.tags,
    notes: voice.notes,
    sampleUrl: `/api/sound/voices/${encodeURIComponent(voice.id)}/sample`,
    advisories: cloneReferenceAdvisories(voice.metrics),
  }
}

function registrar(context: ToolsetContext, toolsetId: string, describe: (name: string) => string) {
  return <T extends v.GenericSchema>(definition: Omit<AgentTool<T>, 'description'>) =>
    useConfiguredTool(context, toolsetId, defineTool<T>({
      ...definition,
      description: describe(definition.name),
      run: (call) => once(context, call.toolCallId, async (): Promise<AgentToolResult> => {
        try {
          return await definition.run(call)
        } catch (error) {
          context.signal.throwIfAborted()
          return { output: { ok: false, error: errorText(error) } }
        }
      }),
    }))
}

async function renderToolsetEngineGuide(context: ToolsetContext, getService: () => Promise<SoundService>): Promise<string> {
  const engines = engineRegistry(context.catalog).sound
  const active = engines[0]
  if (!active) return ''
  const status = await (await getService()).engineStatus(active.id).catch(() => null)
  return renderSoundEngineGuide(active, context.docs, status?.installed ?? [])
}

/** Toolset for Bit inside a Sound › Make session (`toolsets/sound-make`). */
export function createSoundMakeToolset(getService: () => Promise<SoundService> = soundServiceLoader): Toolset {
  const doc = `toolsets/${SOUND_MAKE_TOOLSET}`
  return {
    id: SOUND_MAKE_TOOLSET,
    instructions: async (context) => {
      const engine_guide = await renderToolsetEngineGuide(context, getService)
      return context.docs.render(doc, 'Instructions', { engine_guide })
    },
    register(context) {
      const sessionId = context.subject.id
      const describe = (name: string) => context.docs.render(doc, `Tool: ${name}`, {})
      const tool = registrar(context, SOUND_MAKE_TOOLSET, describe)

      const runWithActivity = async <T>(kind: string, label: string, fn: () => Promise<T>): Promise<T> => {
        const actId = context.record({ kind, label, status: 'running', detail: null, imageId: null })
        try {
          const out = await fn()
          context.update(actId, { status: 'done' })
          return out
        } catch (error) {
          context.update(actId, { status: context.signal.aborted ? 'cancelled' : 'failed', detail: errorText(error) })
          throw error
        }
      }

      // 1. generate_custom_voice
      tool({
        name: 'generate_custom_voice',
        aliases: { text: ['line', 'script', 'words'], instruct: ['direction', 'emotion', 'style'], speaker: ['voice'] },
        input: v.object({
          text: v.pipe(v.string(), v.trim(), v.minLength(1)),
          speaker: v.pipe(v.string(), v.trim(), v.minLength(1)),
          instruct: v.optional(v.string()),
          language: v.optional(v.string()),
          variant: v.optional(v.string()),
          modelPath: v.optional(v.nullable(v.string())),
          count: v.optional(v.number()),
          seed: v.optional(v.nullable(v.number())),
          sampling: samplingSchema,
          postprocess: postprocessSchema,
          label: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const res = await runWithActivity('sound-generate', `CustomVoice (${data.speaker})`, () =>
            svc.generate({
              sessionId,
              mode: 'custom',
              text: data.text,
              speaker: data.speaker,
              instruct: data.instruct,
              language: data.language,
              variant: data.variant,
              modelPath: data.modelPath,
              count: data.count,
              seed: data.seed,
              sampling: data.sampling as SoundSampling | undefined,
              postprocess: data.postprocess as SoundPostProcess | undefined,
              label: data.label,
              tags: data.tags,
            }, context.signal))
          return {
            output: {
              ok: true,
              mode: 'custom',
              clips: res.clips.map(clipPlayCard),
              ...(res.vramPeakGb !== undefined ? { vramPeakGb: res.vramPeakGb } : {}),
            },
          }
        },
      })

      // 2. design_voice
      tool({
        name: 'design_voice',
        aliases: { text: ['line', 'script', 'sample_text'], instruct: ['voice_description', 'description', 'prompt'], save_voice: ['saveVoice'] },
        input: v.object({
          text: v.pipe(v.string(), v.trim(), v.minLength(1)),
          instruct: v.pipe(v.string(), v.trim(), v.minLength(1)),
          language: v.optional(v.string()),
          modelPath: v.optional(v.nullable(v.string())),
          count: v.optional(v.number()),
          seed: v.optional(v.nullable(v.number())),
          sampling: samplingSchema,
          postprocess: postprocessSchema,
          label: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
          save_voice: saveVoiceSchema,
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const res = await runWithActivity('sound-design', `Voice Design${data.save_voice ? ` → ${data.save_voice.name}` : ''}`, () =>
            svc.generate({
              sessionId,
              mode: 'design',
              variant: '1.7b',
              text: data.text,
              instruct: data.instruct,
              language: data.language,
              modelPath: data.modelPath,
              count: data.count,
              seed: data.seed,
              sampling: data.sampling as SoundSampling | undefined,
              postprocess: data.postprocess as SoundPostProcess | undefined,
              label: data.label,
              tags: data.tags,
              saveVoice: data.save_voice ?? null,
            }, context.signal))
          return {
            output: {
              ok: true,
              mode: 'design',
              clips: res.clips.map(clipPlayCard),
              ...(res.savedVoice ? { savedVoice: voiceCard(res.savedVoice) } : {}),
            },
          }
        },
      })

      // 3. clone_voice
      tool({
        name: 'clone_voice',
        aliases: { text: ['line', 'script'], voiceId: ['voice_id', 'voice'], sourceClipId: ['source_clip_id', 'clip_id'], refText: ['ref_text', 'transcript'], xVectorOnly: ['x_vector_only'] },
        input: v.object({
          text: v.pipe(v.string(), v.trim(), v.minLength(1)),
          texts: v.optional(v.array(v.string())),
          voiceId: v.optional(v.nullable(v.string())),
          sourceClipId: v.optional(v.nullable(v.string())),
          refText: v.optional(v.string()),
          xVectorOnly: v.optional(v.boolean()),
          language: v.optional(v.string()),
          variant: v.optional(v.string()),
          modelPath: v.optional(v.nullable(v.string())),
          count: v.optional(v.number()),
          seed: v.optional(v.nullable(v.number())),
          sampling: samplingSchema,
          postprocess: postprocessSchema,
          label: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const res = await runWithActivity('sound-clone', 'Cloning voice', () =>
            svc.generate({
              sessionId,
              mode: 'clone',
              text: data.text,
              texts: data.texts,
              voiceId: data.voiceId ?? null,
              sourceClipId: data.sourceClipId ?? null,
              refText: data.refText,
              xVectorOnly: data.xVectorOnly,
              language: data.language,
              variant: data.variant,
              modelPath: data.modelPath,
              count: data.count,
              seed: data.seed,
              sampling: data.sampling as SoundSampling | undefined,
              postprocess: data.postprocess as SoundPostProcess | undefined,
              label: data.label,
              tags: data.tags,
            }, context.signal))
          return {
            output: {
              ok: true,
              mode: 'clone',
              clips: res.clips.map(clipPlayCard),
              advisories: res.advisories,
            },
          }
        },
      })

      // 4. design_and_clone
      tool({
        name: 'design_and_clone',
        aliases: { instruct: ['voice_description', 'description'], refText: ['ref_text', 'audition_line'], save_voice: ['saveVoice'] },
        input: v.object({
          instruct: v.pipe(v.string(), v.trim(), v.minLength(1)),
          refText: v.pipe(v.string(), v.trim(), v.minLength(1)),
          texts: v.pipe(v.array(v.pipe(v.string(), v.trim(), v.minLength(1))), v.minLength(1), v.maxLength(16)),
          language: v.optional(v.string()),
          refLanguage: v.optional(v.string()),
          xVectorOnly: v.optional(v.boolean()),
          designSeed: v.optional(v.nullable(v.number())),
          seed: v.optional(v.nullable(v.number())),
          sampling: samplingSchema,
          postprocess: postprocessSchema,
          label: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
          save_voice: saveVoiceSchema,
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const res = await runWithActivity('sound-design-clone', `Design → Clone (${data.texts.length} line${data.texts.length === 1 ? '' : 's'})`, () =>
            svc.generate({
              sessionId,
              mode: 'design-clone',
              variant: '1.7b',
              text: data.texts[0]!,
              texts: data.texts,
              instruct: data.instruct,
              refText: data.refText,
              refLanguage: data.refLanguage,
              language: data.language,
              xVectorOnly: data.xVectorOnly,
              designSeed: data.designSeed,
              seed: data.seed,
              sampling: data.sampling as SoundSampling | undefined,
              postprocess: data.postprocess as SoundPostProcess | undefined,
              label: data.label,
              tags: data.tags,
              saveVoice: data.save_voice ?? null,
            }, context.signal))
          return {
            output: {
              ok: true,
              mode: 'design-clone',
              clips: res.clips.map(clipPlayCard),
              ...(res.savedVoice ? { savedVoice: voiceCard(res.savedVoice) } : {}),
            },
          }
        },
      })

      // 5. generate_dialogue
      tool({
        name: 'generate_dialogue',
        aliases: { keepLineClips: ['keep_line_clips'], crossfadeMs: ['crossfade_ms'] },
        input: v.object({
          label: v.optional(v.string()),
          variant: v.optional(v.string()),
          lines: v.pipe(v.array(v.object({
            id: v.optional(v.string()),
            speakerLabel: v.optional(v.string()),
            mode: v.picklist(['custom', 'design', 'clone']),
            variant: v.optional(v.string()),
            modelPath: v.optional(v.nullable(v.string())),
            text: v.pipe(v.string(), v.trim(), v.minLength(1)),
            language: v.optional(v.string()),
            speaker: v.optional(v.string()),
            instruct: v.optional(v.string()),
            voiceId: v.optional(v.nullable(v.string())),
            sourceClipId: v.optional(v.nullable(v.string())),
            refText: v.optional(v.string()),
            xVectorOnly: v.optional(v.boolean()),
            pauseAfterMs: v.optional(v.number()),
            gainDb: v.optional(v.number()),
            seed: v.optional(v.nullable(v.number())),
            sampling: samplingSchema,
          })), v.minLength(1)),
          crossfadeMs: v.optional(v.number()),
          seed: v.optional(v.nullable(v.number())),
          sampling: samplingSchema,
          postprocess: postprocessSchema,
          keepLineClips: v.optional(v.boolean()),
          tags: v.optional(v.array(v.string())),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const res = await runWithActivity('sound-dialogue', `Dialogue (${data.lines.length} lines)`, () =>
            svc.dialogue({
              sessionId,
              label: data.label,
              variant: data.variant,
              lines: data.lines as SoundDialogueLineInput[],
              crossfadeMs: data.crossfadeMs,
              seed: data.seed,
              sampling: data.sampling as SoundSampling | undefined,
              postprocess: data.postprocess as SoundPostProcess | undefined,
              keepLineClips: data.keepLineClips,
              tags: data.tags,
            }, context.signal))
          return {
            output: {
              ok: true,
              mode: 'dialogue',
              clips: [clipPlayCard(res.clip)],
              lineClipIds: res.lineClips.map((c) => c.id),
              cues: res.cues as unknown as JsonValue,
              advisories: res.advisories,
            },
          }
        },
      })

      // 6. stitch_clips
      tool({
        name: 'stitch_clips',
        aliases: { crossfadeMs: ['crossfade_ms'] },
        input: v.object({
          label: v.optional(v.string()),
          clips: v.pipe(v.array(v.object({
            clipId: v.pipe(v.string(), v.trim(), v.minLength(1)),
            trimStartSec: v.optional(v.number()),
            trimEndSec: v.optional(v.number()),
            pauseAfterMs: v.optional(v.number()),
            gainDb: v.optional(v.number()),
          })), v.minLength(1)),
          crossfadeMs: v.optional(v.number()),
          postprocess: postprocessSchema,
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const clip = await runWithActivity('sound-stitch', `Stitching ${data.clips.length} clips`, () =>
            svc.stitchClips({
              sessionId,
              label: data.label,
              clips: data.clips,
              crossfadeMs: data.crossfadeMs,
              postprocess: data.postprocess as SoundPostProcess | undefined,
            }, context.signal))
          return { output: { ok: true, clips: [clipPlayCard(clip)] } }
        },
      })

      // 7. process_clip
      tool({
        name: 'process_clip',
        aliases: { clipId: ['clip_id', 'id'], trimStartSec: ['trim_start_sec'], trimEndSec: ['trim_end_sec'] },
        input: v.object({
          clipId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          label: v.optional(v.string()),
          trimStartSec: v.optional(v.number()),
          trimEndSec: v.optional(v.number()),
          normalize: normalizeSchema,
          trimSilence: v.optional(v.boolean()),
          speed: v.optional(v.number()),
          fadeInMs: v.optional(v.number()),
          fadeOutMs: v.optional(v.number()),
          exportFormat: exportFormatSchema,
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const clip = await runWithActivity('sound-process', 'Post-processing clip', () =>
            svc.processClip({
              sessionId,
              clipId: data.clipId,
              label: data.label,
              trimStartSec: data.trimStartSec,
              trimEndSec: data.trimEndSec,
              postprocess: {
                normalize: data.normalize,
                trimSilence: data.trimSilence,
                speed: data.speed,
                fadeInMs: data.fadeInMs,
                fadeOutMs: data.fadeOutMs,
                exportFormat: data.exportFormat,
              },
            }, context.signal))
          return { output: { ok: true, clips: [clipPlayCard(clip)] } }
        },
      })

      // 8. inspect_clip
      tool({
        name: 'inspect_clip',
        aliases: { clipId: ['clip_id', 'id'] },
        input: v.object({ clipId: v.pipe(v.string(), v.trim(), v.minLength(1)) }),
        run: async ({ data }) => {
          const svc = await getService()
          const clip = await svc.getClip(sessionId, data.clipId)
          return {
            output: {
              ok: true,
              clip: clipPlayCard(clip),
              metrics: clip.metrics as unknown as JsonValue,
              recipe: clip.recipe as unknown as JsonValue,
              notes: clip.notes ?? '',
              advisories: cloneReferenceAdvisories(clip.metrics),
            },
          }
        },
      })

      // 9. find_clips
      tool({
        name: 'find_clips',
        input: v.object({
          query: v.optional(v.string()),
          operation: v.optional(v.string()),
          keptOnly: v.optional(v.boolean()),
          limit: v.optional(v.number()),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          let clips = await svc.listClips(sessionId)
          if (data.keptOnly) clips = clips.filter((c) => c.kept)
          if (data.operation) clips = clips.filter((c) => c.operation === data.operation)
          if (data.query?.trim()) {
            const q = data.query.trim().toLowerCase()
            clips = clips.filter((c) =>
              c.label.toLowerCase().includes(q)
              || c.text.toLowerCase().includes(q)
              || c.speakerLabel.toLowerCase().includes(q)
              || c.tags.some((t) => t.toLowerCase().includes(q)))
          }
          const limited = clips.slice(0, Math.max(1, Math.min(40, data.limit ?? 20)))
          return { output: { ok: true, total: clips.length, clips: limited.map(clipPlayCard) } }
        },
      })

      // 10. select_clip
      tool({
        name: 'select_clip',
        aliases: { clipId: ['clip_id', 'id'] },
        input: v.object({
          clipId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          makeCurrent: v.optional(v.boolean()),
          kept: v.optional(v.boolean()),
          label: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
          notes: v.optional(v.string()),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          if (data.makeCurrent !== false) await svc.selectClip(sessionId, data.clipId)
          let clip = await svc.getClip(sessionId, data.clipId)
          if (data.kept !== undefined || data.label !== undefined || data.tags !== undefined || data.notes !== undefined) {
            clip = await svc.updateClip(sessionId, data.clipId, {
              kept: data.kept,
              label: data.label,
              tags: data.tags,
              notes: data.notes,
            })
          }
          return { output: { ok: true, clip: clipPlayCard(clip) } }
        },
      })

      // 11. delete_clips
      tool({
        name: 'delete_clips',
        aliases: { clipIds: ['clip_ids', 'ids'] },
        input: v.object({ clipIds: v.pipe(v.array(v.pipe(v.string(), v.trim(), v.minLength(1))), v.minLength(1)) }),
        run: async ({ data }) => {
          const svc = await getService()
          const res = await svc.deleteClips(sessionId, data.clipIds)
          return { output: { ok: true, deleted: res.deleted, remaining: res.session.clipCount } }
        },
      })

      // 12. voices
      tool({
        name: 'voices',
        aliases: { voiceId: ['voice_id', 'id'] },
        input: v.object({ voiceId: v.optional(v.string()) }),
        run: async ({ data }): Promise<AgentToolResult> => {
          const svc = await getService()
          if (data.voiceId?.trim()) {
            const voice = await svc.getVoice(data.voiceId.trim())
            return { output: { ok: true, voice: voiceCard(voice) } }
          }
          const list = await svc.listVoices()
          return { output: { ok: true, count: list.length, voices: list.map(voiceCard) } }
        },
      })

      // 13. save_voice
      tool({
        name: 'save_voice',
        aliases: { clipId: ['clip_id'], refText: ['ref_text', 'transcript'] },
        input: v.object({
          clipId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
          description: v.optional(v.string()),
          refText: v.optional(v.string()),
          language: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
          notes: v.optional(v.string()),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const res = await svc.saveVoiceFromClip({
            sessionId,
            clipId: data.clipId,
            name: data.name,
            description: data.description,
            refText: data.refText,
            language: data.language,
            tags: data.tags,
            notes: data.notes,
          })
          return { output: { ok: true, voice: voiceCard(res.voice), advisories: res.advisories } }
        },
      })

      // 14. update_voice
      tool({
        name: 'update_voice',
        aliases: { voiceId: ['voice_id', 'id'], refText: ['ref_text', 'transcript'] },
        input: v.object({
          voiceId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          name: v.optional(v.string()),
          description: v.optional(v.string()),
          refText: v.optional(v.string()),
          language: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
          notes: v.optional(v.string()),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const voice = await svc.updateVoice(data.voiceId, {
            name: data.name,
            description: data.description,
            refText: data.refText,
            language: data.language,
            tags: data.tags,
            notes: data.notes,
          })
          return { output: { ok: true, voice: voiceCard(voice) } }
        },
      })

      // 15. delete_voice
      tool({
        name: 'delete_voice',
        aliases: { voiceId: ['voice_id', 'id'] },
        input: v.object({ voiceId: v.pipe(v.string(), v.trim(), v.minLength(1)) }),
        run: async ({ data }) => {
          const svc = await getService()
          await svc.deleteVoice(data.voiceId)
          return { output: { ok: true, deleted: data.voiceId } }
        },
      })

      // 16. engines
      tool({
        name: 'engines',
        input: v.object({}),
        run: async () => {
          const svc = await getService()
          const [engines, statuses] = await Promise.all([svc.engines(), svc.engineStatuses()])
          return {
            output: {
              ok: true,
              engines: engines.map((engine) => {
                const status = statuses.find((s) => s.engineId === engine.id)
                return {
                  id: engine.id,
                  label: engine.label,
                  sampleRate: engine.sampleRate,
                  variants: engine.variants.map((variant) => ({
                    id: variant.id,
                    label: variant.label,
                    vramGb: variant.vramGb,
                    modes: [...variant.modes],
                    instruct: variant.instruct,
                  })),
                  speakers: engine.speakers.map((s) => ({ id: s.id, nativeLanguage: s.nativeLanguage, dialect: s.dialect ?? null, description: s.description })),
                  languages: [...engine.languages],
                  installedWeightroomModels: (status?.installed ?? []) as unknown as JsonValue,
                  stages: (status?.stages ?? {}) as unknown as JsonValue,
                }
              }),
            },
          }
        },
      })

      // 17. set_setup
      tool({
        name: 'set_setup',
        input: setupPatchSchema,
        run: async ({ data }) => {
          const svc = await getService()
          const current = await svc.scopeView({ kind: 'session', sessionId })
          const merged: SoundScopeConfig = {
            ...current.own,
            ...data,
            ...(data.sampling ? { sampling: { ...(current.own.sampling ?? {}), ...data.sampling } } : {}),
          }
          const next = await svc.setScopeSetup({ kind: 'session', sessionId }, merged)
          return { output: { ok: true, resolved: next.resolved as unknown as JsonValue } }
        },
      })

      // 18. set_rules
      tool({
        name: 'set_rules',
        input: v.object({ rules: v.array(v.string()) }),
        run: async ({ data }) => {
          const svc = await getService()
          const next = await svc.setScopeRules({ kind: 'session', sessionId }, data.rules)
          return { output: { ok: true, activeRules: next.resolved.activeRules } }
        },
      })

      // 19. tokenize_check
      tool({
        name: 'tokenize_check',
        aliases: { clipId: ['clip_id', 'id'] },
        input: v.object({
          clipId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          tokenizerPath: v.optional(v.nullable(v.string())),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const clip = await runWithActivity('sound-tokenize', '12Hz speech tokenizer round-trip', () =>
            svc.tokenizeCheck({ sessionId, clipId: data.clipId, tokenizerPath: data.tokenizerPath }, context.signal))
          return {
            output: {
              ok: true,
              clips: [clipPlayCard(clip)],
              frames: clip.metrics.frames ?? null,
              codebooks: clip.metrics.codebooks ?? null,
              frameRateHz: clip.metrics.frameRateHz ?? null,
            },
          }
        },
      })
    },
  }
}

/** Toolset for Bit on Sound Home, Sound › Make folders, and the Workspace Voice Bank (`toolsets/sound-library`). */
export function createSoundLibraryToolset(getService: () => Promise<SoundService> = soundServiceLoader): Toolset {
  const doc = `toolsets/${SOUND_LIBRARY_TOOLSET}`
  return {
    id: SOUND_LIBRARY_TOOLSET,
    instructions: async (context) => {
      const engine_guide = await renderToolsetEngineGuide(context, getService)
      return context.docs.render(doc, 'Instructions', { engine_guide })
    },
    register(context) {
      const describe = (name: string) => context.docs.render(doc, `Tool: ${name}`, {})
      const tool = registrar(context, SOUND_LIBRARY_TOOLSET, describe)

      tool({
        name: 'create_session',
        input: v.object({
          name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
          concept: v.optional(v.string()),
          description: v.optional(v.string()),
          folder: v.optional(v.nullable(v.string())),
          setup: v.optional(setupPatchSchema),
          rules: v.optional(v.array(v.string())),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const session = await svc.createSession({
            name: data.name,
            concept: data.concept,
            description: data.description,
            folder: data.folder ?? null,
            setup: data.setup as SoundScopeConfig | undefined,
            rules: data.rules,
          })
          return { output: { ok: true, id: session.id, name: session.name, href: soundSessionPage(session.id) } }
        },
      })

      tool({
        name: 'delete_session',
        aliases: { sessionId: ['session_id', 'id'] },
        input: v.object({ sessionId: v.pipe(v.string(), v.trim(), v.minLength(1)) }),
        run: async ({ data }) => {
          await (await getService()).deleteSession(data.sessionId)
          return { output: { ok: true, deleted: data.sessionId } }
        },
      })

      tool({
        name: 'move_session',
        aliases: { sessionId: ['session_id', 'id'], folderId: ['folder_id', 'folder'] },
        input: v.object({
          sessionId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          folderId: v.nullable(v.string()),
        }),
        run: async ({ data }) => {
          const updated = await (await getService()).updateSession(data.sessionId, { folder: data.folderId })
          return { output: { ok: true, id: updated.id, folder: updated.folder } }
        },
      })

      tool({
        name: 'create_folder',
        input: v.object({
          name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
          description: v.optional(v.string()),
          parent: v.optional(v.nullable(v.string())),
          setup: v.optional(setupPatchSchema),
          rules: v.optional(v.array(v.string())),
        }),
        run: async ({ data }) => {
          const folder = await (await getService()).createFolder({
            name: data.name,
            description: data.description,
            parent: data.parent ?? null,
            setup: data.setup as SoundScopeConfig | undefined,
            rules: data.rules,
          })
          return { output: { ok: true, id: folder.id, name: folder.name, href: soundFolderPage(folder.id) } }
        },
      })

      tool({
        name: 'update_folder',
        aliases: { folderId: ['folder_id', 'id'] },
        input: v.object({
          folderId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          name: v.optional(v.string()),
          description: v.optional(v.string()),
          parent: v.optional(v.nullable(v.string())),
        }),
        run: async ({ data }) => {
          const folder = await (await getService()).updateFolder(data.folderId, {
            name: data.name,
            description: data.description,
            parent: data.parent,
          })
          return { output: { ok: true, id: folder.id, name: folder.name } }
        },
      })

      tool({
        name: 'delete_folder',
        aliases: { folderId: ['folder_id', 'id'] },
        input: v.object({ folderId: v.pipe(v.string(), v.trim(), v.minLength(1)) }),
        run: async ({ data }) => {
          const res = await (await getService()).deleteFolder(data.folderId)
          return { output: { ok: true, deleted: res.deleted, movedTo: res.movedTo } }
        },
      })

      tool({
        name: 'set_setup',
        input: v.object({
          scope: v.picklist(['library', 'folder', 'session']),
          targetId: v.optional(v.string()),
          setup: setupPatchSchema,
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const target: SoundScopeTarget = data.scope === 'library'
            ? { kind: 'library' }
            : data.scope === 'folder'
              ? { kind: 'folder', folderId: data.targetId ?? '' }
              : { kind: 'session', sessionId: data.targetId ?? '' }
          const current = await svc.scopeView(target)
          const merged: SoundScopeConfig = { ...current.own, ...(data.setup as SoundScopeConfig) }
          const next = await svc.setScopeSetup(target, merged)
          return { output: { ok: true, resolved: next.resolved as unknown as JsonValue } }
        },
      })

      tool({
        name: 'set_rules',
        input: v.object({
          scope: v.picklist(['library', 'folder', 'session']),
          targetId: v.optional(v.string()),
          rules: v.array(v.string()),
        }),
        run: async ({ data }) => {
          const svc = await getService()
          const target: SoundScopeTarget = data.scope === 'library'
            ? { kind: 'library' }
            : data.scope === 'folder'
              ? { kind: 'folder', folderId: data.targetId ?? '' }
              : { kind: 'session', sessionId: data.targetId ?? '' }
          const next = await svc.setScopeRules(target, data.rules)
          return { output: { ok: true, activeRules: next.resolved.activeRules } }
        },
      })

      tool({
        name: 'engines',
        input: v.object({}),
        run: async () => {
          const svc = await getService()
          const [engines, statuses] = await Promise.all([svc.engines(), svc.engineStatuses()])
          return {
            output: {
              ok: true,
              engines: engines.map((e) => ({
                id: e.id,
                label: e.label,
                variants: e.variants.map((vr) => ({ id: vr.id, label: vr.label, modes: [...vr.modes], instruct: vr.instruct })),
                speakers: e.speakers.map((s) => s.id),
                languages: [...e.languages],
                installedWeightroomModels: (statuses.find((s) => s.engineId === e.id)?.installed ?? []) as unknown as JsonValue,
              })),
            },
          }
        },
      })

      tool({
        name: 'voices',
        aliases: { voiceId: ['voice_id', 'id'] },
        input: v.object({ voiceId: v.optional(v.string()) }),
        run: async ({ data }): Promise<AgentToolResult> => {
          const svc = await getService()
          if (data.voiceId?.trim()) return { output: { ok: true, voice: voiceCard(await svc.getVoice(data.voiceId.trim())) } }
          const list = await svc.listVoices()
          return { output: { ok: true, count: list.length, voices: list.map(voiceCard) } }
        },
      })

      tool({
        name: 'design_voice',
        aliases: { sampleText: ['sample_text', 'text'], instruct: ['voice_description', 'prompt'] },
        input: v.object({
          name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
          instruct: v.pipe(v.string(), v.trim(), v.minLength(1)),
          sampleText: v.pipe(v.string(), v.trim(), v.minLength(1)),
          description: v.optional(v.string()),
          language: v.optional(v.string()),
          seed: v.optional(v.nullable(v.number())),
          tags: v.optional(v.array(v.string())),
          notes: v.optional(v.string()),
        }),
        run: async ({ data }) => {
          const act = context.record({ kind: 'sound-design-voice', label: `Designing voice "${data.name}"`, status: 'running', detail: null, imageId: null })
          try {
            const res = await (await getService()).designVoiceToBank({
              name: data.name,
              instruct: data.instruct,
              sampleText: data.sampleText,
              description: data.description,
              language: data.language,
              seed: data.seed,
              tags: data.tags,
              notes: data.notes,
            }, context.signal)
            context.update(act, { status: 'done' })
            return { output: { ok: true, voice: voiceCard(res.voice), advisories: res.advisories } }
          } catch (error) {
            context.update(act, { status: context.signal.aborted ? 'cancelled' : 'failed', detail: errorText(error) })
            throw error
          }
        },
      })

      tool({
        name: 'update_voice',
        aliases: { voiceId: ['voice_id', 'id'], refText: ['ref_text', 'transcript'] },
        input: v.object({
          voiceId: v.pipe(v.string(), v.trim(), v.minLength(1)),
          name: v.optional(v.string()),
          description: v.optional(v.string()),
          refText: v.optional(v.string()),
          language: v.optional(v.string()),
          tags: v.optional(v.array(v.string())),
          notes: v.optional(v.string()),
        }),
        run: async ({ data }) => {
          const voice = await (await getService()).updateVoice(data.voiceId, {
            name: data.name,
            description: data.description,
            refText: data.refText,
            language: data.language,
            tags: data.tags,
            notes: data.notes,
          })
          return { output: { ok: true, voice: voiceCard(voice) } }
        },
      })

      tool({
        name: 'delete_voice',
        aliases: { voiceId: ['voice_id', 'id'] },
        input: v.object({ voiceId: v.pipe(v.string(), v.trim(), v.minLength(1)) }),
        run: async ({ data }) => {
          await (await getService()).deleteVoice(data.voiceId)
          return { output: { ok: true, deleted: data.voiceId } }
        },
      })
    },
  }
}

export const soundMakeToolset = createSoundMakeToolset()
export const soundLibraryToolset = createSoundLibraryToolset()
