import { engineRegistry } from '~/lib/engines'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { readSubjectOverrides, writeSubjectOverrides } from '~/server/agents/subjects'
import { SOUND_LIBRARY_SUBJECT, SOUND_SESSION_SUBJECT } from '../../contracts/targets'
import { formatVoiceBankForState, renderSoundEngineGuide } from '../../domain/prompting'
import { folderPath } from '../../domain/scopes'
import type { SoundService } from '../service'

export const soundServiceLoader = async (): Promise<SoundService> => (await import('../service')).soundService

function formatTaste(taste: { kept: Array<{ label: string; speakerLabel: string; instruct?: string; textExcerpt: string }>; yeeted: Array<{ label: string; speakerLabel: string; instruct?: string; textExcerpt: string }> }): string {
  const parts: string[] = []
  if (taste.kept.length) {
    parts.push('Kept (user liked):', ...taste.kept.slice(0, 8).map((item) =>
      `- ${item.label} (${item.speakerLabel}${item.instruct ? ` · "${item.instruct.slice(0, 80)}"` : ''}): "${item.textExcerpt}"`))
  }
  if (taste.yeeted.length) {
    parts.push('Yeeted (user rejected):', ...taste.yeeted.slice(0, 8).map((item) =>
      `- ${item.label} (${item.speakerLabel}${item.instruct ? ` · "${item.instruct.slice(0, 80)}"` : ''}): "${item.textExcerpt}"`))
  }
  return parts.length ? parts.join('\n') : 'No Keep/Yeet review signals yet.'
}

/**
 * Bit inside a Sound › Make session (`profiles/sound-make`):
 * sees the active Qwen3-TTS (or sound engine) guide + Weightroom installed checkpoints,
 * effective inherited setup & rules, Workspace Voice Bank cast, recent clips with exact acoustic metrics,
 * Keep/Yeet taste history, and any live running job.
 */
export function createSoundMakeAgent(getService: () => Promise<SoundService> = soundServiceLoader): AgentProfileAdapter {
  return {
    sessionOverrides: (services, subjectId) => readSubjectOverrides(services, SOUND_SESSION_SUBJECT, subjectId),
    saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, SOUND_SESSION_SUBJECT, subjectId, next),
    values: async (subject, services) => {
      const service = await getService()
      const [docs, sessionView, library, voices, statuses] = await Promise.all([
        services.docs(),
        service.getSession(subject.id),
        service.getLibrary(),
        service.listVoices(),
        service.engineStatuses().catch(() => []),
      ])
      const engines = engineRegistry(docs.catalog).sound
      const { session, resolved, clips, live } = sessionView
      const activeEngine = engines.find((e) => e.id === resolved.engine.value) ?? engines[0]
      const activeStatus = statuses.find((s) => s.engineId === activeEngine?.id)
      const chain = folderPath(library, session.folder).map((f) => f.name).join(' / ')

      const enginesText = engines.map((engine) => {
        const status = statuses.find((s) => s.engineId === engine.id)
        const installedCount = status?.installed.length ?? 0
        const community = (status?.installed ?? []).filter((m) => !m.official).map((m) => m.viewPath)
        return `- ${engine.label} (\`${engine.id}\`): variants [${engine.variants.map((v) => v.id).join(', ')}], ${engine.speakers.length} built-in speakers, ${engine.languages.length - 1} languages, ${installedCount} Weightroom checkpoints installed${community.length ? ` (community fine-tunes: ${community.join(', ')})` : ''}.`
      }).join('\n')

      const currentClip = session.currentClipId ? clips.find((c) => c.id === session.currentClipId) : clips[0]
      const currentClipText = currentClip
        ? `${currentClip.label} (id: ${currentClip.id}) · ${currentClip.operation} · ${currentClip.speakerLabel} · ${currentClip.seconds.toFixed(2)}s · ${currentClip.lufs.toFixed(1)} LUFS · peak ${currentClip.peakDbfs.toFixed(1)} dBFS${currentClip.clippedSamples ? ` · CLIPPED (${currentClip.clippedSamples})` : ''}${currentClip.kept ? ' · KEPT' : ''} · seed ${currentClip.seed ?? 'n/a'}`
        : 'None yet.'

      const recentText = clips.length
        ? clips.slice(0, 14).map((c) =>
          `- [${c.id}] "${c.label}" · ${c.operation} · ${c.variant} · ${c.speakerLabel} · ${c.language} · ${c.seconds.toFixed(2)}s · ${c.lufs.toFixed(1)} LUFS · peak ${c.peakDbfs.toFixed(1)} dBFS${c.kept ? ' · KEPT' : ''} · seed ${c.seed ?? 'n/a'} · "${c.text.replace(/\s+/g, ' ').slice(0, 80)}"`).join('\n')
        : 'No clips in this session yet.'

      const setupText = [
        `Engine: ${resolved.engine.value} (${resolved.engine.from})`,
        `Variant: ${resolved.variant.value} (${resolved.variant.from})`,
        `Weightroom model override: ${resolved.model.value ?? 'official pinned default'} (${resolved.model.from})`,
        `Default mode: ${resolved.mode.value}`,
        `Language: ${resolved.language.value}`,
        `Default speaker: ${resolved.speaker.value}`,
        resolved.voiceId.value ? `Default voiceId: ${resolved.voiceId.value}` : null,
        resolved.instruct.value ? `Default instruct: "${resolved.instruct.value}"` : null,
        `Post-process: normalize=${resolved.normalize.value}, trimSilence=${resolved.trimSilence.value}`,
        `Sampling: temp=${resolved.sampling.temperature}, topK=${resolved.sampling.topK}, topP=${resolved.sampling.topP}, repPenalty=${resolved.sampling.repetitionPenalty}, subtalkerTemp=${resolved.sampling.subtalkerTemperature}`,
      ].filter(Boolean).join('\n')

      return {
        session_name: session.name,
        concept: session.concept || 'None',
        folder: chain || '(root)',
        engine: `${resolved.engine.value} · ${resolved.variant.value}${resolved.model.value ? ` · model=${resolved.model.value}` : ''}`,
        engine_guide: activeEngine ? renderSoundEngineGuide(activeEngine, docs, activeStatus?.installed ?? []) : 'No sound engine enabled.',
        engines: enginesText || 'None',
        setup: setupText,
        rules: resolved.activeRules.length ? resolved.activeRules.map((r) => `- ${r}`).join('\n') : 'None',
        voices: formatVoiceBankForState(voices),
        clip_count: String(clips.length),
        kept_count: String(clips.filter((c) => c.kept).length),
        current_clip: currentClipText,
        recent_clips: recentText,
        taste: formatTaste(session.taste),
        running: live?.running ? `${live.stage} (${live.phase})` : '',
      }
    },
  }
}

/**
 * Bit on Sound Home, Sound › Make folders, and the Workspace Voice Bank (`profiles/sound-library`):
 * organizes folders/sessions with inherited setups & rules and designs/manages the workspace's reusable Voice Bank.
 */
export function createSoundLibraryAgent(getService: () => Promise<SoundService> = soundServiceLoader): AgentProfileAdapter {
  return {
    sessionOverrides: (services, subjectId) => readSubjectOverrides(services, SOUND_LIBRARY_SUBJECT, subjectId),
    saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, SOUND_LIBRARY_SUBJECT, subjectId, next),
    values: async (_subject, services) => {
      const service = await getService()
      const [docs, library, sessions, voices, statuses] = await Promise.all([
        services.docs(),
        service.getLibrary(),
        service.listSessions(),
        service.listVoices(),
        service.engineStatuses().catch(() => []),
      ])
      const engines = engineRegistry(docs.catalog).sound
      const enginesText = engines.map((engine) => {
        const status = statuses.find((s) => s.engineId === engine.id)
        return renderSoundEngineGuide(engine, docs, status?.installed ?? [])
      }).join('\n\n')

      const folderLines = library.folders.map((f) => {
        const path = folderPath(library, f.id).map((node) => node.name).join(' / ')
        const count = sessions.filter((s) => s.folder === f.id).length
        return `- Folder "${path}" (id: ${f.id}) · ${count} session${count === 1 ? '' : 's'}${f.rules.length ? ` · ${f.rules.length} rules` : ''}${f.description ? ` — ${f.description}` : ''}`
      })
      const sessionLines = sessions.slice(0, 30).map((s) => {
        const path = s.folder ? folderPath(library, s.folder).map((node) => node.name).join(' / ') : '(root)'
        return `- Session "${s.name}" (id: ${s.id}, folder: ${path}) · ${s.engine}/${s.variant} · ${s.clipCount} clips (${s.keptCount} kept)${s.concept ? ` — ${s.concept.slice(0, 80)}` : ''}`
      })

      return {
        engines: enginesText || 'No sound engine enabled.',
        library: [
          folderLines.length ? `Folders:\n${folderLines.join('\n')}` : 'Folders: none yet.',
          sessionLines.length ? `Sessions:\n${sessionLines.join('\n')}` : 'Sessions: none yet.',
        ].join('\n\n'),
        voices: formatVoiceBankForState(voices),
        session_count: String(sessions.length),
        folder_count: String(library.folders.length),
        voice_count: String(voices.length),
      }
    },
  }
}

export const soundMakeAgent = createSoundMakeAgent()
export const soundLibraryAgent = createSoundLibraryAgent()
