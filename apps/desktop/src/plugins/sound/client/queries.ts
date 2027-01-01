import { queryOptions, type QueryClient } from '@tanstack/react-query'
import type { HubEvent } from '~/lib/events/contract'
import { resources } from '~/lib/events/resources'
import { SOUND_LIBRARY_FILE, SOUND_ROOT, SOUND_VOICES_ROOT, soundSessionDir } from '../contracts/storage'
import type { SoundLiveJob } from '../contracts/types'
import type { SoundScopeTarget } from '../server/service'
import {
  getSoundClip, getSoundEngines, getSoundEngineStatuses, getSoundLibrary, getSoundLive,
  getSoundScopeView, getSoundSession, listSoundSessions, listSoundVoices,
} from './api'

/**
 * Sound plugin React Query definitions wired to AIStudio's SSE event hub (`meta.reads` + `meta.apply`).
 * Live generation/download progress flows over `plugin.state` (`plugin: 'sound'`, `key: sessionId`)
 * with zero polling.
 */

export const soundEnginesQuery = () => queryOptions({
  queryKey: ['sound', 'engines'],
  queryFn: () => getSoundEngines(),
  meta: { reads: [resources.settings('global', 'app/plugins')] },
})

export const soundEngineStatusesQuery = () => queryOptions({
  queryKey: ['sound', 'engine-statuses'],
  queryFn: () => getSoundEngineStatuses(),
  meta: { reads: [resources.weightroomModels, resources.weightroomJobs] },
})

export const soundLibraryQuery = () => queryOptions({
  queryKey: ['sound', 'library'],
  queryFn: () => getSoundLibrary(),
  meta: { reads: [resources.files('workspace', SOUND_LIBRARY_FILE)] },
})

export const soundSessionsQuery = () => queryOptions({
  queryKey: ['sound', 'sessions'],
  queryFn: () => listSoundSessions(),
  meta: { reads: [resources.files('workspace', `${SOUND_ROOT}sessions/`)] },
})

export const soundSessionQuery = (sessionId: string) => queryOptions({
  queryKey: ['sound', 'session', sessionId],
  queryFn: () => getSoundSession({ data: { sessionId } }),
  meta: { reads: [resources.files('workspace', `${soundSessionDir(sessionId)}/`), resources.files('workspace', SOUND_LIBRARY_FILE)] },
})

export const soundClipQuery = (sessionId: string, clipId: string) => queryOptions({
  queryKey: ['sound', 'clip', sessionId, clipId],
  queryFn: () => getSoundClip({ data: { sessionId, clipId } }),
  meta: { reads: [resources.files('workspace', `${soundSessionDir(sessionId)}/clips/${clipId}/`)] },
})

export const soundLiveQuery = (sessionId: string) => queryOptions({
  queryKey: ['sound', 'live', sessionId],
  queryFn: () => getSoundLive({ data: { sessionId } }),
  meta: {
    reads: [resources.pluginState('sound', sessionId)],
    apply: (_prev: unknown, event: HubEvent): SoundLiveJob | null | undefined => {
      if (event.topic === 'plugin.state' && event.payload.plugin === 'sound' && event.payload.key === sessionId) {
        return (event.payload.state as SoundLiveJob | null) ?? null
      }
      return undefined
    },
  },
})

export const soundVoicesQuery = () => queryOptions({
  queryKey: ['sound', 'voices'],
  queryFn: () => listSoundVoices(),
  meta: { reads: [resources.files('workspace', `${SOUND_VOICES_ROOT}/`)] },
})

export const soundScopeViewQuery = (target: SoundScopeTarget) => queryOptions({
  queryKey: ['sound', 'scope', target.kind, target.kind === 'folder' ? target.folderId : target.kind === 'session' ? target.sessionId : 'root'],
  queryFn: () => getSoundScopeView({ data: { target } }),
  meta: {
    reads: [
      resources.files('workspace', SOUND_LIBRARY_FILE),
      ...(target.kind === 'session' ? [resources.files('workspace', `${soundSessionDir(target.sessionId)}/session.json`)] : []),
    ],
  },
})

export function invalidateSoundAll(qc: QueryClient, sessionId?: string) {
  void qc.invalidateQueries({ queryKey: ['sound', 'library'] })
  void qc.invalidateQueries({ queryKey: ['sound', 'sessions'] })
  void qc.invalidateQueries({ queryKey: ['sound', 'voices'] })
  void qc.invalidateQueries({ queryKey: ['sound', 'scope'] })
  if (sessionId) {
    void qc.invalidateQueries({ queryKey: ['sound', 'session', sessionId] })
    void qc.invalidateQueries({ queryKey: ['sound', 'clip', sessionId] })
  }
}
