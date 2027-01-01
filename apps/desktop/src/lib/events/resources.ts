import type { HubEvent } from './contract'

/**
 * What data changes, in one vocabulary shared by events and queries. Every event names the resources it
 * changed (`changedBy`); every live query declares the resources it reads (`meta.reads`, prefixes). The event
 * hub refreshes exactly the queries whose reads match, in the host's cache and every plugin's
 * (src/hooks/use-event-hub.tsx). A query without `reads` never refreshes from events.
 */
export const resources = {
  /** A settings document of one scope, e.g. `settings('global', 'app/catalog')`; a prefix reads several. */
  settings: (scope: 'global' | 'workspace', id: string) => `settings:${scope}/${id}`,
  /** A workspace setting's effective value: the workspace's own document or the global one it inherits. */
  effectiveSettings: (id: string) => [resources.settings('global', id), resources.settings('workspace', id)],
  /** A file path of one scope (settings documents excluded); a folder prefix reads everything under it. */
  files: (scope: 'global' | 'workspace', path: string) => `files:${scope}/${path}`,
  /** Which workspace this tab is attached to. */
  session: 'session',
  /** Whether the storage root is usable (the storage gate); no event names it, a resync refreshes it. */
  storage: 'storage',
  /** Conductor's services, runtime setup, GPU discovery, job lanes and model request queue. */
  services: 'conductor:services',
  setup: 'conductor:setup',
  gpus: 'conductor:gpus',
  jobs: 'conductor:jobs',
  /** One Conductor job; the job lanes (`jobs`) carry what the UI shows of it. */
  job: (jobId: string) => `conductor:job/${jobId}`,
  requests: 'conductor:requests',
  /** An agent session's running turn and waiting requests (`<profile>:<subject>`); `agent('')` reads them all. */
  agent: (sessionId: string) => `agent:${sessionId}`,
  /** An app image run of one owner (a hero or an image session); `run('')` reads them all. */
  run: (ownerId: string) => `run:${ownerId}`,
  /** The latest preview frame of one owner's run (a take rendering); `preview('')` reads them all. */
  preview: (ownerId: string) => `preview:${ownerId}`,
  /** The workspace's allowed image models (its NSFW policy). */
  library: 'library',
  /** Weightroom's download jobs and installed models; `weightroom` reads both. */
  weightroom: 'weightroom:',
  weightroomJobs: 'weightroom:jobs',
  weightroomModels: 'weightroom:models',
  /** A provider's account sign-in (login in progress, stored credential); `signIn('')` reads them all. */
  signIn: (providerId: string) => `signin:${providerId}`,
  /** A picture's vision record (by the picture's store path); `vision('')` reads them all. */
  vision: (path: string) => `vision:${path}`,
  /** A picture's metadata (by `pictureKey`, `source:ref`); `picture('')` reads them all. */
  picture: (key: string) => `picture:${key}`,
  /** The app's vision boot gate (models, preparing, ready). */
  visionBoot: 'vision-boot',
  /** A plugin's live in-memory state for one key (`plugin.state`). */
  pluginState: (plugin: string, key: string) => `plugin:${plugin}/${key}`,
} as const

const scopeOf = (event: HubEvent) => event.scope === 'global' ? 'global' as const : 'workspace' as const

/** The resources an event changed; `everything` for a resync. */
export function changedBy(event: HubEvent): readonly string[] | 'everything' {
  switch (event.topic) {
    case 'settings.changed': return event.payload.ids.map((id) => resources.settings(scopeOf(event), id))
    case 'files.changed': return event.payload.paths.map((path) => resources.files(scopeOf(event), path))
    case 'session.attached': case 'session.detached': return [resources.session]
    case 'image.run': return [resources.run(event.payload.ownerId)]
    case 'run.preview': return [resources.preview(event.payload.ownerId)]
    // Conductor's frame is for the server, which repeats it as `run.preview` keyed by the item; no query reads it
    case 'job.preview': return []
    case 'library.changed': return [resources.library]
    case 'weightroom.changed': return [...event.payload.jobs ? [resources.weightroomJobs] : [], ...event.payload.models ? [resources.weightroomModels] : []]
    case 'signin.changed': return [resources.signIn(event.payload.providerId)]
    case 'resync': return 'everything'
    case 'service.state': return [resources.services]
    case 'setup.state': return [resources.setup]
    case 'gpu.inventory': return [resources.gpus]
    case 'queue.changed': return [resources.jobs]
    case 'job.state': return [resources.job(event.payload.jobId)]
    case 'proxy.changed': return [resources.requests]
    case 'agent.turn': return [resources.agent(event.payload.sessionId)]
    case 'vision.attached': return [resources.vision(event.payload.path)]
    case 'picture.changed': return [resources.picture(event.payload.key)]
    case 'vision.boot': return [resources.visionBoot]
    case 'plugin.state': return [resources.pluginState(event.payload.plugin, event.payload.key)]
    // Characters (src/plugins/characters/client/queries.ts reads these)
    case 'characters.changed': return [`characters:${event.payload.characterId}/`]
    case 'characters.live': return [`characters-live:${event.payload.characterId}/`]
  }
}

/** Whether a query reading `reads` is affected by a change. */
export function reads(declared: readonly string[] | undefined, changed: readonly string[] | 'everything'): boolean {
  if (!declared?.length) return false
  return changed === 'everything' || declared.some((read) => changed.some((resource) => resource.startsWith(read)))
}
