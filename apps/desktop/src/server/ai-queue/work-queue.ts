import type { QueueAction } from '../../lib/ai-queue/api'
import type { AgentSessionWork, EngineJobQueue, ImageRunWork, WorkQueue } from '../../lib/ai-queue/types'
import { stopAllPlan } from '../../lib/ai-queue/stop-all'
import { getProfile } from '../../lib/agents/catalog'
import { agentSessions } from '../agents/sessions'
import { appServices } from '../agents/services'
import { subjectAdapters } from '../agents/subjects'
import { cancelComfyJob, listComfyJobs } from '../comfy/client'
import { activeWorkspace } from '../workspaces/session'
import { readServiceConnections } from '../services/connections'
import { conductorSetup } from '../setup/client'

/** Each ComfyUI container's GPU name: its saved NVIDIA device matched in Conductor's GPU inventory. Unknown ones are left out. */
async function workerGpus(workers: readonly string[]): Promise<Record<string, string>> {
  if (!workers.length) return {}
  try {
    const [connections, gpus] = await Promise.all([readServiceConnections(), conductorSetup.gpus()])
    const devices = gpus.inventory?.devices ?? []
    return Object.fromEntries(workers.flatMap((worker) => {
      const device = connections[worker]?.device
      if (device?.kind === 'cpu') return [[worker, 'CPU']]
      const found = device?.kind === 'nvidia' ? devices.find((item) => item.id.toLowerCase() === device.id.toLowerCase()) : undefined
      return found ? [[worker, found.name]] : []
    }))
  } catch {
    return {}
  }
}

/**
 * The AI queue window's data: the proxy's queue (every model request, per
 * provider lane), the app's agent sessions with work running or waiting, and
 * ComfyUI image runs (recent ones stay listed until they age out).
 */
export async function workQueue(): Promise<WorkQueue> {
  const services = await appServices()
  const [catalog, policies] = await Promise.all([services.catalog(), services.policies()])
  const adapters = subjectAdapters(services)
  const [proxy, sessions] = await Promise.all([
    services.proxy.queue().then(
      (snapshot) => ({ ok: true as const, lanes: snapshot.lanes, sessions: snapshot.sessions, requests: snapshot.requests, runs: snapshot.runs }),
      (error) => ({ ok: false as const, error: error instanceof Error ? error.message : String(error) }),
    ),
    agentSessions.list(),
  ])

  const active = activeWorkspace()
  const engine: EngineJobQueue = active
    ? await listComfyJobs(active.storeId).then(
        async (view) => ({ ok: true as const, lanes: view.lanes, workers: view.workers, jobs: view.own, gpus: await workerGpus(view.workers.map((item) => item.worker)) }),
        (error) => ({ ok: false as const, error: error instanceof Error ? error.message : String(error) }),
      )
    : { ok: true as const, lanes: [], workers: [], jobs: [], gpus: {} }

  const agents: AgentSessionWork[] = sessions.map((state) => {
    const profile = getProfile(state.profileId, catalog)
    const running = state.turn?.activity.findLast((item) => item.status === 'running')
    return {
      sessionId: state.sessionId, profileId: state.profileId, profileName: profile?.name ?? state.profileId,
      subjectLabel: state.label, href: state.href,
      turn: state.turn ? {
        id: state.turn.id, phase: state.turn.phase, running: state.turn.running, startedAt: state.turn.startedAt, finishedAt: state.turn.finishedAt,
        activity: running?.label ?? null, model: state.turn.model, error: state.turn.error,
      } : null,
      queued: state.queued,
    }
  })

  const images: ImageRunWork[] = []
  const recent = (finishedAt: number | null) => finishedAt === null || Date.now() - finishedAt < policies.history.imageRunsRecentMs
  for (const adapter of Object.values(adapters)) for (const job of adapter.listWork().filter((item) => item.running || recent(item.finishedAt))) {
    const subject = await adapter.store.get(job.ownerId).catch(() => null)
    images.push({ job, ownerKind: adapter.kind, label: subject?.name ?? adapter.label, href: adapter.href(job.ownerId) })
  }
  images.sort((a, b) => b.job.startedAt - a.job.startedAt)

  return { at: Date.now(), proxy, engine, agents, images }
}

export async function queueAction(action: QueueAction): Promise<void> {
  const services = await appServices()
  switch (action.kind) {
    case 'stop-agent': await agentSessions.cancel(action.sessionId); return
    case 'cancel-queued': await agentSessions.cancelQueued(action.sessionId, action.messageId); return
    case 'cancel-request': await services.proxy.cancelRequest(action.requestId); return
    case 'remove-request': await services.proxy.removeRequest(action.requestId); return
    case 'cancel-proxy-session': await services.proxy.cancelSession(action.sessionId); return
    case 'flush': await services.proxy.flush(action.provider ? { provider: action.provider } : {}); return
    case 'clear-finished': await services.proxy.clearFinished(); return
    case 'cancel-image':
      if (!Object.hasOwn(services.subjects, action.ownerKind)) throw new Error('That work owner is not registered.')
      await services.subjects[action.ownerKind].cancelWork(action.ownerId)
      return
    case 'cancel-job': {
      const active = activeWorkspace()
      if (!active) throw new Error('No workspace is open.')
      await cancelComfyJob(action.jobId, active.storeId)
      return
    }
    case 'stop-all': await stopEverything(); return
  }
}

/**
 * Stop everything: every agent first (so nothing they would start next starts), then every listed run through its own
 * feature's cancel (the feature knows the user stopped it and makes nothing again), then the model requests still open, then
 * any engine job left queued or running. Each stop stands alone: one that fails never keeps the rest from stopping, and the
 * ones that would not stop are named in the error the window shows.
 */
async function stopEverything(): Promise<void> {
  const services = await appServices()
  const plan = stopAllPlan(await workQueue())
  const failed: string[] = []
  const attempt = async (what: string, run: () => Promise<unknown>) => {
    try { await run() } catch (error) { failed.push(`${what} (${error instanceof Error ? error.message : String(error)})`) }
  }
  for (const sessionId of plan.agents) await attempt('an agent', () => agentSessions.cancel(sessionId))
  for (const image of plan.images) {
    if (!Object.hasOwn(services.subjects, image.ownerKind)) continue
    await attempt('a run', () => services.subjects[image.ownerKind]!.cancelWork(image.ownerId))
  }
  // the requests the window lists that are still open (an agent's own went with its turn; one already gone is no failure)
  for (const requestId of plan.requests) await services.proxy.cancelRequest(requestId).catch(() => {})
  const active = activeWorkspace()
  if (active) {
    // what the features' own cancels left: jobs no listed run owns
    const left = await listComfyJobs(active.storeId).then((view) => view.own.filter((job) => job.state === 'queued' || job.state === 'running'), () => [])
    for (const job of left) await attempt('an engine job', () => cancelComfyJob(job.id, active.storeId))
  }
  if (failed.length) throw new Error(`Stopped the rest, but ${failed.length} would not stop: ${failed.slice(0, 3).join('; ')}${failed.length > 3 ? '…' : ''}`)
}
