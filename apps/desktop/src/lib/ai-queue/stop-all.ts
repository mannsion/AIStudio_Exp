import type { WorkQueue } from './types'

/**
 * What "Stop everything" stops, read from the queue as the window shows it: every agent session with a turn running or
 * requests waiting, every run of a feature that is queued or running (each cancelled through its own feature, so the feature
 * knows the user stopped it), every engine job still queued or running, and every model request that has not finished.
 * Agents go first, so nothing they would start next is started.
 */
export type StopAllPlan = {
  agents: string[]
  images: { ownerKind: string; ownerId: string }[]
  jobs: string[]
  requests: string[]
}

export function stopAllPlan(data: WorkQueue): StopAllPlan {
  const agents = data.agents.filter((agent) => agent.turn?.running || agent.queued.length > 0).map((agent) => agent.sessionId)
  const images = data.images.filter((image) => image.job.running).map((image) => ({ ownerKind: image.ownerKind, ownerId: image.job.ownerId }))
  const jobs = data.engine.ok ? data.engine.jobs.filter((job) => job.state === 'queued' || job.state === 'running').map((job) => job.id) : []
  const requests = data.proxy.ok
    ? data.proxy.requests.filter((request) => request.state === 'queued' || request.state === 'running' || request.state === 'streaming').map((request) => request.id)
    : []
  return { agents, images, jobs, requests }
}

/** How many things a plan stops (an engine job behind a listed run counts once, as the run). */
export const stopAllCount = (plan: StopAllPlan) => plan.agents.length + Math.max(plan.images.length, plan.jobs.length) + plan.requests.length
