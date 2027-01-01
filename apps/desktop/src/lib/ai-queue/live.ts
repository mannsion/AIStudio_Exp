import { applying } from '../query-scope'
import type { WorkQueue } from './types'

/**
 * Keeps the cached AI queue current from event payloads, so progress (a run's steps, a job's stage, a turn's
 * activity) updates it without refetching the whole queue. Anything that changes what the queue lists (a new
 * owner or session, a session going idle, model requests) refetches it (`undefined`).
 */
export const applyWorkQueue = applying<WorkQueue>((queue, event) => {
  switch (event.topic) {
    case 'queue.changed':
      // the GPUs only change with setup, so they stay as the last full read had them
      return { ...queue, engine: { ok: true, lanes: event.payload.lanes, workers: event.payload.workers, jobs: event.payload.own, gpus: queue.engine.ok ? queue.engine.gpus : {} } }
    case 'image.run': {
      const job = event.payload
      const index = queue.images.findIndex((item) => item.job.ownerId === job.ownerId)
      if (index < 0) return undefined
      const images = queue.images.map((item, at) => at === index ? { ...item, job } : item).sort((a, b) => b.job.startedAt - a.job.startedAt)
      return { ...queue, images }
    }
    case 'agent.turn': {
      const { sessionId, turn, queued } = event.payload
      const index = queue.agents.findIndex((item) => item.sessionId === sessionId)
      if (index < 0 || !(turn?.running || queued.length)) return undefined
      const agents = queue.agents.map((item, at) => at !== index ? item : {
        ...item,
        turn: turn && {
          id: turn.id, phase: turn.phase, running: turn.running, startedAt: turn.startedAt, finishedAt: turn.finishedAt,
          activity: turn.activity.findLast((activity) => activity.status === 'running')?.label ?? null, model: turn.model, error: turn.error,
        },
        queued: queued.map(({ messageId, text, createdAt }) => ({ messageId, text, createdAt })),
      })
      return { ...queue, agents }
    }
    default: return undefined
  }
})
