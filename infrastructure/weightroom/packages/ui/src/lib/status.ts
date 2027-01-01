import type { ModelStatus } from '../../../core/src/status.ts'
import type { Job, JobStage, JobState } from '../../../core/src/types.ts'
import { formatEta, formatSpeed } from './format.ts'

/**
 * The one vocabulary for work and model states: the Downloads list, the browse cards and the
 * detail's download action all say the same words for the same thing.
 */
export const STAGE_LABEL: Record<JobStage, string> = {
  queued: 'Queued', resolving: 'Resolving', preflight: 'Checking', hashing: 'Hashing', downloading: 'Downloading', converting: 'Converting',
  verifying: 'Verifying', publishing: 'Publishing', linking: 'Linking', removing: 'Removing', done: 'Done',
}

export const JOB_STATE_LABEL: Record<JobState, string> = {
  queued: 'Queued', running: 'Running', paused: 'Paused', done: 'Done', failed: 'Failed', cancelled: 'Cancelled',
}

/** One word for what a job is doing: its stage while it runs (Waiting while a retry waits), else its state. */
export function jobPhase(job: Job): string {
  if (job.state === 'running' && job.progress.wait) return 'Waiting'
  return job.state === 'running' ? STAGE_LABEL[job.progress.stage] : JOB_STATE_LABEL[job.state]
}

/**
 * Why a running job receives nothing and when it tries again: `Waiting: civitai.com: HTTP 429 (rate limit) · retrying in 42 s`;
 * null when it is not waiting.
 */
export function jobWaitText(job: Job, now = Date.now()): string | null {
  const wait = job.state === 'running' ? job.progress.wait : null
  if (!wait) return null
  const left = wait.until ? Math.round((Date.parse(wait.until) - now) / 1000) : null
  return `Waiting: ${wait.reason}${left === null ? '' : left > 0 ? ` · retrying in ${left} s` : ' · retrying now'}`
}

/** 0–100 when the total is known, else null (an indeterminate bar). */
export function jobPercent(job: Job): number | null {
  const { bytesDone, bytesTotal } = job.progress
  if (!bytesTotal || bytesTotal <= 0) return null
  return Math.max(0, Math.min(100, (bytesDone / bytesTotal) * 100))
}

/** `42% · 38 MB/s · 1m 12s` — only the parts that are known right now. */
export function jobProgressText(job: Job): string {
  const percent = jobPercent(job)
  const parts: string[] = []
  if (percent !== null) parts.push(`${Math.floor(percent)}%`)
  if (job.state === 'running' && job.progress.speed > 0) parts.push(formatSpeed(job.progress.speed))
  if (job.state === 'running' && job.progress.stage === 'downloading' && job.progress.eta !== null && job.progress.eta > 0) parts.push(formatEta(job.progress.eta))
  return parts.join(' · ')
}

/** A model's status in a word or two, for badges: `Installed`, `Queued`, `Downloading 42%`, `Paused 42%`, `Failed`. */
export function statusLabel(status: ModelStatus): string {
  switch (status.state) {
    case 'available':
      return 'Not installed'
    case 'installed':
      return 'Installed'
    case 'queued':
    case 'failed':
      return JOB_STATE_LABEL[status.job.state]
    case 'downloading':
    case 'paused': {
      const percent = jobPercent(status.job)
      return percent === null ? jobPhase(status.job) : `${jobPhase(status.job)} ${Math.floor(percent)}%`
    }
  }
}
