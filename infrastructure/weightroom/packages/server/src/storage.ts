import type { JobStore, LibraryApi } from '../../core/src/ports.ts'
import { type Measurement, measureStorage } from '../../library/mod.ts'
import type { Usage } from './usage.ts'

/** How long a measurement answers `GET /api/storage` before the disk is walked again (`refresh=1` and a removal do not wait). */
const FRESH_MS = 30_000

/**
 * The measurement of the home (library/src/storage.ts) with what only the server knows: the host's uses, when each model was last
 * asked for, and the unfinished jobs whose partials and folders must stay. One measurement is kept and shared by whoever asks.
 */
export function createStorage(deps: { library: LibraryApi; jobs: JobStore; usage: Pick<Usage, 'lastAsked' | 'since'> }) {
  let cached: { at: number; measurement: Promise<Measurement> } | null = null

  function measureNow(): Promise<Measurement> {
    const open = ['queued', 'running', 'paused'] as const
    const downloads = new Map<string, 'queued' | 'running' | 'paused'>()
    for (const job of deps.jobs.list({ type: 'download', state: [...open] })) {
      const id = (job.params as { recordId?: string }).recordId
      if (id) downloads.set(id, job.state as 'queued' | 'running' | 'paused')
    }
    const busy = deps.jobs.list({ state: [...open] }).some((job) => job.type === 'convert' || job.type === 'register')
    const measurement = deps.library.allRecords().then((records) =>
      measureStorage(deps.library.home, records, {
        viewEntries: deps.library.viewEntries(), uses: deps.library.config.hostConfiguration?.uses, configuration: deps.library.config.hostConfiguration, lastAsked: deps.usage.lastAsked(), usageSince: deps.usage.since(), downloads, busy,
      })
    )
    cached = { at: Date.now(), measurement }
    measurement.catch(() => {
      if (cached?.measurement === measurement) cached = null
    })
    return measurement
  }

  return {
    /** the cached measurement while it is young, else a new one */
    measure(refresh = false): Promise<Measurement> {
      return !refresh && cached && Date.now() - cached.at < FRESH_MS ? cached.measurement : measureNow()
    },
    /** always a new measurement (a removal re-checks what it may remove against the disk as it is now) */
    fresh: measureNow,
    invalidate() {
      cached = null
    },
  }
}

export type Storage = ReturnType<typeof createStorage>
