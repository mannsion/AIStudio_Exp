/**
 * Where a job's time went: a job names the stage it is in as it goes ("Fetching models",
 * "Sampling", "Decoding") and the timer adds up the milliseconds each stage took. A stage that comes back (a run that waits
 * again) adds up under its one name, and the order is the order the stages first began. The take's record keeps the result
 * and the cost estimator learns this machine's rates from it. Pure: the clock is a parameter.
 */
export type StageTiming = { stage: string; ms: number }

export type StageTimer = {
  /** Starts a stage and ends the one running. Naming the stage already running changes nothing (progress ticks repeat it). */
  stage(name: string): void
  /** Ends the stage running. */
  end(): void
  /** What each stage took so far (the running one up to now), in the order the stages first began. */
  timings(): StageTiming[]
}

export function createStageTimer(now: () => number = Date.now): StageTimer {
  const totals = new Map<string, number>()
  let current: { name: string; since: number } | null = null

  /** Adds the running stage's time up to `at` to its total. */
  const close = (at: number) => {
    if (!current) return
    totals.set(current.name, (totals.get(current.name) ?? 0) + Math.max(0, at - current.since))
    current = null
  }

  return {
    stage(name) {
      if (current?.name === name) return
      const at = now()
      close(at)
      if (!totals.has(name)) totals.set(name, 0)
      current = { name, since: at }
    },
    end() {
      close(now())
    },
    timings() {
      const at = now()
      return [...totals].map(([stage, ms]) => ({ stage, ms: Math.round(ms + (current?.name === stage ? Math.max(0, at - current.since) : 0)) }))
    },
  }
}
