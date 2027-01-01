/** How one host is gated: requests in flight at once, and the least time between two starts. */
export type HostPolicy = { maxConcurrent: number; minIntervalMs: number }

type Waiter = { resolve: () => void; reject: (reason: unknown) => void; signal?: AbortSignal; onAbort?: () => void }
type HostState = { active: number; queue: Waiter[]; nextStartAt: number; timer: ReturnType<typeof setTimeout> | null }

/**
 * The gate every request to a host passes: at most `maxConcurrent` in flight, starts at least `minIntervalMs` apart,
 * first come first served. A host that asked us to wait (`coolDown`, from a 429 or 503 and its Retry-After) pauses its
 * whole queue until then, so one rate-limited host is not hit again by every request already waiting for it. A caller
 * that stops while it waits leaves the queue at once. Hosts without their own policy use the defaults.
 */
export class HostLimiter {
  #defaults: HostPolicy
  #hosts: Map<string, HostPolicy>
  #states = new Map<string, HostState>()
  #now: () => number

  constructor(defaults: number | Partial<HostPolicy>, hosts: Record<string, Partial<HostPolicy>> = {}, now: () => number = Date.now) {
    const base = typeof defaults === 'number' ? { maxConcurrent: defaults } : defaults
    this.#defaults = { maxConcurrent: Math.max(1, base.maxConcurrent ?? 4), minIntervalMs: Math.max(0, base.minIntervalMs ?? 0) }
    this.#hosts = new Map(Object.entries(hosts).map(([host, policy]) => [host.toLowerCase(), {
      maxConcurrent: Math.max(1, policy.maxConcurrent ?? this.#defaults.maxConcurrent),
      minIntervalMs: Math.max(0, policy.minIntervalMs ?? this.#defaults.minIntervalMs),
    }]))
    this.#now = now
  }

  /** The policy a host is gated by. */
  policy(host: string): HostPolicy {
    return this.#hosts.get(host.toLowerCase()) ?? this.#defaults
  }

  /** Runs `fn` once the host's gate lets it start; rejects with the signal's reason when the caller stops while waiting. */
  async run<T>(host: string, fn: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    await this.#acquire(host, signal)
    try {
      return await fn()
    } finally {
      this.#release(host)
    }
  }

  /** Nothing new starts on this host before `untilMs` (requests in flight are not touched). */
  coolDown(host: string, untilMs: number): void {
    const state = this.#state(host)
    if (untilMs > state.nextStartAt) state.nextStartAt = untilMs
    if (state.timer) {
      clearTimeout(state.timer)
      state.timer = null
    }
    this.#pump(host, state)
  }

  /** How many requests to a host are in flight and waiting (diagnostics and tests). */
  load(host: string): { active: number; waiting: number; nextStartAt: number } {
    const state = this.#states.get(host.toLowerCase())
    return { active: state?.active ?? 0, waiting: state?.queue.length ?? 0, nextStartAt: state?.nextStartAt ?? 0 }
  }

  #state(host: string): HostState {
    const key = host.toLowerCase()
    let state = this.#states.get(key)
    if (!state) {
      state = { active: 0, queue: [], nextStartAt: 0, timer: null }
      this.#states.set(key, state)
    }
    return state
  }

  #acquire(host: string, signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) return Promise.reject(signal.reason)
    const state = this.#state(host)
    return new Promise<void>((resolve, reject) => {
      const waiter: Waiter = { resolve, reject, signal }
      if (signal) {
        waiter.onAbort = () => {
          const index = state.queue.indexOf(waiter)
          if (index < 0) return
          state.queue.splice(index, 1)
          if (!state.queue.length && state.timer) {
            clearTimeout(state.timer)
            state.timer = null
          }
          reject(signal.reason)
        }
        signal.addEventListener('abort', waiter.onAbort, { once: true })
      }
      state.queue.push(waiter)
      this.#pump(host, state)
    })
  }

  /** Starts waiters while the host has room and its next start is due; otherwise waits until it is. */
  #pump(host: string, state: HostState): void {
    const policy = this.policy(host)
    while (state.queue.length && state.active < policy.maxConcurrent) {
      const now = this.#now()
      if (now < state.nextStartAt) {
        if (!state.timer) {
          state.timer = setTimeout(() => {
            state.timer = null
            this.#pump(host, state)
          }, state.nextStartAt - now)
        }
        return
      }
      const waiter = state.queue.shift()!
      if (waiter.signal && waiter.onAbort) waiter.signal.removeEventListener('abort', waiter.onAbort)
      state.active++
      state.nextStartAt = Math.max(state.nextStartAt, now + policy.minIntervalMs)
      waiter.resolve()
    }
  }

  #release(host: string): void {
    const state = this.#state(host)
    state.active = Math.max(0, state.active - 1)
    this.#pump(host, state)
  }
}
