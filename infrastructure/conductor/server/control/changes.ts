/**
 * When Conductor's runtime may have changed, so status observers and setup waits re-read it instead of polling:
 * Docker's container events, Weightroom's jobs and library (relayed on the bus as `weightroom.changed`), setup
 * progress and the app's settings becoming readable. The one exception is a service that is starting or loading
 * its model: such a process cannot announce that it became ready, so while anyone holds a probe (`probe()`), a
 * timer reports a change every `probeMs`. Nothing else is timed.
 */
export type RuntimeChanges = ReturnType<typeof createRuntimeChanges>

export function createRuntimeChanges(probeMs: number) {
  const listeners = new Set<() => void>()
  let probes = 0
  let timer: ReturnType<typeof setInterval> | null = null
  function notify() {
    for (const listener of [...listeners]) { try { listener() } catch { /* a listener never breaks the others */ } }
  }
  return {
    notify,
    onChange(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener) } },
    /** Resolves at the next change (or rejects when `signal` aborts). */
    next(signal: AbortSignal) {
      return new Promise<void>((resolve, reject) => {
        signal.throwIfAborted()
        const done = () => { stop(); signal.removeEventListener('abort', abort); resolve() }
        const abort = () => { stop(); reject(signal.reason) }
        const stop = (() => { listeners.add(done); return () => { listeners.delete(done) } })()
        signal.addEventListener('abort', abort, { once: true })
      })
    },
    /** Probe a starting or loading service until the returned release is called. */
    probe() {
      probes++
      timer ??= setInterval(notify, probeMs)
      let released = false
      return () => {
        if (released) return
        released = true
        if (--probes === 0 && timer) { clearInterval(timer); timer = null }
      }
    },
  }
}
