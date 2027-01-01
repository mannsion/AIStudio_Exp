import { useEffect, useRef, useSyncExternalStore } from 'react'
import { errorMessage } from '~/lib/format'

/** What an action shows: whether it is running and the message of its last failure. */
export interface ActionState {
  busy: boolean
  error: string | null
}


/**
 * The logic of `useAction`, free of React so it can be tested. One run at a time; once `dispose` has been called no
 * state is set and no listener is told. State objects are replaced only on a change, so a snapshot read is stable.
 */
export function createAction() {
  let state: ActionState = { busy: false, error: null }
  let alive = true
  let running = false
  const listeners = new Set<() => void>()

  function set(next: ActionState) {
    if (!alive || (next.busy === state.busy && next.error === state.error)) return
    state = next
    for (const listener of [...listeners]) listener()
  }

  /** Runs `work`: busy while it runs, its failure kept as `error`. Returns its result, or undefined on a failure or while another run is going. */
  async function run<T>(work: () => Promise<T> | T): Promise<T | undefined> {
    if (running) return undefined
    running = true
    set({ busy: true, error: null })
    try {
      const result = await work()
      set({ busy: false, error: null })
      return result
    } catch (cause) {
      set({ busy: false, error: errorMessage(cause) })
      return undefined
    } finally {
      running = false
    }
  }

  return {
    run,
    clear: () => set({ busy: state.busy, error: null }),
    getState: () => state,
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    /** `false` ends all state changes (the owner unmounted); `true` resumes them (strict mode mounts twice). */
    setAlive(value: boolean) { alive = value },
  }
}

/**
 * An async action with a busy flag and the message of its failure: `const { run, busy, error, clear } = useAction()`.
 * `run(work)` resolves to the work's result (undefined when it failed or another run was in progress) and never
 * sets state after the component unmounted. `run` and `clear` keep their identity for the component's whole life.
 */
export function useAction() {
  const ref = useRef<ReturnType<typeof createAction> | null>(null)
  if (!ref.current) ref.current = createAction()
  const core = ref.current
  useEffect(() => {
    core.setAlive(true)
    return () => core.setAlive(false)
  }, [core])
  const { busy, error } = useSyncExternalStore(core.subscribe, core.getState, core.getState)
  return { run: core.run, busy, error, clear: core.clear }
}
