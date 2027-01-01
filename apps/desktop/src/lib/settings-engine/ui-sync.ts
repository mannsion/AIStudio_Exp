import type { UiState } from '../ui-state'
import { mergeRememberedChanges, mergeSettingsChanges, settingsValuesEqual } from './changes'

type UiSyncDependencies = {
  readLocal: () => UiState
  applyLocal: (state: UiState) => void
  save: (state: UiState, baseline: UiState, signal: AbortSignal) => Promise<UiState>
  onSaved: (state: UiState) => void
  onError: (error: Error | null) => void
}

/** Preferences merge as settings; remembered view choices merge per key and never raise a conflict (changes.ts). */
function mergeLocal(state: UiState, baseline: UiState, local: UiState): UiState {
  const { remembered: saved = {}, ...preferences } = state
  const { remembered: before = {}, ...original } = baseline
  const { remembered: mine = {}, ...edited } = local
  return { ...mergeSettingsChanges(preferences, original, edited), remembered: mergeRememberedChanges(saved, before, mine) }
}

/** UI changes are edits against the last acknowledged server state, never an unqualified replacement. */
export function createUiSettingsSynchronizer(deps: UiSyncDependencies, debounceMs: number, initialBaseline?: UiState) {
  let baseline = initialBaseline ? structuredClone(initialBaseline) : null
  let timer: ReturnType<typeof setTimeout> | null = null
  let pending: AbortController | null = null
  let applying = false
  let blocked = false
  let disposed = false

  function clearTimer() {
    if (timer !== null) clearTimeout(timer)
    timer = null
  }

  function apply(state: UiState) {
    if (settingsValuesEqual(deps.readLocal(), state)) return
    applying = true
    try { deps.applyLocal(structuredClone(state)) } finally { applying = false }
  }

  function fail(cause: unknown) {
    blocked = true
    clearTimer()
    deps.onError(cause instanceof Error ? cause : new Error('Interface settings could not be saved.'))
  }

  function schedule() {
    clearTimer()
    if (disposed || blocked || pending || !baseline || settingsValuesEqual(deps.readLocal(), baseline)) return
    timer = setTimeout(() => { timer = null; void flush() }, debounceMs)
  }

  function receive(state: UiState) {
    if (disposed || pending) return
    try {
      const next = baseline ? mergeLocal(state, baseline, deps.readLocal()) : state
      baseline = structuredClone(state)
      apply(next)
      blocked = false
      deps.onError(null)
      schedule()
    } catch (cause) { fail(cause) }
  }

  async function flush() {
    clearTimer()
    if (disposed || blocked || pending || !baseline) return
    const state = structuredClone(deps.readLocal())
    if (settingsValuesEqual(state, baseline)) return
    const original = structuredClone(baseline)
    const controller = new AbortController()
    pending = controller
    try {
      const saved = await deps.save(state, original, controller.signal)
      if (disposed || controller.signal.aborted) return
      // New local edits made during the request are relative to its submitted state.
      baseline = state
      pending = null
      receive(saved)
      deps.onSaved(structuredClone(saved))
    } catch (cause) {
      if (!disposed && !controller.signal.aborted) fail(cause)
    } finally {
      if (pending === controller) pending = null
      if (!disposed) schedule()
    }
  }

  return {
    receive,
    localChanged() {
      if (disposed || applying) return
      blocked = false
      schedule()
    },
    flush,
    async retry() {
      if (disposed) return
      blocked = false
      deps.onError(null)
      await flush()
    },
    loadSaved(state: UiState) {
      if (disposed) return
      pending?.abort()
      pending = null
      clearTimer()
      baseline = structuredClone(state)
      apply(state)
      blocked = false
      deps.onError(null)
    },
    dispose() {
      disposed = true
      clearTimer()
      pending?.abort()
      pending = null
    },
  }
}
