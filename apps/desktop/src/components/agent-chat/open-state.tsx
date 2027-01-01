import { type ReactNode, useContext, useMemo, useState, useSyncExternalStore } from 'react'
import { usePluginHost } from '~/lib/plugins/host/context'
import { stableContext } from '~/lib/stable-context'

/**
 * Which parts of a chat's turn logs the user opened or closed (a turn, a loop image, a step's thinking), remembered in
 * the plugin's state so a reload or a tab switch shows the log as it was left. Only the user's own choices are stored;
 * everything else follows its default (a running turn open, a finished one closed). The map keeps the newest choices.
 *
 * The store is one stable object per chat and each line subscribes to its own id: opening one line re-renders that
 * line only, and nothing re-renders when the chat itself does (a streamed word must never redraw the whole log).
 */
export type OpenStore = {
  get(id: string): boolean | undefined
  set(id: string, open: boolean): void
  subscribe(listener: () => void): () => void
}

const OpenStateContext = stableContext<OpenStore | null>('agent-chat-open-state', null)

const KEY = 'agent-chat.open'
/** Choices kept, newest last: enough for the turns a user looks back at, small enough for one remembered value. */
const KEPT = 240

function parse(value: string): Record<string, 0 | 1> {
  try {
    const parsed = JSON.parse(value)
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
  } catch { return {} }
}

/** The plugin's remembered choices (one value under `agent-chat.open`) as a store, for `OpenStateProvider`. */
export function useRememberedOpenStore(): OpenStore {
  const host = usePluginHost()
  return useMemo(() => {
    let raw = host.state.get(KEY, '{}')
    let map = parse(raw)
    const listeners = new Set<() => void>()
    let unwatch: (() => void) | null = null
    const notify = () => { for (const listener of [...listeners]) listener() }
    // a change made elsewhere (another tab of the same plugin) arrives through the host's snapshot
    const refresh = () => {
      const next = host.state.get(KEY, '{}')
      if (next === raw) return
      raw = next
      map = parse(next)
      notify()
    }
    return {
      get: (id) => id in map ? map[id] === 1 : undefined,
      set: (id, open) => {
        const next = Object.fromEntries(Object.entries(map).filter(([key]) => key !== id))
        next[id] = open ? 1 : 0
        raw = JSON.stringify(Object.fromEntries(Object.entries(next).slice(-KEPT)))
        map = parse(raw)
        notify()
        host.state.remember(KEY, raw)
      },
      subscribe: (listener) => {
        listeners.add(listener)
        unwatch ??= host.subscribe(refresh)
        return () => {
          listeners.delete(listener)
          if (!listeners.size && unwatch) { unwatch(); unwatch = null }
        }
      },
    }
  }, [host])
}

export function OpenStateProvider({ value, children }: { value: OpenStore; children: ReactNode }) {
  return <OpenStateContext.Provider value={value}>{children}</OpenStateContext.Provider>
}

const none = () => () => {}

/** Whether a part is open: the user's remembered choice, else `fallback`; the setter remembers the choice (local state without a provider). */
export function useOpen(id: string, fallback: boolean): [boolean, (open: boolean) => void] {
  const store = useContext(OpenStateContext)
  const remembered = useSyncExternalStore(store ? store.subscribe : none, () => store?.get(id), () => store?.get(id))
  const [local, setLocal] = useState<boolean | undefined>(undefined)
  const open = remembered ?? local ?? fallback
  return [open, (next) => { if (store) store.set(id, next); else setLocal(next) }]
}
