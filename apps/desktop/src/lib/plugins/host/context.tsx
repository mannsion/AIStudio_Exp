import { useCallback, useContext, useMemo, useEffect, useSyncExternalStore, type AnchorHTMLAttributes, type ReactNode } from 'react'
import type { PluginDockContribution, PluginHost, PluginHostSnapshot, PluginWorkspaceContribution } from './contracts'
import { stableContext } from '~/lib/stable-context'

const Context = stableContext<PluginHost | null>('plugin-host', null)

export function PluginHostProvider({ host, children }: { host: PluginHost; children: ReactNode }) {
  return <Context.Provider value={host}>{children}</Context.Provider>
}

export function usePluginHost(): PluginHost {
  const host = useContext(Context)
  if (!host) throw new Error('Plugin components must be rendered in their host boundary.')
  return host
}

/** The whole host state; the component re-renders on any change of it. Prefer `usePluginHostSelector` for one part. */
export function usePluginHostState() {
  const host = usePluginHost()
  return useSyncExternalStore(host.subscribe, host.snapshot, host.snapshot)
}

/**
 * One part of the host state (the path, the workspace, a dock): the component re-renders only when that part changes
 * (`Object.is`), not on every change of the host state. `select` returns a primitive or an object the snapshot keeps.
 */
export function usePluginHostSelector<T>(select: (state: PluginHostSnapshot) => T): T {
  const host = usePluginHost()
  const read = () => select(host.snapshot())
  return useSyncExternalStore(host.subscribe, read, read)
}

/** One remembered value of the plugin and its setter; the component re-renders only when that value changes. */
export function usePluginRemembered(key: string, fallback = ''): [string, (value: string) => void] {
  const host = usePluginHost()
  const read = () => host.state.get(key, fallback)
  const value = useSyncExternalStore(host.subscribe, read, read)
  const remember = useCallback((next: string) => host.state.remember(key, next), [host, key])
  return [value, remember]
}

/** A remembered true/false: `'1'` is true. The setter is stable; the component re-renders only when the value flips. */
export function usePluginRememberedBool(key: string, fallback = false): [boolean, (value: boolean) => void] {
  const [stored, remember] = usePluginRemembered(key, fallback ? '1' : '0')
  const set = useCallback((value: boolean) => remember(value ? '1' : '0'), [remember])
  return [stored === '1', set]
}

/**
 * A remembered JSON value. It is parsed once per stored string (so the same object returns until the text changes); a missing or
 * unreadable text gives `fallback`, which should be a constant. `check` (optional) rejects a value of the wrong shape.
 * The setter is stable.
 */
export function usePluginRememberedJson<T>(key: string, fallback: T, check?: (value: unknown) => value is T): [T, (value: T) => void] {
  const [stored, remember] = usePluginRemembered(key, '')
  const value = useMemo(() => {
    if (!stored) return fallback
    try {
      const parsed: unknown = JSON.parse(stored)
      return !check || check(parsed) ? parsed as T : fallback
    } catch { return fallback }
    // `fallback` and `check` are constants at the call site; the stored text is what changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stored])
  const set = useCallback((next: T) => remember(JSON.stringify(next)), [remember])
  return [value, set]
}

/** Memoize contributions in their owner component; disposal is generation-safe. */
export function usePluginDocks(contribution: PluginDockContribution | null) {
  const host = usePluginHost()
  useEffect(() => host.docks.publish(contribution), [host, contribution])
}

export function usePluginWorkspace(contribution: PluginWorkspaceContribution | null) {
  const host = usePluginHost()
  useEffect(() => host.workspace.contribute(contribution), [host, contribution])
}

/** Native link semantics remain available; normal activation goes through owner-scoped navigation. */
export function PluginLink({ href, onClick, ...props }: Omit<AnchorHTMLAttributes<HTMLAnchorElement>, 'href'> & { href: string }) {
  const host = usePluginHost()
  if (!href.startsWith('/') || href.startsWith('//') || href.includes('\\')) throw new Error('A plugin link requires a local application path.')
  return <a {...props} href={href} onClick={(event) => {
    onClick?.(event)
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || props.target || props.download) return
    event.preventDefault()
    void host.navigation.open(href)
  }} />
}
