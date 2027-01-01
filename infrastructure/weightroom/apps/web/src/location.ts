/**
 * The app's location: `#/<section>/<route>` (hash only, so it works behind any proxy prefix and in
 * an iframe). Every entry this app writes is marked in `history.state`; a marked entry is
 * `canonical` (it says exactly what to show), an unmarked one (a host setting `#/browse`, a
 * sidebar click, a fresh load) is just "this section, as it was left" — see `useRoutedState` in
 * packages/ui. Going to the entry this one was opened from pops history instead of pushing, so
 * "Back to results" and the browser's Back button are the same step — except in a frame: there the
 * session history is the host's too (AIStudio switches its own screens and sets this frame's hash), so a
 * pop could land on a host entry and leave weightroom for another screen. Framed, that step replaces
 * this entry with the one it was opened from, and weightroom's own Back always stays in weightroom.
 */
export type Place = { section: string; route: string; canonical: boolean }

type Mark = { canonical: boolean; from?: string }

const MARK = 'weightroom'

function markOf(): Mark | undefined {
  const state = history.state as Record<string, unknown> | null
  return state && typeof state === 'object' ? state[MARK] as Mark | undefined : undefined
}

export function readPlace(): Place {
  const [section = '', ...route] = location.hash.replace(/^#\/?/, '').split('/')
  return { section, route: route.join('/'), canonical: markOf()?.canonical === true }
}

export function hashOf(section: string, route: string): string {
  return `#/${section}${route ? `/${route}` : ''}`
}

/** Shown inside another page (AIStudio's Models tab): its history is not ours alone. */
function framed(): boolean {
  try {
    return window.top !== window.self
  } catch {
    return true
  }
}

export function go(section: string, route: string, options: { replace?: boolean; canonical: boolean }): void {
  const url = hashOf(section, route)
  const current = markOf()
  const back = !options.replace && current?.from === url
  if (back && !framed()) {
    history.back()
    return
  }
  const replace = options.replace || back || url === location.hash
  // a framed step back lands where this entry came from, which is not known to have come from anywhere
  const mark: Mark = { canonical: options.canonical, from: back ? undefined : replace ? current?.from : location.hash }
  const state = { ...(history.state && typeof history.state === 'object' ? history.state : {}), [MARK]: mark }
  if (replace) history.replaceState(state, '', url)
  else history.pushState(state, '', url)
}
