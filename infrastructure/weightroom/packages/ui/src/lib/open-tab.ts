import { createContext, useContext } from 'react'

/** What a framed Model Library sends a host to open a model in a new tab of the host. */
export const OPEN_TAB_MESSAGE = 'weightroom:open-tab'
/** What a framed Model Library sends its host when a request came back 401: the host signs it in again with a fresh code. */
export const SIGNED_OUT_MESSAGE = 'weightroom:signed-out'

/** Native host tab integration when the Model Library UI is rendered directly inside AIStudio (no iframe). */
export type OpenTabHandler = {
  openTab: (route: string, title: string) => void
  linkForRoute?: (route: string) => string
}

const OpenTabContext = createContext<OpenTabHandler | null>(null)

export const OpenTabProvider = OpenTabContext.Provider

export function useOpenTabHandler(): OpenTabHandler | null {
  return useContext(OpenTabContext)
}

/** Whether a host app frames this page. */
export function isFramed(): boolean {
  return typeof window !== 'undefined' && window.self !== window.top
}

/** The full URL of this page at a hash route (`/browse/civitai/376130`; no origin or path of the host). */
export function urlOfRoute(route: string): string {
  return `${location.href.split('#')[0]}#${route}`
}

/**
 * Open a hash route in a new tab: a browser tab when standalone, a tab of the host when framed
 * (a same-origin message; the host opens it and keeps its own route per tab).
 */
export function openRouteInNewTab(route: string, title: string): void {
  if (isFramed()) parent.postMessage({ type: OPEN_TAB_MESSAGE, route, title }, location.origin)
  else window.open(urlOfRoute(route), '_blank', 'noopener')
}
