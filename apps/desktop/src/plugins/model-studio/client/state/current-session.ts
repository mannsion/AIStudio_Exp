import { usePluginHostSelector } from '~/lib/plugins/host/context'

/** The session the route shows (/studio/lora/$sessionId). */
export const FORGE_SESSION_ROUTE = /^\/studio\/lora\/([^/]+)\/?$/

/** The session id of a path, or '' when the path is not a session's page. */
export function sessionOfPath(pathname: string): string {
  const id = FORGE_SESSION_ROUTE.exec(pathname.split('?')[0]!)?.[1]
  return id ? decodeURIComponent(id) : ''
}

/** The session the open page shows, '' elsewhere. */
export function useCurrentForgeSessionId(): string {
  return sessionOfPath(usePluginHostSelector((state) => state.location.pathname))
}
