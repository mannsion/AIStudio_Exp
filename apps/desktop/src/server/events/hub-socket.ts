import { createSocketTransport } from '../../../../../infrastructure/conductor/backplane/socket'
import type { EventTransport } from '../../../../../infrastructure/conductor/backplane/transport'

/**
 * The app's connection to the event hub in Conductor: one WebSocket to Conductor's `/events/socket`, at the same address
 * and with the same token as every other Conductor call (through the gateway, so the release container and host Vite in
 * `bun run dev` connect the same way). Until Conductor is up there is no token or nothing answers: the transport keeps
 * retrying and the bus stays in-process meanwhile.
 */
export function createAppEventTransport(): EventTransport {
  return createSocketTransport({
    target: async () => {
      const { aiProxyConfig } = await import('~/server/ai-proxy/client')
      const { baseUrl, token } = aiProxyConfig()
      if (!token) throw new Error('Conductor has not started yet.')
      return { url: `${baseUrl.replace(/^http/, 'ws')}/events/socket`, token }
    },
  })
}
