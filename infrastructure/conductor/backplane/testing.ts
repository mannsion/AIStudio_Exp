import { createEventHub } from './hub.ts'

/**
 * Tests only: the real event hub with a recorder. `messages` lists what was published (the hub itself keeps nothing);
 * `kv` is the hub's current config values; `setConnected(false)` takes in-process clients offline like a dropped socket.
 */
export function createTestHub() {
  const hub = createEventHub()
  const messages: { subject: string; data: Uint8Array }[] = []
  hub.client().listen('>', (message) => messages.push(message))
  return { hub, client: hub.client, messages, kv: hub.state, setConnected: hub.setConnected }
}
