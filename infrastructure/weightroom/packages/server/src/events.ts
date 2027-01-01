import type { ServerEvent } from './contract.ts'

/** Fan-out of server events to every SSE subscriber; slow subscribers drop events rather than buffer forever. */
export function createEventHub() {
  const listeners = new Set<(event: ServerEvent) => void>()
  return {
    publish(event: ServerEvent) {
      for (const listener of [...listeners]) {
        try {
          listener(event)
        } catch {
          listeners.delete(listener)
        }
      }
    },
    subscribe(listener: (event: ServerEvent) => void): () => void {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    get size() {
      return listeners.size
    },
  }
}

export type EventHub = ReturnType<typeof createEventHub>
