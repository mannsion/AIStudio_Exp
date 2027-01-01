/**
 * The backplane transport both services use to reach the event hub in Conductor (hub.ts): Conductor in process
 * (`hub.client()`), the app over a WebSocket (socket.ts). Fire and forget: a published event reaches the subscribers
 * connected right then and is gone; nothing is stored or replayed. Subjects and config keys are in `contract.ts`.
 */

export type BusMessage = { subject: string; data: Uint8Array; seq: number }
export type KvChange = { key: string; value: Uint8Array | null; revision: number }

export type EventTransport = {
  connected(): boolean
  /** Fires on every (re)connect and disconnect. */
  onStatus(listener: (connected: boolean) => void): () => void
  /** Publishes an event to whoever is subscribed now; resolves its sequence (order only). Rejects while disconnected. */
  publish(subject: string, data: Uint8Array): Promise<number>
  /** The hub's current sequence: `first` is the next one, `last` the latest; nothing before `first` can be read back. */
  streamInfo(): Promise<{ first: number; last: number }>
  /** Every event from now on, in order (`startSeq` is kept for the bus's bookkeeping; nothing earlier is replayed). */
  follow(startSeq: number, onMessage: (message: BusMessage) => void): () => void
  /** Live events on subjects matching `filter` (`*` one token, `>` the rest) from now on, renewed across reconnects. */
  listen(filter: string, onMessage: (message: { subject: string; data: Uint8Array }) => void): () => void
  /** Current state the app hands Conductor (one value per key, replaced on write). */
  kvPut(key: string, value: Uint8Array): Promise<number>
  kvDelete(key: string): Promise<void>
  /** Current values of keys matching `filter`, then every change. */
  kvWatch(filter: string, onChange: (change: KvChange) => void): () => void
  close(): Promise<void>
}

/** Subject wildcard match (`*` one token, `>` the rest). */
export function subjectMatches(filter: string, subject: string): boolean {
  const want = filter.split('.')
  const have = subject.split('.')
  for (let index = 0; index < want.length; index++) {
    if (want[index] === '>') return have.length > index
    if (index >= have.length || (want[index] !== '*' && want[index] !== have[index])) return false
  }
  return want.length === have.length
}
