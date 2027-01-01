type Entry<T> = { body: T; expiresAt: number; etag: string | null }

/** In-memory TTL cache for `json()`, keyed by URL plus whether auth applied (results can differ). */
export class JsonCache {
  #entries = new Map<string, Entry<unknown>>()

  key(url: string, authed: boolean): string {
    return `${authed ? '1' : '0'}:${url}`
  }

  get<T>(key: string): Entry<T> | null {
    const entry = this.#entries.get(key) as Entry<T> | undefined
    return entry ?? null
  }

  isFresh(entry: Entry<unknown>, now = Date.now()): boolean {
    return entry.expiresAt > now
  }

  set<T>(key: string, body: T, ttlMs: number, etag: string | null, now = Date.now()): void {
    this.#entries.set(key, { body, expiresAt: now + ttlMs, etag })
  }

  /** Refreshes the expiry of an existing entry after a 304, without changing its body. */
  revalidate(key: string, ttlMs: number, now = Date.now()): void {
    const entry = this.#entries.get(key)
    if (entry) entry.expiresAt = now + ttlMs
  }

  delete(key: string): void {
    this.#entries.delete(key)
  }
}
