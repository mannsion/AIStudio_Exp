/**
 * A derivation a part shows beside its main content (what changed since a take, whether a scene drawing is out of date), worked
 * out so that an odd record (a take kept by an older version, a missing field) shows the fallback and logs why, never a crashed view.
 */
export function tryOr<T>(what: string, work: () => T, fallback: T): T {
  try {
    return work()
  } catch (error) {
    console.error(`[scripts] ${what}`, error)
    return fallback
  }
}
