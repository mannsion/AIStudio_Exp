function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/** Object key order and omitted undefined properties do not make settings different. */
export function settingsValuesEqual(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true
  if (Array.isArray(left) && Array.isArray(right)) return left.length === right.length && left.every((value, index) => settingsValuesEqual(value, right[index]))
  if (!record(left) || !record(right)) return false
  const leftKeys = Object.keys(left).filter((key) => left[key] !== undefined).sort()
  const rightKeys = Object.keys(right).filter((key) => right[key] !== undefined).sort()
  return leftKeys.length === rightKeys.length && leftKeys.every((key, index) => key === rightKeys[index] && settingsValuesEqual(left[key], right[key]))
}

function identified(items: unknown[]): items is Array<Record<string, unknown> & { id: string }> {
  return items.every((item) => record(item) && typeof item.id === 'string') && new Set(items.map((item) => (item as { id: string }).id)).size === items.length
}

function merge(current: unknown, baseline: unknown, desired: unknown, path: string): unknown {
  if (settingsValuesEqual(desired, baseline)) return current
  if (settingsValuesEqual(current, baseline) || settingsValuesEqual(current, desired)) return desired
  if (record(current) && record(baseline) && record(desired)) {
    const output: Record<string, unknown> = Object.create(null)
    for (const key of new Set([...Object.keys(current), ...Object.keys(baseline), ...Object.keys(desired)])) {
      const result = merge(current[key], baseline[key], desired[key], `${path}.${key}`)
      if (result !== undefined) output[key] = result
    }
    return output
  }
  if (Array.isArray(current) && Array.isArray(baseline) && Array.isArray(desired) && identified(current) && identified(baseline) && identified(desired)) {
    const original = new Map(baseline.map((item) => [item.id, item]))
    const requested = new Map(desired.map((item) => [item.id, item]))
    const latest = new Map(current.map((item) => [item.id, item]))
    const order = [...current.map((item) => item.id), ...desired.map((item) => item.id).filter((id) => !latest.has(id))]
    return order.flatMap((id) => {
      const item = merge(latest.get(id), original.get(id), requested.get(id), `${path}[${id}]`)
      return item === undefined ? [] : [item]
    })
  }
  throw new Error(`Settings changed concurrently at ${path}. Load the saved settings before changing this field.`)
}

/** Applies only edits made since the caller's baseline; conflicting simultaneous edits fail. */
export function mergeSettingsChanges<T>(current: T, baseline: T, desired: T): T {
  return merge(current, baseline, desired, 'settings') as T
}

/**
 * Remembered view choices (`remember` in src/store/app-store.ts) are not settings, so they never conflict: a key both sides changed
 * takes the newer write, except a JSON object of choices (a plugin keeps a session's choices in one), which merges field by field,
 * so writers of different choices (several tabs, or one tab's stale copy) keep each other's.
 */
export function mergeRememberedChanges(current: Readonly<Record<string, string>>, baseline: Readonly<Record<string, string>>, desired: Readonly<Record<string, string>>): Record<string, string> {
  const output: Record<string, string> = {}
  for (const key of new Set([...Object.keys(current), ...Object.keys(baseline), ...Object.keys(desired)])) {
    const text = mergeRememberedText(current[key], baseline[key], desired[key])
    if (text) output[key] = text
  }
  return output
}

function choicesOf(text: string | undefined): Record<string, unknown> | undefined {
  if (!text) return undefined
  try {
    const value: unknown = JSON.parse(text)
    return record(value) ? value : undefined
  } catch { return undefined }
}

function mergeRememberedText(current: string | undefined, baseline: string | undefined, desired: string | undefined): string | undefined {
  if (desired === baseline) return current
  if (current === baseline || current === desired) return desired
  const now = choicesOf(current)
  const before = baseline === undefined ? {} : choicesOf(baseline)
  const next = choicesOf(desired)
  return now && before && next ? JSON.stringify(mergeChoices(now, before, next)) : desired
}

function mergeChoices(current: Record<string, unknown>, baseline: Record<string, unknown>, desired: Record<string, unknown>): Record<string, unknown> {
  const output: Record<string, unknown> = {}
  for (const key of new Set([...Object.keys(current), ...Object.keys(baseline), ...Object.keys(desired)])) {
    const value = mergeChoice(current[key], baseline[key], desired[key])
    if (value !== undefined) output[key] = value
  }
  return output
}

function mergeChoice(current: unknown, baseline: unknown, desired: unknown): unknown {
  if (settingsValuesEqual(desired, baseline)) return current
  if (settingsValuesEqual(current, baseline) || settingsValuesEqual(current, desired)) return desired
  if (record(current) && record(baseline) && record(desired)) return mergeChoices(current, baseline, desired)
  return desired
}
