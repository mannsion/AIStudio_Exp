/**
 * A plain JSON value: what records, journal entries and server functions carry as free-form data. Server functions refuse
 * `unknown` (it may not serialize), so free-form fields use this instead.
 */
export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue }
export type JsonObject = { [key: string]: JsonValue }

/** Stable JSON representation for content identities and exact recipe comparisons. */
export function canonicalJson(value: JsonValue): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`
  if (value && typeof value === 'object') return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key]!)}`).join(',')}}`
  return JSON.stringify(value)
}
