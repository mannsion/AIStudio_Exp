import type { Evidence, ProfileField } from '../../core/mod.ts'

/** Whitespace/case-normalized, so quoting across line wraps or a different case still matches. */
function normalize(text: string): string {
  return text.replace(/\s+/g, ' ').trim().toLowerCase()
}

/**
 * A field's evidence survives only if every quote actually appears in text a tool returned during
 * this run. `corpus` is every string the tools handed back (read_model/read_page/read_examples/
 * fetch_url results), kept verbatim. Pure: no I/O, no knowledge of models or families.
 */
export function quoteIsGrounded(quote: string, corpus: readonly string[]): boolean {
  const needle = normalize(quote)
  if (needle.length === 0) return false
  return corpus.some((text) => normalize(text).includes(needle))
}

export function evidenceIsGrounded(evidence: readonly Evidence[], corpus: readonly string[]): boolean {
  return evidence.length > 0 && evidence.every((item) => quoteIsGrounded(item.quote, corpus))
}

/** Drops a field whose evidence does not fully check out; keeps it (unchanged) otherwise. */
export function groundField<T>(field: ProfileField<T> | undefined, corpus: readonly string[]): ProfileField<T> | undefined {
  if (!field) return undefined
  return evidenceIsGrounded(field.evidence, corpus) ? field : undefined
}

/** Same rule for a list of fields (`warnings`): keeps only the grounded ones, drops the rest. */
export function groundFields<T>(fields: readonly ProfileField<T>[] | undefined, corpus: readonly string[]): ProfileField<T>[] | undefined {
  if (!fields) return undefined
  const kept = fields.filter((field) => evidenceIsGrounded(field.evidence, corpus))
  return kept.length > 0 ? kept : undefined
}
