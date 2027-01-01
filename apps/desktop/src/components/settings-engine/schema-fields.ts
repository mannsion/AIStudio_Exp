import * as v from 'valibot'

/**
 * What the structured editor learns from a document's valibot schema at one place in the value: which control fits
 * (a choice, a switch, a bounded number, text, a fixed value) and whether a node's keys are fixed (an object) or open
 * (a record or a list). Reads the schema objects valibot builds; unknown shapes fall back to the value's own kind.
 */

type Schema = v.GenericSchema & { type: string; pipe?: readonly { type: string; requirement?: unknown }[]; wrapped?: Schema; entries?: Record<string, Schema>; value?: Schema; item?: Schema; options?: readonly unknown[]; literal?: unknown; key?: string; default?: unknown }

export type Choice = { value: string | number | boolean }
export type FieldControl =
  | { kind: 'choice'; choices: Choice[]; optional: boolean }
  | { kind: 'boolean' }
  | { kind: 'number'; min?: number; max?: number; step?: number }
  | { kind: 'text'; max?: number }
  | { kind: 'fixed' }
  | { kind: 'unknown' }

const asSchema = (schema: unknown): Schema | null => schema && typeof schema === 'object' && 'type' in schema ? schema as Schema : null

/** Optional, nullable and nullish wrappers removed. */
function unwrap(schema: Schema | null): Schema | null {
  let current = schema
  while (current && ['optional', 'nullable', 'nullish', 'exact_optional'].includes(current.type)) current = asSchema(current.wrapped)
  return current
}

function requirement(schema: Schema, type: string): unknown {
  return schema.pipe?.find((action) => action.type === type)?.requirement
}

/** The literal values a schema allows when it is a closed set (a picklist, literals, or a union of them). */
function choicesOf(schema: Schema): Choice[] | null {
  if (schema.type === 'picklist') return (schema.options ?? []).map((value) => ({ value: value as Choice['value'] }))
  if (schema.type === 'literal') return [{ value: schema.literal as Choice['value'] }]
  if (schema.type === 'union') {
    const parts = (schema.options ?? []).map((option) => { const inner = unwrap(asSchema(option)); return inner ? choicesOf(inner) : null })
    return parts.every(Boolean) ? parts.flat() as Choice[] : null
  }
  return null
}

export function describeField(input: unknown): FieldControl {
  const raw = asSchema(input)
  const schema = unwrap(raw)
  if (!schema) return { kind: 'unknown' }
  const optional = raw !== schema
  const choices = choicesOf(schema)
  if (choices) return choices.length === 1 ? { kind: 'fixed' } : { kind: 'choice', choices, optional }
  if (schema.type === 'boolean') return { kind: 'boolean' }
  if (schema.type === 'number') {
    const min = requirement(schema, 'min_value'), max = requirement(schema, 'max_value')
    return { kind: 'number', ...(typeof min === 'number' ? { min } : {}), ...(typeof max === 'number' ? { max } : {}), ...(schema.pipe?.some((action) => action.type === 'integer') ? { step: 1 } : {}) }
  }
  if (schema.type === 'string') { const max = requirement(schema, 'max_length'); return { kind: 'text', ...(typeof max === 'number' ? { max } : {}) } }
  return { kind: 'unknown' }
}

export type SchemaIssue = { path: string[]; message: string }

/** Where a value breaks its schema (the same check saving runs), so the editor can mark the rows before Save. */
export function schemaIssues(schema: unknown, value: unknown): SchemaIssue[] {
  if (!asSchema(schema)) return []
  const result = v.safeParse(schema as v.GenericSchema, value)
  return result.success ? [] : result.issues.map((issue) => ({ path: (issue.path ?? []).map((item) => String(item.key)), message: issue.message }))
}

/** Whether a node's keys are the schema's own (an object or a variant of objects: no adding or removing them). */
export function fixedKeys(input: unknown): boolean {
  const schema = unwrap(asSchema(input))
  return Boolean(schema && ['object', 'strict_object', 'loose_object', 'variant'].includes(schema.type))
}

/** Whether null is an allowed value ("none": no LoRA, no custom prompt, the preset's clip skip). */
export function isNullable(input: unknown): boolean {
  for (let schema = asSchema(input); schema; schema = asSchema(schema.wrapped)) {
    if (schema.type === 'nullable' || schema.type === 'nullish') return true
    if (!['optional', 'exact_optional'].includes(schema.type)) return false
  }
  return false
}

/**
 * The value a new entry of this schema starts with: its declared default, else null where null is allowed, else the
 * first choice, false, the lowest allowed number, '' or an object of its entries' starting values.
 */
export function emptyValue(input: unknown): unknown {
  const schema = asSchema(input)
  if (!schema) return null
  if ((schema.type === 'optional' || schema.type === 'exact_optional') && schema.default !== undefined) return typeof schema.default === 'function' ? null : schema.default
  if (['optional', 'exact_optional'].includes(schema.type)) return emptyValue(schema.wrapped)
  if (schema.type === 'nullable' || schema.type === 'nullish') return null
  return filledValue(schema)
}

/** Like `emptyValue`, but a value even where null is allowed (what "Set" puts in place of none). */
export function filledValue(input: unknown): unknown {
  const schema = unwrap(asSchema(input))
  if (!schema) return null
  const choices = choicesOf(schema)
  if (choices?.length) return choices[0]!.value
  switch (schema.type) {
    case 'boolean': return false
    case 'number': { const min = requirement(schema, 'min_value'); return typeof min === 'number' ? min : 0 }
    case 'string': return ''
    case 'array': return []
    case 'record': return {}
    case 'object': case 'strict_object': case 'loose_object': return Object.fromEntries(Object.entries(schema.entries ?? {}).map(([key, entry]) => [key, emptyValue(entry)]))
    case 'variant': case 'union': return filledValue((schema.options ?? [])[0])
    default: return null
  }
}

export type VariantField = { key: string; choice: unknown; options: { value: Choice['value']; schema: unknown }[] }

/** A variant of objects told apart by `key` (`edit.use`): its choices, so switching it reshapes the object. */
export function variantOf(input: unknown): VariantField | null {
  const schema = unwrap(asSchema(input))
  if (schema?.type !== 'variant' || !schema.key) return null
  const options = (schema.options ?? []).flatMap((option) => {
    const literal = unwrap(asSchema(asSchema(option)?.entries?.[schema.key!]))
    return literal?.type === 'literal' ? [{ value: literal.literal as Choice['value'], schema: option }] : []
  })
  return { key: schema.key, choice: { type: 'picklist', options: options.map((option) => option.value) }, options }
}

/** The object for another variant choice: that choice's starting values, keeping the values both choices share. */
export function switchVariant(current: Record<string, unknown>, variant: VariantField, value: Choice['value']): Record<string, unknown> {
  const option = variant.options.find((item) => item.value === value)
  const next = option ? filledValue(option.schema) as Record<string, unknown> : { ...current }
  for (const key of Object.keys(next)) if (Object.hasOwn(current, key)) next[key] = current[key]
  next[variant.key] = value
  return next
}

/** The schema of the value at `key` under a node (an object's entry, a record's value, a list's item). */
export function childSchema(input: unknown, key: string): unknown {
  const schema = unwrap(asSchema(input))
  if (!schema) return null
  if (schema.entries) return schema.entries[key] ?? null
  if (schema.type === 'record') return schema.value ?? null
  if (schema.type === 'array') return schema.item ?? null
  if (schema.type === 'union' || schema.type === 'variant') {
    for (const option of schema.options ?? []) { const found = childSchema(option, key); if (found) return found }
  }
  return null
}
