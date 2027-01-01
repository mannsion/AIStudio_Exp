/**
 * JSON schema for a tool's valibot input, as the model reads it. Conductor offers the app's workspace tools
 * to the model with these schemas; the app still validates every call with the valibot schema itself before
 * the tool runs, so this only has to describe the subset the toolsets use (objects, records, strings, numbers,
 * booleans, arrays, tuples, picklists, optional/nullable and length/value bounds). Every value it describes has
 * a type: OpenAI refuses a tool schema with an untyped property (the ChatGPT sign-in answers "Bad Request").
 */
type Node = {
  type?: string
  entries?: Record<string, Node>
  item?: Node
  items?: Node[]
  value?: Node
  wrapped?: Node
  options?: unknown[]
  literal?: unknown
  default?: unknown
  pipe?: { kind?: string; type?: string; requirement?: unknown }[]
}

const OPTIONAL = new Set(['optional', 'exact_optional', 'nullish', 'undefinedable'])

export function toJsonSchema(schema: unknown): Record<string, unknown> {
  const node = schema as Node
  const out: Record<string, unknown> = {}
  switch (node.type) {
    case 'string': out.type = 'string'; break
    case 'number': out.type = 'number'; break
    case 'boolean': out.type = 'boolean'; break
    case 'literal': {
      out.const = node.literal
      if (typeof node.literal === 'string') { out.type = 'string'; out.enum = [node.literal]; delete out.const }
      break
    }
    case 'picklist': out.type = typeof node.options?.[0] === 'number' ? 'number' : 'string'; out.enum = node.options; break
    case 'array': out.type = 'array'; out.items = toJsonSchema(node.item); break
    case 'tuple': case 'strict_tuple': case 'loose_tuple': {
      // a fixed-length list: its items' one schema (or the choice of them), and exactly that many
      const items = (node.items ?? []).map(toJsonSchema)
      const same = items.every((item) => JSON.stringify(item) === JSON.stringify(items[0]))
      out.type = 'array'
      out.items = items.length && same ? items[0] : { anyOf: items }
      out.minItems = items.length
      out.maxItems = items.length
      break
    }
    case 'record': out.type = 'object'; out.additionalProperties = toJsonSchema(node.value); break
    case 'object': case 'strict_object': case 'loose_object': {
      const entries = node.entries ?? {}
      out.type = 'object'
      out.properties = Object.fromEntries(Object.entries(entries).map(([key, value]) => [key, toJsonSchema(value)]))
      const required = Object.entries(entries).filter(([, value]) => !OPTIONAL.has(value.type ?? '') && value.type !== 'nullable').map(([key]) => key)
      if (required.length) out.required = required
      if (node.type === 'strict_object') out.additionalProperties = false
      break
    }
    case 'optional': case 'exact_optional': case 'undefinedable': case 'nullable': case 'nullish': {
      // absent means none: the model sees the wrapped type alone, and is told to omit it
      const inner = toJsonSchema(node.wrapped)
      if (node.default !== undefined && typeof node.default !== 'function') inner.default = node.default
      else {
        const note = 'Omit for none.'
        inner.description = typeof inner.description === 'string' ? `${inner.description} ${note}` : note
      }
      return inner
    }
    case 'union': return unionSchema((node.options ?? []).map(toJsonSchema))
    default: break
  }
  for (const action of node.pipe?.slice(1) ?? []) {
    // a word read leniently and then checked against its choices (`pipe(string, transform, picklist)`): the model sees the choices
    const choices = action.kind === 'schema' ? (action.type === 'picklist' ? action as Node : OPTIONAL.has(action.type ?? '') && (action as Node).wrapped?.type === 'picklist' ? (action as Node).wrapped! : null) : null
    if (choices?.options) { out.enum = choices.options; continue }
    if (action.kind !== 'validation') continue
    const value = action.requirement
    if (action.type === 'integer') out.type = 'integer'
    else if (action.type === 'min_length') out[out.type === 'array' ? 'minItems' : 'minLength'] = value
    else if (action.type === 'max_length') out[out.type === 'array' ? 'maxItems' : 'maxLength'] = value
    else if (action.type === 'min_value') out.minimum = value
    else if (action.type === 'max_value') out.maximum = value
    else if (action.type === 'regex' && value instanceof RegExp) out.pattern = value.source
  }
  return out
}

/** A union as one explicit type when it is only words and numbers; anyOf only when it must be. */
function unionSchema(options: Record<string, unknown>[]): Record<string, unknown> {
  const words = (option: Record<string, unknown>) => Array.isArray(option.enum) && option.type === 'string' ? option.enum as string[] : null
  const numeric = (option: Record<string, unknown>) => option.type === 'number' || option.type === 'integer'
  if (!options.length || !options.every((option) => option.type === 'string' || numeric(option))) return { anyOf: options }
  const listed = options.flatMap((option) => words(option) ?? [])
  const unlisted = options.some((option) => option.type === 'string' && !words(option))
  const number = options.some(numeric)
  if (!number && !unlisted) return { type: 'string', enum: listed }
  const out: Record<string, unknown> = { type: 'string' }
  if (listed.length) out.description = `One of: ${listed.join(', ')}${number ? ', or a number' : ''}.`
  else if (number) out.description = 'Text or a number.'
  return out
}
