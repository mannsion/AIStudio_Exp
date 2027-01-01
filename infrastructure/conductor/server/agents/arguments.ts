/**
 * Tool-call arguments as the model meant them. A local model's tool-call markup sometimes leaks into a value when the
 * model writes a parameter tag the server's parser does not expect (`<parameter name="query">` where the chat template
 * asks for `<parameter=query>`): the next parameter then arrives inside the previous value
 * (`limit: "12 <parameter name=\"query\">cinematic"`). Such values are split back into their parameters, and a scalar
 * written as text where the tool's schema wants a number or a boolean ("12", "true", "True") is converted; an empty value for
 * an optional parameter that is not text means the model left it out, so it is dropped. Anything else passes as it came;
 * the tool's own validation reports what is still wrong.
 */

const TAG = /<parameter(?:=|\s+name=)["']?([A-Za-z_][\w-]*)["']?\s*>/g
const CLOSING = /\s*<\/(?:parameter|function|tool_call)>\s*/g
const clean = (text: string) => text.replace(CLOSING, ' ').trim()

export function repairArguments(args: unknown, schema: Record<string, unknown>): unknown {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return args
  const repaired: Record<string, unknown> = {}
  const leaked: [string, string][] = []
  for (const [key, value] of Object.entries(args)) {
    if (typeof value !== 'string' || !/<parameter[=\s]/.test(value)) { repaired[key] = value; continue }
    // [own value, name, value, name, value, …]
    const parts = value.split(TAG)
    repaired[key] = clean(parts[0])
    for (let index = 1; index + 1 < parts.length; index += 2) leaked.push([parts[index], clean(parts[index + 1])])
  }
  for (const [key, value] of leaked) if (!(key in repaired)) repaired[key] = value
  const properties = (schema.properties ?? {}) as Record<string, { type?: string | string[] } | undefined>
  const required = new Set(Array.isArray(schema.required) ? schema.required as string[] : [])
  for (const [key, value] of Object.entries(repaired)) {
    if (typeof value !== 'string') continue
    const types = [properties[key]?.type ?? []].flat()
    if (types.includes('string')) continue
    const text = value.trim()
    if (text === '' && !required.has(key)) { delete repaired[key]; continue }
    if ((types.includes('number') || types.includes('integer')) && text !== '' && Number.isFinite(Number(text))) repaired[key] = Number(text)
    else if (types.includes('boolean') && /^(true|false)$/i.test(text)) repaired[key] = text.toLowerCase() === 'true'
  }
  return repaired
}

const CALL_BLOCK = /<tool_call>\s*<function=([A-Za-z_][\w-]*)>([\s\S]*?)<\/function>\s*<\/tool_call>/g
const PARAMETER = /<parameter=([A-Za-z_][\w-]*)>\n?([\s\S]*?)\n?<\/parameter>/g

/**
 * Tool calls a model wrote inside its reasoning instead of making them: the local Qwen-family model sometimes ends its
 * thinking with a complete `<tool_call>` block in its chat template's format and then sends neither a call nor text, which
 * would end the turn mid-task. Complete blocks naming a known tool are read back as calls; parameter values stay text
 * (repairArguments converts them by the tool's schema) except null, objects and arrays, which are JSON.
 */
export function toolCallsInReasoning(reasoning: string, known: (name: string) => boolean): { name: string; arguments: Record<string, unknown> }[] {
  const calls: { name: string; arguments: Record<string, unknown> }[] = []
  for (const block of reasoning.matchAll(CALL_BLOCK)) {
    if (!known(block[1])) continue
    const args: Record<string, unknown> = {}
    for (const parameter of block[2].matchAll(PARAMETER)) {
      const raw = parameter[2].trim()
      let value: unknown = raw
      if (raw === 'null' || /^[[{]/.test(raw)) { try { value = JSON.parse(raw) } catch { /* text after all */ } }
      args[parameter[1]] = value
    }
    calls.push({ name: block[1], arguments: args })
  }
  return calls
}
