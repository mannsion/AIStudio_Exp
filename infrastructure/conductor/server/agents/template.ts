/**
 * The agent docs template language, as the app defines it (apps/desktop/src/lib/agent-docs/format.ts):
 * `{{name}}` values, `{{#name}}…{{/name}}` kept when the value is set, `{{^name}}…{{/name}}` when it is not.
 * Conductor renders only the `session` templates the app sends with a turn plan; the words stay app-owned.
 */
export type TemplateValue = string | number | boolean | null | undefined | readonly string[]

const TAG = /\{\{\s*([#^/]?)\s*([a-z][a-z0-9_]*)\s*\}\}/gi
const isSet = (value: TemplateValue) => Array.isArray(value) ? value.length > 0 : Boolean(value)
const asText = (value: TemplateValue) => Array.isArray(value) ? value.join(', ') : value === null || value === undefined || value === false ? '' : String(value)

export function renderTemplate(template: string, values: Record<string, TemplateValue>): string {
  const open: string[] = []
  for (const [, kind, name] of template.matchAll(TAG)) {
    if (!Object.hasOwn(values, name)) throw new Error(`{{${kind}${name}}} is not a value this section offers.`)
    if (kind === '#' || kind === '^') open.push(name)
    else if (kind === '/' && open.pop() !== name) throw new Error(`{{/${name}}} closes the wrong section.`)
  }
  if (open.length) throw new Error(`{{#${open[0]}}} is never closed.`)
  let output = template
  while (true) {
    const next = output.replace(/\{\{\s*([#^])\s*([a-z][a-z0-9_]*)\s*\}\}((?:(?!\{\{\s*[#^])[\s\S])*?)\{\{\s*\/\s*\2\s*\}\}/gi,
      (_, kind: string, name: string, body: string) => (kind === '#') === isSet(values[name]) ? body : '')
    if (next === output) break
    output = next
  }
  const inserted: string[] = []
  return output
    .replace(/\{\{\s*([a-z][a-z0-9_]*)\s*\}\}/gi, (_, name: string) => `\u0000${inserted.push(asText(values[name])) - 1}\u0000`)
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
    .replace(/\u0000(\d+)\u0000/g, (_, index: string) => inserted[Number(index)])
    .trim()
}
