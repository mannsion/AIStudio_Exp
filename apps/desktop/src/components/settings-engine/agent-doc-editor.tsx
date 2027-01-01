import { ArrowDown, ArrowUp, Braces, Plus, RotateCcw, Trash2, TriangleAlert } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { Tooltip, TooltipContent, TooltipTrigger } from '~/components/ui/tooltip'
import { agentDocSpec, validateAgentDoc, type SectionKind, type SectionSpec } from '~/lib/agent-docs/catalog'
import { checkTemplate, joinAgentDoc, notesText, parseAgentDoc, sectionKey, splitAgentDoc, type AgentDocParts } from '~/lib/agent-docs/format'
import { useCatalog } from '~/lib/catalog/context'
import { cn } from '~/lib/utils'
import { Badge } from '~/components/ui/badge'

/**
 * The guided editor of an agent document: its sections in their fixed order with locked headings, each with what it is
 * for and an editor that fits its kind (text, a template with its values as chips, a list of items, tags, key: value
 * fields). Wording is free; the structure cannot be broken: required sections cannot be removed or emptied, a template
 * only offers its own values and every problem shows on its section as you type (saving stays blocked until it is
 * fixed). Each section can go back to its default, and an optional section can be left to the default entirely.
 */

const KIND_LABEL: Record<SectionKind, string> = { template: 'Template', text: 'Text', list: 'List', tags: 'Tags', fields: 'Fields' }

type Section = AgentDocParts['sections'][number]

export function AgentDocEditor({ id, value, defaultValue, onChange, disabled = false }: { id: string; value: string; defaultValue: string | null; onChange: (value: string) => void; disabled?: boolean }) {
  const catalog = useCatalog()
  const docId = id.replace(/^agents\//, '')
  const spec = agentDocSpec(docId, catalog)
  const parts = useMemo(() => splitAgentDoc(value), [value])
  const defaults = useMemo(() => defaultValue ? splitAgentDoc(defaultValue) : null, [defaultValue])
  const meta = useMemo(() => parseAgentDoc(value), [value])
  const problems = useMemo(() => validateAgentDoc(docId, value, catalog), [docId, value, catalog])
  if (!spec) return <p className="p-5 text-small text-destructive">This is not an agent document the app reads.</p>

  const find = (list: Section[] | undefined, name: string) => list?.find((section) => sectionKey(section.name) === sectionKey(name))
  const write = (sections: Section[]) => onChange(joinAgentDoc({ ...parts, sections }))
  const replace = (name: string, next: Section) => write(parts.sections.map((section) => sectionKey(section.name) === sectionKey(name) ? next : section))
  /** Put a section back in the contract's order. */
  function add(section: Section) {
    const order = spec!.sections.map((item) => sectionKey(item.name))
    const rank = (name: string) => { const index = order.indexOf(sectionKey(name)); return index === -1 ? order.length : index }
    write([...parts.sections, section].sort((a, b) => rank(a.name) - rank(b.name)))
  }
  const problemsOf = (name: string) => problems.filter((problem) => problem.startsWith(`## ${name}:`) || problem.startsWith(`## ${name} `))
  const known = new Set(spec.sections.map((section) => sectionKey(section.name)))
  const unknown = parts.sections.filter((section) => !known.has(sectionKey(section.name)))
  // Retired sections are still known (an old doc that kept one stays valid) but are never shown or offered to add.
  const shown = spec.sections.filter((section) => !section.retired)
  const changed = shown.filter((section) => { const own = find(parts.sections, section.name), base = find(defaults?.sections, section.name); return Boolean(defaults) && (own?.body ?? null) !== (base?.body ?? null) }).length

  return <div className="h-full overflow-auto" aria-label="Guided editor">
    <div className="w-full">
      <header className="border-b border-border px-5 py-4">
        <h2 className="font-sans text-heading font-semibold">{meta.title || docId}</h2>
        {meta.intro ? <p className="mt-1 text-small text-muted-foreground">{meta.intro}</p> : null}
        <p className="mt-2 text-small text-muted-foreground">
          {shown.length} sections · {changed ? <span className="text-primary">{changed} changed from the default</span> : 'all default'}
          {problems.length ? <span className="text-destructive"> · {problems.length} {problems.length === 1 ? 'problem' : 'problems'} to fix before saving</span> : null}
        </p>
      </header>
      {shown.map((sectionSpec) => {
        const own = find(parts.sections, sectionSpec.name)
        const base = find(defaults?.sections, sectionSpec.name)
        const isChanged = Boolean(defaults) && (own?.body ?? null) !== (base?.body ?? null)
        if (!own) return <MissingSection key={sectionSpec.name} spec={sectionSpec} disabled={disabled} hasDefault={Boolean(base)}
          onAdd={() => add({ name: sectionSpec.name, notes: base?.notes ?? '', body: base?.body ?? '' })} />
        return <SectionBlock key={sectionSpec.name} spec={sectionSpec} section={own} changed={isChanged} problems={problemsOf(sectionSpec.name)} disabled={disabled}
          onBody={(body) => replace(sectionSpec.name, { ...own, body })}
          onReset={base && isChanged ? () => replace(sectionSpec.name, { ...own, notes: base.notes, body: base.body }) : undefined}
          onRemove={sectionSpec.required ? undefined : () => write(parts.sections.filter((section) => section !== own))} />
      })}
      {unknown.map((section) => <section key={section.name} className="border-b border-border border-l-2 border-l-destructive px-5 py-3">
        <div className="flex items-center gap-2"><TriangleAlert className="size-3.5 text-destructive" /><h3 className="flex-1 font-medium text-ui">{section.name}</h3>
          <Button size="xs" variant="ghost" disabled={disabled} onClick={() => write(parts.sections.filter((item) => item !== section))}><Trash2 className="size-3" />Remove</Button></div>
        <p className="mt-1 text-small text-destructive">This document has no section named “{section.name}”; the app never reads it. Remove it, or move its text into one of the sections above.</p>
      </section>)}
    </div>
  </div>
}

function MissingSection({ spec, hasDefault, disabled, onAdd }: { spec: SectionSpec; hasDefault: boolean; disabled: boolean; onAdd: () => void }) {
  return <section className="flex items-start gap-3 border-b border-border px-5 py-3 opacity-80">
    <div className="min-w-0 flex-1">
      <div className="flex items-center gap-2"><h3 className="font-medium text-ui">{spec.name}</h3><Badge>{KIND_LABEL[spec.kind]}</Badge></div>
      <p className="mt-0.5 text-small text-muted-foreground">{spec.help} <span className="italic">{hasDefault ? 'Not written here: the default text is used.' : 'Not used.'}</span></p>
    </div>
    <Button size="xs" variant="outline" disabled={disabled} onClick={onAdd}><Plus className="size-3" />{hasDefault ? 'Customize' : 'Add'}</Button>
  </section>
}

function SectionBlock({ spec, section, changed, problems, disabled, onBody, onReset, onRemove }: {
  spec: SectionSpec; section: Section; changed: boolean; problems: string[]; disabled: boolean
  onBody: (body: string) => void; onReset?: () => void; onRemove?: () => void
}) {
  const notes = notesText(section.notes)
  return <section className={cn('border-b border-border px-5 py-3', problems.length && 'border-l-2 border-l-destructive')} aria-label={spec.name}>
    <div className="flex items-center gap-2">
      <h3 className="font-medium text-ui">{spec.name}</h3>
      <Badge>{KIND_LABEL[spec.kind]}</Badge>
      {spec.required ? <Badge>Required</Badge> : null}
      {changed ? <Badge tone="accent">Changed</Badge> : null}
      <span className="flex-1" />
      {onReset ? <Button size="xs" variant="ghost" disabled={disabled} onClick={onReset} title="Put back the default text of this section"><RotateCcw className="size-3" />Default</Button> : null}
      {onRemove ? <Button size="xs" variant="ghost" disabled={disabled} onClick={onRemove} title="Leave this section to the default"><Trash2 className="size-3" />Remove</Button> : null}
    </div>
    <p className="mt-0.5 mb-2 text-small text-muted-foreground">{spec.help}{notes ? <span className="block italic">{notes}</span> : null}</p>
    <SectionInput spec={spec} body={section.body} disabled={disabled} onChange={onBody} />
    {problems.length ? <ul className="mt-1.5 space-y-0.5 text-small text-destructive">{problems.map((problem) => <li key={problem}>{problem.replace(/^## [^:]+?(: | )/, '')}</li>)}</ul> : null}
  </section>
}

const rowsFor = (text: string, min = 2) => Math.max(min, Math.min(24, text.split('\n').length + Math.floor(text.length / 120)))

function SectionInput({ spec, body, disabled, onChange }: { spec: SectionSpec; body: string; disabled: boolean; onChange: (body: string) => void }) {
  if (spec.choices) return <ChoiceInput choices={spec.choices} body={body} disabled={disabled} onChange={onChange} />
  if (spec.kind === 'list' && isPlainList(body)) return <ListInput body={body} disabled={disabled} onChange={onChange} />
  if (spec.kind === 'fields' && isPlainFields(body)) return <FieldsInput body={body} disabled={disabled} onChange={onChange} />
  if (spec.kind === 'tags') return <Textarea value={body} disabled={disabled} rows={rowsFor(body, 2)} onChange={(event) => onChange(event.target.value)} placeholder="tag, tag, tag" className="font-mono text-small" />
  return <TextInput body={body} values={spec.kind === 'template' ? spec.values ?? {} : null} disabled={disabled} onChange={onChange} />
}

/** Free text, or a template: its values are chips that insert `{{value}}` (a flag wraps the selection in `{{#flag}}…{{/flag}}`). */
/** A section that holds one of a few words (a preset's Style). */
function ChoiceInput({ choices, body, disabled, onChange }: { choices: readonly string[]; body: string; disabled: boolean; onChange: (body: string) => void }) {
  const value = body.trim()
  return <Select aria-label="Choice" value={value} disabled={disabled} onChange={(event) => onChange(event.target.value)} className="h-8 pr-7 text-ui" containerClassName="w-48">
    {choices.includes(value) ? null : <option value={value} disabled>{value ? `${value} (not allowed)` : 'Choose…'}</option>}
    {choices.map((choice) => <option key={choice} value={choice}>{choice}</option>)}
  </Select>
}

function TextInput({ body, values, disabled, onChange }: { body: string; values: Record<string, string> | null; disabled: boolean; onChange: (body: string) => void }) {
  const area = useRef<HTMLTextAreaElement>(null)
  const unknown = values ? checkTemplate(body, Object.keys(values)).length > 0 : false
  function insert(name: string, flag: boolean) {
    const element = area.current
    const start = element?.selectionStart ?? body.length, end = element?.selectionEnd ?? body.length
    const selected = body.slice(start, end)
    const text = flag ? `{{#${name}}}${selected || '…'}{{/${name}}}` : `{{${name}}}`
    onChange(body.slice(0, start) + text + body.slice(end))
    requestAnimationFrame(() => { element?.focus(); const at = start + text.length; element?.setSelectionRange(at, at) })
  }
  const entries = Object.entries(values ?? {})
  return <div className="space-y-1.5">
    <Textarea ref={area} value={body} disabled={disabled} rows={rowsFor(body, 3)} onChange={(event) => onChange(event.target.value)}
      className={cn('resize-y text-ui leading-relaxed', unknown && 'border-destructive/60')} />
    {entries.length ? <div className="flex flex-wrap items-center gap-1">
      <span className="mr-1 flex items-center gap-1 text-[11px] text-muted-foreground"><Braces className="size-3" />Values</span>
      {entries.map(([name, description]) => {
        const flag = /^set (when|for)\b/i.test(description)
        return <Tooltip key={name}>
          <TooltipTrigger asChild>
            <button type="button" disabled={disabled} onClick={() => insert(name, flag)} className="rounded border border-border bg-muted/40 px-1.5 py-px font-mono text-[11px] text-foreground/90 hover:border-primary/60 hover:bg-primary/10 disabled:opacity-50">
              {flag ? `#${name}` : name}
            </button>
          </TooltipTrigger>
          <TooltipContent side="bottom" className="max-w-xs">{description}{flag ? ' — inserts {{#' + name + '}}…{{/' + name + '}}, kept only when set.' : ''}</TooltipContent>
        </Tooltip>
      })}
    </div> : null}
  </div>
}

/** A bullet (`- item`); an emptied one (`-`) still counts, so clearing a row never turns the list into free text. */
const BULLET = /^[-*](?:\s+(.*)|\s*)$/
/** Bullets only (an indented line continues the one above): safe to edit as rows without losing anything. */
function isPlainList(body: string) {
  return body.split('\n').every((line) => !line.trim() || BULLET.test(line) || /^\s+\S/.test(line))
}
function listRows(body: string): string[] {
  const rows: string[] = []
  for (const line of body.split('\n')) {
    const bullet = BULLET.exec(line)
    if (bullet) rows.push(bullet[1] ?? '')
    else if (line.trim() && rows.length) rows[rows.length - 1] += `\n${line}`
  }
  return rows
}
const joinRows = (rows: string[]) => rows.map((row) => `- ${row}`).join('\n')

function ListInput({ body, disabled, onChange }: { body: string; disabled: boolean; onChange: (body: string) => void }) {
  const rows = listRows(body)
  const set = (next: string[]) => onChange(joinRows(next))
  const move = (index: number, by: number) => { const next = [...rows]; const [row] = next.splice(index, 1); next.splice(index + by, 0, row!); set(next) }
  // the row "Add item" made takes the focus
  const [added, setAdded] = useState<number | null>(null)
  return <div className="space-y-1">
    {rows.map((row, index) => <div key={index} className="group flex items-start gap-1.5">
      <span className="mt-2 size-1.5 shrink-0 rounded-full bg-muted-foreground/50" />
      <Textarea autoFocus={added === index} aria-label={`Item ${index + 1}`} value={row} disabled={disabled} rows={rowsFor(row, 1)} onChange={(event) => set(rows.map((item, position) => position === index ? event.target.value : item))} className="min-h-8 resize-y py-1 text-ui leading-relaxed" />
      <div className="flex shrink-0 opacity-40 group-focus-within:opacity-100 group-hover:opacity-100">
        <Button size="icon-sm" variant="ghost" aria-label="Move up" disabled={disabled || index === 0} onClick={() => move(index, -1)}><ArrowUp className="size-3" /></Button>
        <Button size="icon-sm" variant="ghost" aria-label="Move down" disabled={disabled || index === rows.length - 1} onClick={() => move(index, 1)}><ArrowDown className="size-3" /></Button>
        <Button size="icon-sm" variant="ghost" aria-label="Remove item" disabled={disabled} onClick={() => set(rows.filter((_, position) => position !== index))}><Trash2 className="size-3" /></Button>
      </div>
    </div>)}
    <Button size="xs" variant="ghost" disabled={disabled} onClick={() => { setAdded(rows.length); set([...rows, '']) }}><Plus className="size-3" />Add item</Button>
  </div>
}

/** `- name: value`; the name ends at the first colon followed by a space (so "2:3 portrait: 832×1216" keeps its label). */
const FIELD = /^[-*]\s+(.*?):(?=\s|$)\s*(.*)$/
function isPlainFields(body: string) {
  return body.split('\n').every((line) => !line.trim() || FIELD.test(line))
}
function fieldRows(body: string): [string, string][] {
  return body.split('\n').flatMap((line) => { const match = FIELD.exec(line); return match ? [[match[1] ?? '', match[2] ?? ''] as [string, string]] : [] })
}

function FieldsInput({ body, disabled, onChange }: { body: string; disabled: boolean; onChange: (body: string) => void }) {
  const rows = fieldRows(body)
  const set = (next: [string, string][]) => onChange(next.map(([key, value]) => `- ${key}: ${value}`).join('\n'))
  const [added, setAdded] = useState<number | null>(null)
  return <div className="space-y-1">
    {rows.map(([key, value], index) => <div key={index} className="group flex items-center gap-1.5">
      <Input autoFocus={added === index} value={key} disabled={disabled} aria-label="Name" onChange={(event) => set(rows.map((row, position) => position === index ? [event.target.value, row[1]] : row))} className="h-8 w-48 shrink-0 font-mono text-small" />
      <span className="text-muted-foreground">:</span>
      <Input value={value} disabled={disabled} aria-label="Value" onChange={(event) => set(rows.map((row, position) => position === index ? [row[0], event.target.value] : row))} className="h-8 flex-1 text-ui" />
      <Button size="icon-sm" variant="ghost" aria-label="Remove field" disabled={disabled} className="opacity-40 group-focus-within:opacity-100 group-hover:opacity-100" onClick={() => set(rows.filter((_, position) => position !== index))}><Trash2 className="size-3" /></Button>
    </div>)}
    <Button size="xs" variant="ghost" disabled={disabled} onClick={() => { setAdded(rows.length); set([...rows, ['', '']]) }}><Plus className="size-3" />Add field</Button>
  </div>
}
