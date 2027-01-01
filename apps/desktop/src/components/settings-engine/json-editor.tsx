import { Ban, Check, ChevronRight, ChevronsDownUp, ChevronsUpDown, Plus, Trash2, X } from 'lucide-react'
import { useContext, useId, useMemo, useState, type CSSProperties, type ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Textarea } from '~/components/ui/textarea'
import { cn } from '~/lib/utils'
import { useRemembered } from '~/store/app-store'
import { addJsonProperty, emptyJsonValue, jsonKind, type JsonKind, type JsonValue } from './editor-model'
import { CONTROL, fieldOverridesFor, type FieldLabel, type FieldOverrides } from './field-overrides'
import { useCatalog } from '~/lib/catalog/context'
import { childSchema, describeField, filledValue, fixedKeys, isNullable, switchVariant, variantOf, type SchemaIssue } from './schema-fields'
import { usePolicies } from '~/lib/policies/context'
import { stableContext } from '~/lib/stable-context'
import { errorMessage } from '~/lib/format'

/**
 * Structured settings editor: the document as one compact tree with a real control on every value, the controls in
 * one aligned column. Controls come from the document's schema (a choice is a dropdown, a bounded number a number box,
 * a fixed value is shown as text) and from settings that mean more than their type (a provider, a model, an API key,
 * field-overrides.tsx). Objects with fixed keys take no additions or removals; records and lists do (on hover). Open
 * nodes are remembered per document (`stateKey`); alt-click a node to open or close everything under it.
 */

const kinds: JsonKind[] = ['string', 'number', 'boolean', 'object', 'array', 'null']
const ROW = 'group flex min-h-8 min-w-0 items-center gap-1.5 rounded-sm py-0.5 pr-1 hover:bg-accent/30'

type Tree = {
  disabled: boolean
  root: JsonValue
  overrides: FieldOverrides | null
  /** Schema problems by path key; `inside` holds every node above one (shown while collapsed). */
  issues: { at: Map<string, string>; inside: Set<string> }
  isOpen(path: string, depth: number): boolean
  toggle(path: string, depth: number, subtree: JsonValue | null): void
}
const TreeContext = stableContext<Tree | null>('json-editor-tree', null)
const useTree = () => useContext(TreeContext)!

const compound = (value: JsonValue): value is JsonValue[] | { [key: string]: JsonValue } => value !== null && typeof value === 'object'
const entriesOf = (value: JsonValue[] | { [key: string]: JsonValue }): [string, JsonValue][] => Array.isArray(value) ? value.map((item, index) => [String(index), item]) : Object.entries(value)
const keyOf = (path: readonly string[]) => path.map(encodeURIComponent).join('/')
const humanize = (value: string | number | boolean) => value === '' ? 'None' : String(value)

/** Every object/array node (its path key and depth). */
function compoundPaths(value: JsonValue, path: string[], depth: number, into: Map<string, number> = new Map()) {
  if (!compound(value)) return into
  into.set(keyOf(path), depth)
  for (const [key, item] of entriesOf(value)) compoundPaths(item, [...path, key], depth + 1, into)
  return into
}

/** The name column of one node's values: as wide as the longest of their names (each node aligns its own). */
function nameColumn(value: JsonValue[] | { [key: string]: JsonValue }, extra: string[] = [], shownAs: (key: string) => string = (key) => key): CSSProperties {
  const names = [...entriesOf(value).filter(([, item]) => !compound(item)).map(([key]) => key), ...extra].map(shownAs)
  const widest = Math.max(0, ...names.map((name) => name.length))
  return { '--name-column': `${Math.ceil(widest * 7.4) + 10}px` } as CSSProperties
}

function parseToggles(stored: string): Record<string, boolean> {
  try { const value = JSON.parse(stored); return value && typeof value === 'object' && !Array.isArray(value) ? value : {} } catch { return {} }
}

/** The tooltip of a labeled row: what it does, and its stored name. */
const labelTitle = (name: string, shown: FieldLabel | null) => shown ? [shown.help, `Stored as “${name}”`].filter(Boolean).join('\n') : name

/** A row of a value: its name (or label) in its node's name column (so its siblings' controls line up), then its control. */
function Field({ name, shown = null, issue, children, onRemove, onClear }: { name: string; shown?: FieldLabel | null; issue?: string; children: ReactNode; onRemove?: () => void; onClear?: () => void }) {
  return <div className={ROW}>
    <span className="w-3 shrink-0" />
    <span title={labelTitle(name, shown)} className={cn('max-w-64 shrink-0 truncate text-muted-foreground', shown?.help && 'cursor-help', issue && 'text-destructive')} style={{ width: 'var(--name-column)' }}>{shown?.label ?? name}</span>
    <div className="flex min-w-0 flex-1 items-center gap-1.5">{children}{issue ? <span role="alert" title={issue} className="min-w-0 truncate font-sans text-destructive">{issue}</span> : null}</div>
    <ClearButton name={name} onClear={onClear} />
    <RemoveButton name={name} onRemove={onRemove} />
  </div>
}

export function JsonSettingsEditor({ value, onChange, disabled = false, stateKey, schema = null, documentId, issues = [] }: {
  value: JsonValue; onChange: (value: JsonValue) => void; disabled?: boolean; stateKey: string; schema?: unknown; documentId: string; issues?: SchemaIssue[]
}) {
  const issueIndex = useMemo(() => {
    const at = new Map<string, string>(), inside = new Set<string>()
    for (const issue of issues) {
      const key = keyOf(issue.path)
      at.set(key, at.has(key) ? `${at.get(key)}; ${issue.message}` : issue.message)
      for (let length = 0; length < issue.path.length; length++) inside.add(keyOf(issue.path.slice(0, length)))
    }
    return { at, inside }
  }, [issues])
  const [stored, remember] = useRemembered(stateKey, '{}')
  const [adding, setAdding] = useState(false)
  const toggles = useMemo(() => parseToggles(stored), [stored])
  const defaultOpen = (depth: number) => depth < 1
  const catalog = useCatalog()
  const policies = usePolicies()
  const overrides = useMemo(() => {
    let made: FieldOverrides | null = null
    made = fieldOverridesFor(documentId, (name, content) => <Field name={name} shown={made?.label?.([name]) ?? null}>{content}</Field>, catalog, policies)
    return made
  }, [documentId, catalog, policies])
  const shownAs = (path: readonly string[]) => (key: string) => overrides?.label?.([...path, key])?.label ?? key
  const tree = useMemo<Tree>(() => ({
    disabled, root: value, overrides, issues: issueIndex,
    isOpen: (path, depth) => toggles[path] ?? defaultOpen(depth),
    toggle(path, depth, subtree) {
      const open = !(toggles[path] ?? defaultOpen(depth))
      const next = { ...toggles }
      const targets = subtree === null ? new Map([[path, depth]]) : compoundPaths(subtree, path.split('/').map(decodeURIComponent), depth)
      for (const [target, level] of targets) { if (open === defaultOpen(level)) delete next[target]; else next[target] = open }
      remember(JSON.stringify(next))
    },
  }), [disabled, value, overrides, issueIndex, toggles, remember])
  function setAll(open: boolean) {
    const next: Record<string, boolean> = {}
    for (const [path, depth] of compoundPaths(value, [], -1)) if (path && open !== defaultOpen(depth)) next[path] = open
    remember(JSON.stringify(next))
  }
  const extendable = !fixedKeys(schema) && compound(value) && !disabled
  return <TreeContext.Provider value={tree}>
    <div className="relative h-full min-h-0" aria-label="Structured settings editor">
      <div className="absolute top-1 right-3 z-10 flex gap-0.5 rounded-sm bg-background/90">
        {extendable ? <button type="button" aria-label="Add top-level" title={Array.isArray(value) ? 'Add item' : 'Add property'} className="grid size-6 place-items-center rounded-sm text-muted-foreground hover:bg-accent hover:text-accent-foreground" onClick={() => setAdding(true)}><Plus className="size-3.5" /></button> : null}
        <button type="button" aria-label="Expand all" title="Expand all (alt-click a node: everything under it)" className="grid size-6 place-items-center rounded-sm text-muted-foreground hover:bg-accent hover:text-accent-foreground" onClick={() => setAll(true)}><ChevronsUpDown className="size-3.5" /></button>
        <button type="button" aria-label="Collapse all" title="Collapse all" className="grid size-6 place-items-center rounded-sm text-muted-foreground hover:bg-accent hover:text-accent-foreground" onClick={() => setAll(false)}><ChevronsDownUp className="size-3.5" /></button>
      </div>
      {/* labeled documents read as a form (sans); developer documents keep their stored names (mono) */}
      <div role="tree" className={cn('h-full overflow-auto py-1 pr-16 pl-2 text-small', overrides?.label ? 'font-sans' : 'font-mono')} style={compound(value) ? nameColumn(value, [], shownAs([])) : { '--name-column': '6rem' } as CSSProperties}>
        {compound(value)
          ? <Children value={value} path={[]} depth={0} schema={schema} onChange={onChange} adding={adding} onAdded={() => setAdding(false)} />
          : <Node name="value" value={value} path={['value']} depth={0} schema={schema} parent={null} onChange={onChange} />}
      </div>
    </div>
  </TreeContext.Provider>
}

function Children({ value, path, depth, schema, onChange, adding = false, onAdded }: {
  value: JsonValue[] | { [key: string]: JsonValue }; path: string[]; depth: number; schema: unknown; onChange: (value: JsonValue) => void; adding?: boolean; onAdded?: () => void
}) {
  const tree = useTree()
  const list = Array.isArray(value)
  const removable = !fixedKeys(schema) && !tree.disabled
  // a variant's tag (edit.use) is a choice that reshapes the object to the chosen variant
  const variant = list ? null : variantOf(schema)
  return <>
    {entriesOf(value).map(([key, item], index) => <Node key={key} name={list ? `${index}` : key} value={item} path={[...path, key]} depth={depth} parent={value}
      schema={variant?.key === key ? variant.choice : childSchema(schema, key)}
      onChange={(next) => onChange(list ? value.map((previous, position) => position === index ? next : previous)
        : variant?.key === key ? switchVariant(value as Record<string, unknown>, variant, next as string) as JsonValue : { ...value, [key]: next })}
      onRemove={removable ? () => onChange(list ? value.filter((_, position) => position !== index) : Object.fromEntries(Object.entries(value).filter(([name]) => name !== key))) : undefined} />)}
    {tree.overrides?.extraRows?.(path, value) ?? null}
    {!entriesOf(value).length && !adding ? <p className="flex h-8 items-center pl-[18px] text-muted-foreground/60">{list ? 'no items' : 'no properties'}</p> : null}
    {adding ? <AddRow object={!list} onClose={() => onAdded?.()} onAdd={(key, kind) => onChange(list ? [...value, emptyJsonValue(kind)] : addJsonProperty(value, key, kind))} /> : null}
  </>
}

const HOVER_ACTION = 'grid size-5 shrink-0 place-items-center rounded-sm text-muted-foreground opacity-0 focus-visible:opacity-100 group-hover:opacity-100 disabled:hidden'

/** Sets a value that may be none (no LoRA, no custom prompt) back to none. */
function ClearButton({ name, onClear }: { name: string; onClear?: () => void }) {
  const { disabled } = useTree()
  if (!onClear) return null
  return <button type="button" aria-label={`Set ${name} to none`} title="Set to none" disabled={disabled} onClick={onClear}
    className={cn(HOVER_ACTION, 'hover:bg-accent hover:text-foreground')}><Ban className="size-3" /></button>
}

function RemoveButton({ name, onRemove }: { name: string; onRemove?: () => void }) {
  const { disabled } = useTree()
  if (!onRemove) return <span className="size-5 shrink-0" />
  return <button type="button" aria-label={`Remove ${name}`} title="Remove" disabled={disabled} onClick={onRemove}
    className={cn(HOVER_ACTION, 'hover:bg-destructive/10 hover:text-destructive')}><Trash2 className="size-3" /></button>
}

function Node({ name, value, path, depth, schema, parent, onChange, onRemove }: {
  name: string; value: JsonValue; path: string[]; depth: number; schema: unknown; parent: JsonValue; onChange: (value: JsonValue) => void; onRemove?: () => void
}) {
  const tree = useTree()
  const [adding, setAdding] = useState(false)
  const shown = tree.overrides?.label?.(path) ?? null
  const clear = value !== null && isNullable(schema) && !tree.disabled ? () => onChange(null) : undefined
  if (compound(value)) {
    const key = keyOf(path)
    const open = tree.isOpen(key, depth)
    const count = entriesOf(value).length
    const extendable = !fixedKeys(schema) && !tree.disabled
    return <div role="treeitem" aria-expanded={open} aria-label={name}>
      <div className={ROW}>
        <button type="button" onClick={(event) => tree.toggle(key, depth, event.altKey ? value : null)} className="flex h-7 min-w-0 flex-1 items-center gap-1 text-left">
          <ChevronRight className={cn('size-3 shrink-0 text-muted-foreground transition-transform', open && 'rotate-90')} />
          <span title={labelTitle(name, shown)} className={cn('truncate text-foreground', shown?.help && 'cursor-help')}>{shown?.label ?? name}</span>
          <span className="shrink-0 text-muted-foreground/60">{Array.isArray(value) ? `[${count}]` : `{${count}}`}</span>
          {tree.issues.at.has(key) ? <span role="alert" title={tree.issues.at.get(key)} className="min-w-0 truncate font-sans text-destructive">{tree.issues.at.get(key)}</span>
            : !open && tree.issues.inside.has(key) ? <span className="size-1.5 shrink-0 rounded-full bg-destructive" title="A value inside needs fixing" /> : null}
        </button>
        {extendable ? <button type="button" aria-label={`Add to ${name}`} title={Array.isArray(value) ? 'Add item' : 'Add property'} onClick={() => { if (!open) tree.toggle(key, depth, null); setAdding(true) }}
          className={cn(HOVER_ACTION, 'hover:bg-accent hover:text-foreground')}><Plus className="size-3" /></button> : null}
        <ClearButton name={name} onClear={clear} />
        <RemoveButton name={name} onRemove={onRemove} />
      </div>
      {open ? <div role="group" className="ml-[5px] border-l border-muted-foreground/35 pl-2.5" style={nameColumn(value, tree.overrides?.extraNames?.(path, value) ?? [], (key) => tree.overrides?.label?.([...path, key])?.label ?? key)}><Children value={value} path={path} depth={depth + 1} schema={schema} onChange={onChange} adding={adding} onAdded={() => setAdding(false)} /></div> : null}
    </div>
  }
  const multiline = typeof value === 'string' && (value.includes('\n') || value.length > 120)
  return <div role="treeitem" aria-label={name}>
    <Field name={name} shown={shown} issue={tree.issues.at.get(keyOf(path))} onRemove={onRemove} onClear={typeof value === 'number' ? undefined : clear}>
      {multiline ? <span className="text-muted-foreground/70">{value.split('\n').length} {value.split('\n').length === 1 ? 'line' : 'lines'}</span> : <Leaf path={path} value={value} parent={parent} schema={schema} onChange={onChange} />}
    </Field>
    {multiline ? <div className="mb-1 pl-[18px]"><Textarea value={value} disabled={tree.disabled} aria-label={name} rows={Math.min(12, Math.max(2, value.split('\n').length + Math.floor(value.length / 160)))}
      onChange={(event) => onChange(event.target.value)} className="min-h-0 resize-y px-2 py-1 font-mono text-small leading-relaxed" /></div> : null}
  </div>
}

function Leaf({ path, value, parent, schema, onChange }: { path: string[]; value: JsonValue; parent: JsonValue; schema: unknown; onChange: (value: JsonValue) => void }) {
  const tree = useTree()
  const id = useId()
  const override = tree.overrides?.field(path) ?? null
  if (override?.control) return <>{override.control({ path, value, parent, root: tree.root, disabled: tree.disabled, onChange })}</>
  const field = describeField(schema)
  const label = override?.choiceLabel ?? humanize
  const name = path.at(-1)
  if (field.kind === 'fixed') return <span className="truncate text-muted-foreground" title="Fixed by the catalog">{label(value as string)}</span>
  const nullable = isNullable(schema)
  if (field.kind === 'choice') {
    const known = field.choices.some((choice) => choice.value === value) || (nullable && value === null)
    return <Select id={id} aria-label={name} value={JSON.stringify(value)} disabled={tree.disabled} onChange={(event) => onChange(JSON.parse(event.target.value))} className={`${CONTROL} pr-7`} containerClassName="w-56">
      {known ? null : <option value={JSON.stringify(value)}>{label(value as string)} (not allowed)</option>}
      {nullable ? <option value="null">None</option> : null}
      {field.choices.map((choice) => <option key={String(choice.value)} value={JSON.stringify(choice.value)}>{label(choice.value)}</option>)}
    </Select>
  }
  const kind = field.kind === 'unknown' ? jsonKind(value) : field.kind
  if (kind === 'boolean') return <Switch id={id} aria-label={name} checked={value === true} disabled={tree.disabled} onCheckedChange={onChange} />
  if (kind === 'number') {
    const bounds: { min?: number; max?: number; step?: number } = field.kind === 'number' ? field : {}
    // a number that may be none: emptied is none
    const current = typeof value === 'number' ? value : null
    const shared = { id, ariaLabel: name ?? 'Value', value: current, disabled: tree.disabled, min: bounds.min, max: bounds.max, step: bounds.step, className: `${CONTROL} w-32` }
    return nullable ? <NumberBox {...shared} allowEmpty placeholder="none" onCommit={onChange} /> : <NumberBox {...shared} onCommit={onChange} />
  }
  // none (no LoRA, no custom prompt): Set puts in the value's starting shape
  if (value === null && nullable) return <span className="flex items-center gap-1.5">
    <span className="text-muted-foreground">None</span>
    <Button size="xs" variant="ghost" disabled={tree.disabled} aria-label={`Set ${name}`} onClick={() => onChange((override?.empty?.() ?? filledValue(schema)) as JsonValue)}><Plus className="size-3" />Set</Button>
  </span>
  if (kind === 'string' || kind === 'text') return <Input id={id} aria-label={name} value={typeof value === 'string' ? value : ''} disabled={tree.disabled} maxLength={field.kind === 'text' ? field.max : undefined}
    placeholder="empty" onChange={(event) => onChange(event.target.value)} className={`${CONTROL} max-w-xl flex-1 font-mono`} />
  return <span className="flex items-center gap-1.5 text-muted-foreground/70">null
    <Select aria-label={`${name} value type`} value="null" disabled={tree.disabled} onChange={(event) => onChange(emptyJsonValue(event.target.value as JsonKind))} className={`${CONTROL} pr-7`} containerClassName="w-32">
      {kinds.map((item) => <option key={item} value={item}>{item === 'null' ? 'set type…' : item}</option>)}
    </Select>
  </span>
}

function AddRow({ object, onAdd, onClose }: { object: boolean; onAdd: (key: string, kind: JsonKind) => void; onClose: () => void }) {
  const [name, setName] = useState('')
  const [kind, setKind] = useState<JsonKind>('string')
  const [error, setError] = useState('')
  const close = () => { setName(''); setError(''); onClose() }
  function add() {
    try { onAdd(name, kind); close() } catch (cause) { setError(errorMessage(cause)) }
  }
  return <div className={ROW}>
    <span className="w-3 shrink-0" />
    {object ? <Input autoFocus aria-label="New property name" placeholder="name" value={name} onChange={(event) => setName(event.target.value)}
      onKeyDown={(event) => { if (event.key === 'Enter' && name.trim()) add(); if (event.key === 'Escape') close() }} className={`${CONTROL} w-44 font-mono`} /> : null}
    <Select autoFocus={!object} aria-label="New value type" value={kind} onChange={(event) => setKind(event.target.value as JsonKind)} className={`${CONTROL} pr-7`} containerClassName="w-32">{kinds.map((item) => <option key={item} value={item}>{item}</option>)}</Select>
    <button type="button" aria-label="Add" disabled={object && !name.trim()} onClick={add} className="grid size-6 place-items-center rounded-sm text-muted-foreground hover:bg-accent hover:text-foreground disabled:opacity-40"><Check className="size-3.5" /></button>
    <button type="button" aria-label="Cancel" onClick={close} className="grid size-6 place-items-center rounded-sm text-muted-foreground hover:bg-accent hover:text-foreground"><X className="size-3.5" /></button>
    {error ? <span role="alert" className="truncate text-destructive">{error}</span> : null}
  </div>
}
