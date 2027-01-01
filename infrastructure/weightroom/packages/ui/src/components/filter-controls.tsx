import { Check, ChevronDown, Minus, X } from 'lucide-react'
import { type ReactNode, useId, useMemo, useRef, useState } from 'react'
import { cn } from '../lib/utils.ts'
import { Button } from '../primitives/button.tsx'
import { Input } from '../primitives/input.tsx'
import { Popover, PopoverContent, PopoverTrigger } from '../primitives/popover.tsx'
import { Select, SelectContent, SelectGroup, SelectItem, SelectLabel, SelectSeparator, SelectTrigger, SelectValue } from '../primitives/select.tsx'

/**
 * Filter controls for the per-source browsers: every option list comes from the host (a source's
 * vocabulary, core's tables) — nothing about a source or a family is written here.
 */

export type FilterOption<T extends string = string> = { value: T; label: string; group?: string }

const ANY = '__any__'

export type FilterSelectProps<T extends string> = {
  label: string
  value: T | undefined
  options: readonly FilterOption<T>[]
  onChange: (value: T | undefined) => void
  /** what no choice means ("Any task", "Trending"); omit to make a choice required */
  anyLabel?: string
  /** group ids → headings, in display order; options of unlisted groups follow */
  groups?: readonly { id: string; label: string }[]
  className?: string
}

/** One value from a list, grouped under headings when the options carry groups. */
export function FilterSelect<T extends string>({ label, value, options, onChange, anyLabel, groups, className }: FilterSelectProps<T>) {
  const sections = useMemo(() => groupOptions(options, groups), [options, groups])
  return (
    <Select value={value ?? ANY} onValueChange={(next) => onChange(next === ANY ? undefined : (next as T))}>
      <SelectTrigger size="sm" aria-label={label} className={cn(value && 'border-ring/60', className)}>
        <SelectValue placeholder={label} />
      </SelectTrigger>
      <SelectContent className="max-h-80">
        {anyLabel && <SelectItem value={ANY}>{anyLabel}</SelectItem>}
        {sections.map((section, index) => (
          <SelectGroup key={section.id}>
            {(anyLabel || index > 0) && section.label && <SelectSeparator />}
            {section.label && <SelectLabel>{section.label}</SelectLabel>}
            {section.options.map((option) => <SelectItem key={option.value} value={option.value}>{option.label}</SelectItem>)}
          </SelectGroup>
        ))}
      </SelectContent>
    </Select>
  )
}

function groupOptions<T extends string>(options: readonly FilterOption<T>[], groups?: readonly { id: string; label: string }[]) {
  if (!options.some((option) => option.group)) return [{ id: '', label: '', options: [...options] }]
  const order = [...(groups ?? []).map((group) => group.id), ...new Set(options.map((option) => option.group ?? ''))]
  const labels = new Map((groups ?? []).map((group) => [group.id, group.label]))
  return [...new Set(order)]
    .map((id) => ({ id, label: labels.get(id) ?? id, options: options.filter((option) => (option.group ?? '') === id) }))
    .filter((section) => section.options.length > 0)
}

/** A heading in a multi-select: picking it picks `values` (a whole group, a family's lineage). */
export type MultiSelectGroup = {
  id: string
  label: string
  /** indent (a family under its parent) */
  depth?: number
  /** what the heading toggles; default: its own options */
  values?: readonly string[]
  options: readonly FilterOption[]
}

export type MultiSelectFilterProps = {
  label: string
  values: readonly string[]
  groups: readonly MultiSelectGroup[]
  onChange: (values: string[]) => void
  /** a search box over the options (long lists) */
  searchable?: boolean
  className?: string
}

type CheckState = boolean | 'some'

function Tick({ state }: { state: CheckState }) {
  return (
    <span className={cn('flex size-3.5 shrink-0 items-center justify-center rounded-sm border border-input', state && 'border-primary bg-primary text-primary-foreground')}>
      {state === true && <Check className="size-3" />}
      {state === 'some' && <Minus className="size-3" />}
    </span>
  )
}

/** Any of several values, in grouped checkboxes; a group's heading picks or clears all it stands for. */
export function MultiSelectFilter({ label, values, groups, onChange, searchable, className }: MultiSelectFilterProps) {
  const [filter, setFilter] = useState('')
  const findRef = useRef<HTMLInputElement>(null)
  const chosen = new Set(values)
  const needle = filter.trim().toLowerCase()
  const shown = groups
    .map((group) => {
      if (!needle || group.label.toLowerCase().includes(needle)) return group
      return { ...group, options: group.options.filter((option) => option.label.toLowerCase().includes(needle)) }
    })
    .filter((group) => !needle || group.options.length > 0 || group.label.toLowerCase().includes(needle))
  const labelOf = new Map(groups.flatMap((group) => group.options.map((option) => [option.value, option.label] as const)))
  const toggle = (picked: readonly string[], on: boolean) => {
    const next = new Set(values)
    for (const value of picked) on ? next.add(value) : next.delete(value)
    onChange([...next])
  }
  const summary = values.length === 0 ? label : values.length === 1 ? labelOf.get(values[0]) ?? values[0] : `${label} · ${values.length}`
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="outline" size="sm" aria-label={label} className={cn('max-w-56 justify-between gap-1.5 font-normal shadow-xs', values.length && 'border-ring/60', className)}>
          <span className={cn('truncate', !values.length && 'text-muted-foreground')}>{summary}</span>
          <ChevronDown className="size-3.5 opacity-60" />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        className="w-72 p-0"
        // a long list opens ready to type into its search box
        onOpenAutoFocus={(event) => {
          if (!searchable) return
          event.preventDefault()
          findRef.current?.focus()
        }}
      >
        {searchable && (
          <div className="border-b border-border p-2">
            <Input ref={findRef} value={filter} onChange={(event) => setFilter(event.target.value)} placeholder={`Find ${label.toLowerCase()}…`} className="h-7" />
          </div>
        )}
        <div className="max-h-80 overflow-y-auto p-1">
          {shown.map((group) => {
            const own = group.options.map((option) => option.value)
            const all = group.values ?? own
            const count = all.filter((value) => chosen.has(value)).length
            const state: CheckState = all.length > 0 && count === all.length ? true : count > 0 ? 'some' : false
            const indent = (group.depth ?? 0) * 12
            return (
              <div key={group.id}>
                {group.label && (
                  <button
                    type="button"
                    disabled={all.length === 0}
                    onClick={() => toggle(all, state !== true)}
                    className="flex w-full items-center gap-2 rounded-sm px-2 py-1.5 text-left text-small font-medium text-muted-foreground hover:bg-accent disabled:pointer-events-none"
                    style={{ paddingLeft: 8 + indent }}
                  >
                    <Tick state={state} />
                    <span className="truncate">{group.label}</span>
                    {group.values && group.values.length > own.length && <span className="ml-auto font-normal">all {group.values.length}</span>}
                  </button>
                )}
                {group.options.map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    onClick={() => toggle([option.value], !chosen.has(option.value))}
                    className="flex w-full items-center gap-2 rounded-sm px-2 py-1 text-left text-ui hover:bg-accent"
                    style={{ paddingLeft: 8 + indent + (group.label ? 16 : 0) }}
                  >
                    <Tick state={chosen.has(option.value)} />
                    <span className="truncate">{option.label}</span>
                  </button>
                ))}
              </div>
            )
          })}
          {shown.length === 0 && <p className="px-2 py-3 text-center text-small text-muted-foreground">Nothing matches.</p>}
        </div>
        {values.length > 0 && (
          <div className="border-t border-border p-1">
            <Button variant="ghost" size="xs" className="w-full" onClick={() => onChange([])}>Clear {label.toLowerCase()}</Button>
          </div>
        )}
      </PopoverContent>
    </Popover>
  )
}

export type TextFilterProps = {
  label: string
  value: string
  onChange: (value: string) => void
  placeholder?: string
  /** suggestions offered while typing (a `<datalist>`) */
  suggestions?: readonly FilterOption[]
  icon?: ReactNode
  className?: string
}

/** A free-text filter (creator, tag, author, a base model repo), cleared with its own button. */
export function TextFilter({ label, value, onChange, placeholder, suggestions, icon, className }: TextFilterProps) {
  const id = useId()
  const listId = suggestions?.length ? `${id}-suggestions` : undefined
  return (
    <div className={cn('relative flex items-center', className)}>
      {icon && <span className="pointer-events-none absolute left-2 text-muted-foreground [&_svg]:size-3.5">{icon}</span>}
      <Input
        aria-label={label}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder ?? label}
        list={listId}
        className={cn('h-7 pr-6', icon && 'pl-7', value && 'border-ring/60')}
      />
      {listId && (
        <datalist id={listId}>
          {suggestions!.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
        </datalist>
      )}
      {value && (
        <button type="button" aria-label={`Clear ${label.toLowerCase()}`} onClick={() => onChange('')} className="absolute right-1 flex size-5 items-center justify-center rounded text-muted-foreground hover:bg-accent">
          <X className="size-3" />
        </button>
      )}
    </div>
  )
}

export type ActiveFilter = { id: string; label: string; onRemove: () => void }

/** What is filtering the results right now, each removable, with a way to clear them all. */
export function ActiveFilters({ filters, onClear, className }: { filters: readonly ActiveFilter[]; onClear: () => void; className?: string }) {
  if (filters.length === 0) return null
  return (
    <div className={cn('flex flex-wrap items-center gap-1.5', className)}>
      {filters.map((filter) => (
        <span key={filter.id} className="inline-flex items-center gap-1 rounded-md border border-border bg-muted py-0.5 pr-0.5 pl-1.5 text-small">
          {filter.label}
          <button type="button" aria-label={`Remove ${filter.label}`} onClick={filter.onRemove} className="flex size-4 items-center justify-center rounded hover:bg-accent">
            <X className="size-3" />
          </button>
        </span>
      ))}
      {filters.length > 1 && <Button variant="ghost" size="xs" onClick={onClear}>Clear all</Button>}
    </div>
  )
}
