import * as Popover from '@radix-ui/react-popover'
import { Command } from 'cmdk'
import { Check, ChevronsUpDown, Search } from 'lucide-react'
import { Fragment, type ReactNode, useState } from 'react'
import { cn } from '~/lib/utils'

export type ComboboxOption = {
  value: string
  label: string
  /** Muted text after the label (also searchable). */
  detail?: string
  /** Heading the option is listed under; groups keep the order they first appear in. */
  group?: string
}

/** Every typed word must appear somewhere in the option (label, value or detail); plain substrings suit IDs better than fuzzy matching. */
function matchAllTerms(value: string, search: string): number {
  const haystack = value.toLowerCase()
  return search.toLowerCase().split(/\s+/).filter(Boolean).every((term) => haystack.includes(term)) ? 1 : 0
}

export function Combobox({
  value,
  onChange,
  options,
  placeholder = 'Select…',
  searchPlaceholder = 'Search…',
  emptyText = 'No results',
  disabled = false,
  allowCustom = false,
  search: controlledSearch,
  onSearchChange,
  id,
  header,
  'aria-label': ariaLabel,
  className,
}: {
  value: string
  onChange: (value: string) => void
  options: ComboboxOption[]
  placeholder?: string
  searchPlaceholder?: string
  emptyText?: string
  disabled?: boolean
  /** Typed text that matches no option can be used as the value ("Use …"). */
  allowCustom?: boolean
  /** Controlled filter text: kept by the caller (e.g. remembered), not cleared on close. */
  search?: string
  onSearchChange?: (search: string) => void
  id?: string
  /** Rendered at the right of the filter box (a sort choice). */
  header?: ReactNode
  'aria-label'?: string
  /** Extra classes for the trigger (e.g. a compact size). */
  className?: string
}) {
  const [open, setOpen] = useState(false)
  const [container, setContainer] = useState<HTMLElement | null>(null)
  const [ownSearch, setOwnSearch] = useState('')
  const controlled = controlledSearch !== undefined
  const search = controlled ? controlledSearch : ownSearch
  const setSearch = (next: string) => { if (controlled) onSearchChange?.(next); else setOwnSearch(next) }
  const selected = options.find((option) => option.value === value)
  const shown = selected?.label ?? (allowCustom && value ? value : null)
  const typed = search.trim()
  const custom = allowCustom && typed && !options.some((option) => option.value === typed) ? typed : null
  const choose = (next: string) => {
    onChange(next)
    setOpen(false)
  }

  return (
    <Popover.Root open={open} onOpenChange={(next) => { setOpen(next); if (!next && !controlled) setOwnSearch('') }}>
      <Popover.Trigger asChild>
        <button
          type="button"
          // inside a dialog the list portals into it: the dialog's scroll lock lets the wheel scroll only what is inside it
          ref={(element) => { setContainer(element?.closest<HTMLElement>('[role="dialog"]') ?? null) }}
          id={id}
          aria-label={ariaLabel}
          title={shown ?? undefined}
          disabled={disabled}
          className={cn(
            'flex h-9 w-full min-w-0 items-center justify-between gap-2 rounded-md border border-input bg-background px-3 text-ui shadow-xs outline-none transition-[color,box-shadow]',
            'focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30',
            'disabled:cursor-not-allowed disabled:opacity-50',
            className,
          )}
        >
          <span
            className={cn(
              'min-w-0 truncate text-left',
              shown ? 'text-foreground' : 'text-muted-foreground',
              allowCustom && shown && 'font-mono',
            )}
          >
            {shown ?? placeholder}
          </span>
          <ChevronsUpDown className="size-3.5 shrink-0 text-muted-foreground" />
        </button>
      </Popover.Trigger>
      <Popover.Portal container={container ?? undefined}>
        <Popover.Content
          side="bottom"
          align="start"
          sideOffset={4}
          collisionPadding={8}
          // as wide as its longest option (at least the field), within the screen; long names wrap rather than being cut
          className="z-50 w-max min-w-[max(16rem,var(--radix-popover-trigger-width))] max-w-[min(40rem,var(--radix-popover-content-available-width))] rounded-md border border-border bg-popover p-0 text-popover-foreground shadow-lg outline-none"
        >
          <Command loop shouldFilter filter={matchAllTerms}>
            <div className="flex items-center gap-2 border-b border-border px-3">
              <Search className="size-3.5 shrink-0 text-muted-foreground" />
              <Command.Input
                autoFocus
                value={search}
                onValueChange={setSearch}
                placeholder={searchPlaceholder}
                className="h-9 w-full bg-transparent text-ui text-foreground outline-none placeholder:text-muted-foreground"
              />
              {header}
            </div>
            <Command.List className="max-h-64 overflow-y-auto overscroll-contain p-1">
              {custom ? null : <Command.Empty className="px-2 py-4 text-center text-small text-muted-foreground">{emptyText}</Command.Empty>}
              {custom
                ? <Command.Item
                    forceMount
                    value={`custom ${custom}`}
                    onSelect={() => choose(custom)}
                    className="flex cursor-pointer items-center gap-2 rounded-sm px-2 py-1.5 text-ui outline-none select-none data-[selected=true]:bg-accent data-[selected=true]:text-accent-foreground"
                  >
                    <Check className="size-3.5 shrink-0 opacity-0" />
                    <span className="min-w-0 [overflow-wrap:anywhere]">Use <span className="font-mono">{custom}</span></span>
                  </Command.Item>
                : null}
              {groupOptions(options).map(([group, items]) => group
                ? <Command.Group key={group} heading={group} className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:pt-2 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-[10px] [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:tracking-wide [&_[cmdk-group-heading]]:text-muted-foreground [&_[cmdk-group-heading]]:uppercase">
                    {items.map((option) => <ComboboxItem key={option.value || 'none'} option={option} selected={option.value === value} onSelect={choose} />)}
                  </Command.Group>
                : <Fragment key="">{items.map((option) => <ComboboxItem key={option.value || 'none'} option={option} selected={option.value === value} onSelect={choose} />)}</Fragment>)}
            </Command.List>
          </Command>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

/** Options in groups, in the order groups first appear; ungrouped options come first. */
function groupOptions(options: ComboboxOption[]): [string | null, ComboboxOption[]][] {
  const groups = new Map<string | null, ComboboxOption[]>([[null, []]])
  for (const option of options) {
    const key = option.group ?? null
    if (!groups.has(key)) groups.set(key, [])
    groups.get(key)!.push(option)
  }
  return [...groups.entries()].filter(([, items]) => items.length)
}

function ComboboxItem({ option, selected, onSelect }: { option: ComboboxOption; selected: boolean; onSelect: (value: string) => void }) {
  return (
    <Command.Item
      value={`${option.label} ${option.value} ${option.detail ?? ''} ${option.group ?? ''}`}
      onSelect={() => onSelect(option.value)}
      className="flex cursor-pointer items-start gap-2 rounded-sm px-2 py-1.5 text-ui outline-none select-none data-[selected=true]:bg-accent data-[selected=true]:text-accent-foreground"
    >
      <Check className={cn('mt-0.5 size-3.5 shrink-0', selected ? 'opacity-100' : 'opacity-0')} />
      <span className="min-w-0 flex-1">
        <span className="block font-mono [overflow-wrap:anywhere]">{option.label}</span>
        {option.detail ? <span className="block text-small text-muted-foreground [overflow-wrap:anywhere]">{option.detail}</span> : null}
      </span>
    </Command.Item>
  )
}
