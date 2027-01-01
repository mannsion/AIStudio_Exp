import { cn } from '~/lib/utils'

/** A segmented single choice (a radio group drawn as joined buttons): a few short options, one always chosen. */
export function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: { value: T; label: string }[]; onChange: (value: T) => void }) {
  return <div role="radiogroup" aria-label={label} className="grid auto-cols-fr grid-flow-col gap-1 rounded-md border border-border bg-muted/40 p-1">
    {options.map((option) => <button key={option.value} type="button" role="radio" aria-checked={option.value === value} onClick={() => onChange(option.value)}
      className={cn('rounded px-3 py-1.5 text-ui', option.value === value ? 'bg-background font-medium text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground')}>{option.label}</button>)}
  </div>
}
