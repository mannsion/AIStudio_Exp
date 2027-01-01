import * as Popover from '@radix-ui/react-popover'
import { Check, ChevronDown } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import { cn } from '~/lib/utils'

export type PickerOption<T extends string> = { value: T; label: string; detail?: string }

/** A segment of the top bar's one control group (the group draws the border and the lines between): the choice in a word or two. */
export const SEGMENT = 'h-8 shrink-0 rounded-none px-3 text-sm data-[state=open]:bg-accent'

/**
 * A dropdown that says the choice in a word or two when closed ("Fastest", "Default") and explains every option when open (its
 * label and a line of what it does).
 */
export function Picker<T extends string>({ value, options, onChange, ariaLabel }: { value: T; options: readonly PickerOption<T>[]; onChange: (value: T) => void; ariaLabel: string }) {
  const [open, setOpen] = useState(false)
  const current = options.find((option) => option.value === value)
  return <Popover.Root open={open} onOpenChange={setOpen}>
    <Popover.Trigger asChild>
      <Button variant="ghost" aria-label={ariaLabel} className={SEGMENT}>{current?.label ?? value}<ChevronDown className="size-4 opacity-50" /></Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content align="start" sideOffset={6} collisionPadding={12} className="z-50 max-h-[70vh] w-[22rem] overflow-y-auto rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-xl outline-none">
        {options.map((option) => {
          const on = option.value === value
          return <button key={option.value} type="button" onClick={() => { onChange(option.value); setOpen(false) }}
            className={cn('flex w-full items-start gap-2.5 rounded-md px-2.5 py-2 text-left outline-none hover:bg-muted focus-visible:bg-muted', on && 'bg-muted/60')}>
            <Check className={cn('mt-0.5 size-4 shrink-0 text-primary', !on && 'invisible')} />
            <span className="min-w-0">
              <span className="block text-sm font-medium">{option.label}</span>
              {option.detail ? <span className="block text-xs leading-snug text-muted-foreground">{option.detail}</span> : null}
            </span>
          </button>
        })}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
