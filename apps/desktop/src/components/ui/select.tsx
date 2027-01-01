import { ChevronDown } from 'lucide-react'
import type { ComponentProps } from 'react'
import { cn } from '~/lib/utils'

/** `containerClassName` sizes the wrapper (the chevron sits at its right edge); it is full width by default. */
export function Select({ className, containerClassName, children, ...props }: ComponentProps<'select'> & { containerClassName?: string }) {
  return (
    <div className={cn('relative w-full', containerClassName)}>
      <select
        className={cn(
          'h-9 w-full min-w-0 appearance-none rounded-md border border-input bg-background pr-8 pl-3 text-ui text-foreground shadow-xs outline-none transition-[color,box-shadow]',
          'focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30',
          'disabled:cursor-not-allowed disabled:opacity-50',
          className,
        )}
        {...props}
      >
        {children}
      </select>
      <ChevronDown className="pointer-events-none absolute top-1/2 right-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
    </div>
  )
}
