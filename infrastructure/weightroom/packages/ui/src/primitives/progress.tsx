import * as ProgressPrimitive from '@radix-ui/react-progress'
import type { ComponentProps } from 'react'
import { cn } from '../lib/utils.ts'

export type ProgressProps = Omit<ComponentProps<typeof ProgressPrimitive.Root>, 'value'> & {
  /** 0–100; omit (or pass `null`) for an indeterminate bar */
  value?: number | null
}

export function Progress({ className, value, ...props }: ProgressProps) {
  const clamped = value === null || value === undefined ? null : Math.max(0, Math.min(100, value))
  return (
    <ProgressPrimitive.Root
      className={cn('relative h-1.5 w-full overflow-hidden rounded-full bg-muted', className)}
      value={clamped ?? undefined}
      {...props}
    >
      <ProgressPrimitive.Indicator
        className={cn(
          'h-full w-full flex-1 rounded-full bg-primary transition-transform duration-300',
          clamped === null && 'w-1/3 animate-pulse',
        )}
        style={clamped === null ? undefined : { transform: `translateX(-${100 - clamped}%)` }}
      />
    </ProgressPrimitive.Root>
  )
}
