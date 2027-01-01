import * as TooltipPrimitive from '@radix-ui/react-tooltip'
import { useContext, type ComponentProps, type ReactElement, type ReactNode } from 'react'
import { stableContext } from '~/lib/stable-context'
import { cn } from '~/lib/utils'

/** True inside a Tip: a Button there already has its tooltip and makes none of its own. */
const InTip = stableContext('ui.tooltip.in-tip', false)
export const useInTip = () => useContext(InTip)

export function TooltipProvider({
  delayDuration = 300,
  ...props
}: ComponentProps<typeof TooltipPrimitive.Provider>) {
  return <TooltipPrimitive.Provider delayDuration={delayDuration} {...props} />
}

export function Tooltip(props: ComponentProps<typeof TooltipPrimitive.Root>) {
  return <TooltipPrimitive.Root {...props} />
}

export function TooltipTrigger(
  props: ComponentProps<typeof TooltipPrimitive.Trigger>,
) {
  return <TooltipPrimitive.Trigger {...props} />
}

export function TooltipContent({
  className,
  sideOffset = 6,
  children,
  ...props
}: ComponentProps<typeof TooltipPrimitive.Content>) {
  return (
    <TooltipPrimitive.Portal>
      <TooltipPrimitive.Content
        sideOffset={sideOffset}
        className={cn(
          'z-50 overflow-hidden rounded-md border border-border bg-popover px-2.5 py-1.5 text-small text-popover-foreground shadow-md',
          'animate-in fade-in-0 zoom-in-95 data-[state=closed]:animate-out data-[state=closed]:fade-out-0',
          className,
        )}
        {...props}
      >
        {children}
        <TooltipPrimitive.Arrow className='fill-popover' />
      </TooltipPrimitive.Content>
    </TooltipPrimitive.Portal>
  )
}

/** One control's tooltip: what it does, and its key when it has one. The control itself is the trigger. */
export function Tip({ label, keys, side, children }: { label: ReactNode; keys?: string; side?: ComponentProps<typeof TooltipPrimitive.Content>['side']; children: ReactElement }) {
  return <InTip.Provider value>
    <Tooltip>
      <TooltipTrigger asChild>{children}</TooltipTrigger>
      <TooltipContent side={side}>{label}{keys ? <kbd className="ml-2 font-sans text-muted-foreground">{keys}</kbd> : null}</TooltipContent>
    </Tooltip>
  </InTip.Provider>
}
