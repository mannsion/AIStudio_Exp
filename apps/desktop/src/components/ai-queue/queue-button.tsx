import { useQuery } from '@tanstack/react-query'
import { ListTodo } from 'lucide-react'
import { Button } from '~/components/ui/button'
import { Tooltip, TooltipContent, TooltipTrigger } from '~/components/ui/tooltip'
import { workQueueQuery } from '~/lib/ai-queue/api'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { queueBadgeCount, queueIsBusy } from './queue-model'
import { toggleAiQueue, useAiQueueOpen } from './queue-window'

/**
 * Top bar entry point for the AI queue window: a count of active items (hidden
 * at zero) and a subtle pulse while anything is running, so the user notices
 * work in flight without opening the window. Shares the window's event-driven
 * query, so opening the window shows the same numbers with no extra fetch.
 */
export function AiQueueButton() {
  const policies = usePolicies()
  const open = useAiQueueOpen()
  // Only the badge: the queue view changes with every progress step, the count and busy dot rarely (select re-renders on change only).
  const badge = useQuery({ ...workQueueQuery, select: (data) => ({ count: queueBadgeCount(data), busy: queueIsBusy(data) }) })
  const count = badge.data?.count ?? 0
  const busy = badge.data?.busy ?? false
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="AI queue"
          aria-pressed={open}
          onClick={() => toggleAiQueue(policies)}
          className={cn('relative', open && 'bg-accent text-accent-foreground')}
        >
          <ListTodo className="size-4" />
          {busy ? <span aria-hidden className="absolute right-0.5 bottom-0.5 size-1.5 animate-pulse rounded-full bg-primary" /> : null}
          {count > 0
            ? <span aria-hidden className="absolute -top-1 -right-1 flex h-3.5 min-w-3.5 items-center justify-center rounded-full bg-primary px-1 font-mono text-[9px] font-medium tabular-nums text-primary-foreground">
                {count > policies.ui.queue.badgeMax ? `${policies.ui.queue.badgeMax}+` : count}
              </span>
            : null}
        </Button>
      </TooltipTrigger>
      <TooltipContent>AI queue</TooltipContent>
    </Tooltip>
  )
}
