import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ListTodo } from 'lucide-react'
import { useState } from 'react'
import { closeFloatingWindow, floatingStore, openFloatingWindow, useFloatingWindows } from '~/components/floating'
import { runQueueAction, workQueueQuery, type QueueAction } from '~/lib/ai-queue/api'
import type { AppPolicies } from '~/lib/policies/schema'
import { QueueView } from './queue-view'
import { errorMessage } from '~/lib/format'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'

/**
 * The AI queue floating window: everything AI the app has in flight (proxy
 * model requests, agent sessions, ComfyUI image runs). Work keeps running
 * when the screen that started it closes; this window is where it is seen
 * and controlled. Opened from the top bar's AiQueueButton.
 */
export const AI_QUEUE_WINDOW_ID = 'ai-queue'

/** Fetches the queue, dispatches actions, and shows the error from the last one until the next. */
function AiQueueWindowBody() {
  const query = useQuery(workQueueQuery)
  const queryClient = useQueryClient()
  const [error, setError] = useState<string | null>(null)
  const mutation = useMutation({
    mutationFn: (action: QueueAction) => runQueueAction({ data: action }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ['work-queue'] }),
    onError: (cause) => setError(errorMessage(cause)),
  })

  function act(action: QueueAction) {
    setError(null)
    mutation.mutate(action)
  }

  if (!query.data) {
    return <div className="flex h-full items-center justify-center p-4">
      {query.isError ? <ErrorLine variant="inline" message={errorMessage(query.error)} /> : <LoadingLine what="the queue" />}
    </div>
  }

  return <div className="flex h-full min-h-0 flex-col">
    <ErrorLine variant="banner" message={error} onClear={() => setError(null)} className="m-2 shrink-0" />
    <QueueView data={query.data} onAction={act} pending={mutation.isPending ? mutation.variables ?? null : null} />
  </div>
}

/** Opens the AI queue window, or brings it to the front if it is already open. */
export function openAiQueue(policies: AppPolicies) {
  const size = policies.ui.windows.queue
  openFloatingWindow({
    id: AI_QUEUE_WINDOW_ID,
    title: 'AI queue',
    icon: ListTodo,
    group: 'ai-queue',
    size: { width: size.width, height: size.height },
    minSize: { width: size.minWidth, height: size.minHeight },
    content: <AiQueueWindowBody />,
  }, policies.ui.floating)
}

/** Closes the window when it is open, opens it otherwise. */
export function toggleAiQueue(policies: AppPolicies) {
  const open = floatingStore.state.windows.some((entry) => entry.id === AI_QUEUE_WINDOW_ID)
  if (open) closeFloatingWindow(AI_QUEUE_WINDOW_ID)
  else openAiQueue(policies)
}

/** Whether the AI queue window is currently open (the top bar button's pressed state). */
export function useAiQueueOpen(): boolean {
  return useFloatingWindows((state) => state.windows.some((entry) => entry.id === AI_QUEUE_WINDOW_ID))
}
