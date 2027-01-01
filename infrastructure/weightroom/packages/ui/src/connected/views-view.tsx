import { useSyncViews, useViews } from '../../../react/mod.ts'
import { usePersistentScroll } from '../lib/persistent-state.ts'
import { ErrorState } from '../primitives/error-state.tsx'
import { Spinner } from '../primitives/spinner.tsx'
import { ViewsPanel } from '../components/views-panel.tsx'

export type ViewsViewProps = { className?: string }

export function ViewsView({ className }: ViewsViewProps) {
  const views = useViews()
  const sync = useSyncViews()
  const scrollRef = usePersistentScroll('views', { ready: views.isSuccess })

  if (views.isPending) return <Spinner className={className} />
  if (views.isError) return <ErrorState message={views.error.message} onRetry={() => views.refetch()} className={className} />

  return (
    <div ref={scrollRef} className={className}>
      <ViewsPanel views={views.data ?? []} onSync={() => sync.mutate()} syncing={sync.isPending} />
    </div>
  )
}
