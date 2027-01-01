import { lazy, memo, Suspense, useEffect, useState } from 'react'
import { LoadingLine } from '~/components/ui/empty-state'
import { ErrorBoundary } from '~/components/ui/error-boundary'
import type { ScriptsViewId } from '../state/hooks'

// each view loads when it is first opened: a script opens on the one it was left on, and the rest cost nothing until they are used
const ScriptView = lazy(() => import('../script/script-view').then((module) => ({ default: module.ScriptView })))
const ShotsView = lazy(() => import('../shots/shots-view').then((module) => ({ default: module.ShotsView })))
const WorldView = lazy(() => import('../world/world-view').then((module) => ({ default: module.WorldView })))
const TimelineView = lazy(() => import('../timeline/timeline-view').then((module) => ({ default: module.TimelineView })))
const FilmView = lazy(() => import('../film/film-view').then((module) => ({ default: module.FilmView })))
const PoolView = lazy(() => import('../pool/pool-view').then((module) => ({ default: module.PoolView })))
const ShotFocus = lazy(() => import('../focus/shot-focus').then((module) => ({ default: module.ShotFocus })))

export const VIEW_LABEL: Record<ScriptsViewId, string> = { script: 'Script', shots: 'Shots', world: 'World', timeline: 'Timeline', film: 'Film', made: 'Made', focus: 'Shot' }

/** A loading line that waits a moment before it shows, so a quick load never flashes it. */
function QuietLoading({ what, delayMs = 300 }: { what: string; delayMs?: number }) {
  const [shown, setShown] = useState(false)
  useEffect(() => {
    const timer = setTimeout(() => setShown(true), delayMs)
    return () => clearTimeout(timer)
  }, [delayMs])
  return shown ? <LoadingLine what={what} className="px-6 py-5" /> : null
}

function View({ view }: { view: ScriptsViewId }) {
  switch (view) {
    case 'script': return <ScriptView />
    case 'shots': return <ShotsView />
    case 'world': return <WorldView />
    case 'timeline': return <TimelineView />
    case 'film': return <FilmView />
    case 'made': return <PoolView />
    case 'focus': return <ShotFocus />
  }
}

/**
 * The view in front, filling the shell's center. Switching views starts the next one fresh (its own remembered state comes back); a
 * view that throws stops alone with its reason and Retry, the rest of the page stays up.
 */
export const ViewArea = memo(function ViewArea({ view }: { view: ScriptsViewId }) {
  const label = VIEW_LABEL[view]
  return <ErrorBoundary key={view} label={label}>
    <Suspense fallback={<QuietLoading what={label.toLowerCase()} />}>
      <View view={view} />
    </Suspense>
  </ErrorBoundary>
})
