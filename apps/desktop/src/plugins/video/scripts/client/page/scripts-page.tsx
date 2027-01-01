import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, Trash2, X } from 'lucide-react'
import { memo, type ReactNode, useCallback, useMemo, useRef } from 'react'
import { SessionShell } from '~/components/session-shell/session-shell'
import type { ShellArea } from '~/components/studio-kit/types'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { ErrorBoundary } from '~/components/ui/error-boundary'
import { InlineName } from '~/components/ui/inline-name'
import { Tip } from '~/components/ui/tooltip'
import { PluginLink } from '~/lib/plugins/host/context'
import { SCRIPTS_HOME } from '~/plugins/video/contracts/paths'
import { SCRIPTS_ATTR, scriptsTarget } from '../../contracts/targets'
import { hasMedium, MediumField } from '../kit/medium-field'
import { dismissNotice, useNotices } from '../kit/notices'
import { scriptsListQuery } from '../queries'
import { ScriptsProvider } from '../state/provider'
import { type ScriptsViewId, useScripts, useScriptsView } from '../state/hooks'
import { Outline } from './outline'
import { ScriptsToolbar, useTakeWheel } from './toolbar'
import { ViewArea } from './view-area'

/** Views without a tab: Shot focus is opened from a shot, wherever it is shown. */
const TABLESS_VIEWS: readonly string[] = ['focus']

const noBrowserMenu = (event: { target: EventTarget; preventDefault(): void }) => {
  const element = event.target as HTMLElement | null
  if (element && (element.isContentEditable || /^(INPUT|TEXTAREA)$/.test(element.tagName))) return
  event.preventDefault()
}

function BackLink({ primary = false }: { primary?: boolean }) {
  return <Button asChild variant={primary ? 'default' : 'outline'} size="sm"><PluginLink href={SCRIPTS_HOME}><ArrowLeft className="size-3.5" />All scripts</PluginLink></Button>
}

/** Back to the scripts, and the script's name, renamed in place (double-click or F2). */
const Title = memo(function Title() {
  const { session, actions } = useScripts()
  const rename = useCallback(async (name: string) => { await actions.change({ type: 'rename', name }) }, [actions])
  return <>
    <Tip label="All scripts" side="bottom">
      <Button asChild variant="ghost" size="icon-sm" aria-label="All scripts" className="text-muted-foreground hover:text-foreground">
        <PluginLink href={SCRIPTS_HOME}><ArrowLeft className="size-4" /></PluginLink>
      </Button>
    </Tip>
    <InlineName value={session?.name ?? ''} onRename={rename} ariaLabel="Script name" className="max-w-52 min-w-16 px-1.5 text-[14px] font-semibold" />
  </>
})

/** What went wrong or what just happened, bottom right; a click on a notice sends it away. */
function NoticeStack() {
  const notices = useNotices()
  if (!notices.length) return null
  return <div role="status" className="pointer-events-none absolute right-3 bottom-3 z-40 flex w-80 max-w-[calc(100%-1.5rem)] flex-col gap-1.5">
    {notices.map((notice) => <div key={notice.id} className="pointer-events-auto flex items-start gap-2 rounded-md border border-border bg-popover p-2.5 text-popover-foreground shadow-lg">
      <div className="min-w-0 flex-1">
        <p className="text-small font-medium">{notice.title}</p>
        {notice.detail ? <p className="text-[11px] break-words text-muted-foreground">{notice.detail}</p> : null}
      </div>
      <Button variant="ghost" size="icon-sm" aria-label="Dismiss" onClick={() => dismissNotice(notice.id)} className="size-5 shrink-0"><X className="size-3" /></Button>
    </div>)}
  </div>
}

/** While the script has no medium nothing can be drawn: a strip over the view says so, with the field to type it in. */
const MediumNotice = memo(function MediumNotice() {
  const { session } = useScripts()
  if (!session || hasMedium(session.story?.medium)) return null
  return <div role="status" className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-amber-500/30 bg-amber-500/10 px-4 py-2 text-small text-amber-800 dark:text-amber-300">
    <label htmlFor="scripts-notice-medium" className="min-w-0 flex-1">Set a medium before anything is drawn: Bit sets it when he plans, or type it here.</label>
    <MediumField id="scripts-notice-medium" className="w-64 text-foreground" />
  </div>
})

/** A drive that stopped by itself says why over the view, with the way on (the same words are under Make it). */
const DriveNotice = memo(function DriveNotice() {
  const { session, actions } = useScripts()
  const [takeWheel, sending] = useTakeWheel()
  const halted = session?.drive?.halted ?? null
  if (!halted) return null
  return <div role="alert" data-scripts="drive-halted" className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-destructive/30 bg-destructive/10 px-4 py-2 text-small text-destructive">
    <p className="min-w-0 flex-1 break-words">Bit stopped making the script: {halted}</p>
    <Button variant="default" size="sm" onClick={() => void actions.change({ type: 'drive.resume' })} title="The same drive goes on from where it stands: what halted it is made again">Go on</Button>
    <Button variant="outline" size="sm" disabled={sending} onClick={() => void takeWheel()} title="Clears the stopped drive: the script is yours again, and Make it can start a new one">Take the wheel</Button>
  </div>
})

/** The shell's view tabs, with a count where it says something: the shots and the World's entities. */
function shellViews(shots: number, entities: number, made: number): ShellArea[] {
  const count = (value: number) => value > 0 ? String(value) : null
  return [
    { id: 'script', label: 'Script', group: 'views', badge: null },
    { id: 'shots', label: 'Shots', group: 'views', badge: count(shots) },
    { id: 'world', label: 'World', group: 'views', badge: count(entities) },
    { id: 'timeline', label: 'Timeline', group: 'views', badge: null },
    { id: 'film', label: 'Film', group: 'views', badge: null },
    { id: 'made', label: 'Made', group: 'views', badge: count(made) },
    { id: 'focus', label: 'Shot', group: 'views', badge: null },
  ]
}

/** The open script: the shell with the toolbar, the Outline rail and the view in front. */
const Shell = memo(function Shell({ sessionId }: { sessionId: string }) {
  const [view, setView] = useScriptsView()
  const { session, items } = useScripts()
  const shots = session?.shots.length ?? 0
  const entities = session?.entities.length ?? 0
  const made = useMemo(() => items.filter((item) => (item.kind === 'take' || item.kind === 'film') && item.state === 'ready').length, [items])
  const areas = useMemo(() => shellViews(shots, entities, made), [shots, entities, made])
  // the setter may change identity between renders; the shell is told one function for good
  const choose = useRef(setView)
  choose.current = setView
  const onView = useCallback((next: string) => choose.current(next as ScriptsViewId), [])
  // each part stops alone when it throws: the rest of the page stays up
  const title = useMemo(() => <ErrorBoundary label="The title" variant="banner"><Title /></ErrorBoundary>, [])
  const actions = useMemo(() => <ErrorBoundary label="The toolbar" variant="banner"><ScriptsToolbar /></ErrorBoundary>, [])
  const rail = useMemo(() => <ErrorBoundary label="The Outline" variant="banner"><Outline /></ErrorBoundary>, [])
  const content = useMemo(() => <div {...{ [SCRIPTS_ATTR]: scriptsTarget.view(view) }} className="flex h-full min-h-0 min-w-0 flex-col">
    <ErrorBoundary label="The drive notice" variant="banner"><DriveNotice /></ErrorBoundary>
    <ErrorBoundary label="The medium notice" variant="banner"><MediumNotice /></ErrorBoundary>
    <div className="min-h-0 min-w-0 flex-1"><ViewArea view={view} /></div>
  </div>, [view])
  // right-click is ours: what can be acted on has its own menu, and the browser's never shows (text fields keep theirs, for spelling and paste)
  return <div className="relative h-full min-h-0" onContextMenu={noBrowserMenu}>
    <SessionShell title={title} areas={areas} area={view} onArea={onView} actions={actions} rail={rail} railKey={`video.scripts.rail.${sessionId}`} railLabel="Outline" hiddenTabs={TABLESS_VIEWS}>
      {content}
    </SessionShell>
    <ErrorBoundary label="The notices" variant="banner"><NoticeStack /></ErrorBoundary>
  </div>
})

/** Holds the page until the script is there: a loading line, the reason it failed, or a plain "deleted" with the way back. */
function Gate({ sessionId, children }: { sessionId: string; children: ReactNode }) {
  const { view, error } = useScripts()
  const list = useQuery(scriptsListQuery())
  if (view) return children
  const gone = list.isSuccess && !list.isFetching && !list.data.some((item) => item.id === sessionId)
  if (gone) {
    return <div className="flex h-full items-center justify-center px-6 py-10">
      <EmptyState icon={Trash2} title="This script was deleted" action={<BackLink primary />} className="border-0 p-0">It is no longer in this workspace.</EmptyState>
    </div>
  }
  if (error) return <div className="flex flex-col items-start gap-3 px-6 py-5"><ErrorLine variant="banner" message={error} className="self-stretch" /><BackLink /></div>
  return <LoadingLine what="the script" className="px-6 py-5" />
}

function Open({ sessionId }: { sessionId: string }) {
  const shell = useMemo(() => <Shell sessionId={sessionId} />, [sessionId])
  return <ScriptsProvider sessionId={sessionId}><Gate sessionId={sessionId}>{shell}</Gate></ScriptsProvider>
}

/** /video/scripts/$sessionId: one script, its views under the toolbar, the Outline beside them. */
export function ScriptsPage({ params }: { params: Record<string, string> }) {
  return <Open key={params.sessionId ?? ''} sessionId={params.sessionId ?? ''} />
}
