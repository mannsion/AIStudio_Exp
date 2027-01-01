import { ArrowLeft, ChevronDown, ChevronUp, LoaderCircle } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef } from 'react'
import { Resizer } from '~/components/dock/resizer'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import { PluginLink, usePluginHost, usePluginHostSelector, usePluginRemembered, usePluginRememberedBool } from '~/lib/plugins/host/context'
import { STAGE_LABELS, type Brief, type StageId } from '../../contracts/types'
import { activeRun, badges, currentStep, hairShown, runToShow } from '../../domain/view'
import { characterPage, CHARACTERS_HOME, remembered, stageOfSearch } from '../paths'
import { Activity } from './activity'
import { DesignView } from './design-view'
import { HairView } from './hair-view'
import { MeshView } from './mesh-view'
import { MotionView } from './motion-view'
import { StageRail } from './rail'
import { askForStage, readNextParams, useCharacterActions, useCharacterView, useSelectedStage, useViewedRun } from './state'
import { StudioToolbar } from './toolbar'
import { ViewsView } from './views-view'

const RAIL = { min: 200, max: 420, fallback: 240 }
const STRIP = { min: 90, max: 480, fallback: 170 }

const clampNumber = (text: string, { min, max, fallback }: typeof RAIL) => {
  const value = Number(text)
  return Number.isFinite(value) && value > 0 ? Math.min(max, Math.max(min, value)) : fallback
}

/** A pane edge that moves the DOM while it is dragged and remembers the size once it is let go. */
function usePaneSize(key: string, bounds: typeof RAIL, axis: 'width' | 'height', sign: 1 | -1) {
  const [stored, remember] = usePluginRemembered(key, String(bounds.fallback))
  const size = clampNumber(stored, bounds)
  const element = useRef<HTMLDivElement | null>(null)
  const live = useRef(size)
  live.current = size
  const onDelta = useCallback((delta: number) => {
    live.current = Math.min(bounds.max, Math.max(bounds.min, live.current + sign * delta))
    if (element.current) element.current.style[axis] = `${live.current}px`
  }, [bounds, axis, sign])
  const onEnd = useCallback(() => remember(String(Math.round(live.current))), [remember])
  return { size, element, onDelta, onEnd }
}

/**
 * /characters/$characterId: the studio. The toolbar; the stages down the left; the selected stage's main view in the centre; its
 * activity in a strip at the bottom; its inspector in the right dock (module.tsx publishes it). `?stage=` opens it on a stage.
 */
export function CharacterStudio({ params }: { params: Record<string, string> }) {
  const id = params.characterId ?? ''
  const { character, live, error, refetch } = useCharacterView(id)
  const [stage, selectStage] = useSelectedStage(id)
  const [viewed, view] = useViewedRun(id, stage)
  const actions = useCharacterActions(id)
  const host = usePluginHost()
  const search = usePluginHostSelector((state) => state.location.search)
  const asked = stageOfSearch(search)
  // `?stage=` selects the stage, then the address loses it, so the character keeps one tab
  useEffect(() => {
    if (!asked) return
    selectStage(asked)
    // held past the stored choices' late arrival on a slow first load (state.ts)
    askForStage(id, asked)
    const withStage = host.snapshot().location.href
    void host.navigation.open(characterPage(id)).then(() => host.tabs.close(withStage))
  }, [asked, selectStage, host, id])
  const rail = usePaneSize(remembered.rail, RAIL, 'width', 1)
  const strip = usePaneSize(remembered.activity, STRIP, 'height', -1)
  const [stripOpen, setStripOpen] = usePluginRememberedBool(remembered.activityOpen, true)

  const { run: runStage, cancel, pick, setBrief } = actions
  // Run all follows the working stage as its chain moves on, until the user picks a stage themselves
  const follow = useRef(false)
  const choose = useCallback((which: StageId) => { follow.current = false; selectStage(which) }, [selectStage])
  const onRun = useCallback((which: StageId) => {
    follow.current = false
    selectStage(which)
    void runStage(which, readNextParams(host, id, which))
  }, [runStage, host, id, selectStage])
  const onRunAll = useCallback((from: StageId) => {
    follow.current = true
    selectStage(from)
    void runStage(from, readNextParams(host, id, from), 'rig')
  }, [runStage, host, id, selectStage])
  const working = live?.run?.stage ?? null
  const chainLeft = (live?.queued.length ?? 0) > 0
  useEffect(() => {
    if (!follow.current) return
    if (working) selectStage(working)
    else if (!chainLeft) follow.current = false
  }, [working, chainLeft, selectStage])
  const onStop = useCallback((runId: string) => void cancel(runId), [cancel])
  const onPick = useCallback((runId: string) => void pick('design', runId), [pick])
  const onSave = useCallback((patch: Partial<Brief>) => void setBrief(patch), [setBrief])
  const states = useMemo(() => character ? badges(character) : null, [character])

  if (error) {
    return <div className="space-y-3 p-6">
      <ErrorLine variant="banner" message={errorMessage(error)} onRetry={() => void refetch()} />
      <Button asChild variant="outline" size="sm"><PluginLink href={CHARACTERS_HOME}><ArrowLeft className="size-3.5" />All characters</PluginLink></Button>
    </div>
  }
  if (!character || !states) return <LoadingLine what="the character" className="p-6" />
  const run = runToShow(character, stage, viewed)
  const runs = character.stages[stage].runs
  const active = activeRun(character, stage)
  const step = active ? currentStep(active) : null

  return <div className="flex h-full min-h-0 flex-col">
    <StudioToolbar character={character} actions={actions} onRunAll={onRunAll} />
    <div className="flex min-h-0 flex-1">
      <div ref={rail.element} style={{ width: rail.size }} className="shrink-0 border-r border-border">
        <StageRail character={character} states={states} selected={stage} onSelect={choose} onRun={onRun} onStop={onStop} />
      </div>
      <Resizer orientation="x" onDelta={rail.onDelta} onEnd={rail.onEnd} className="-ml-1" />
      <div className="flex min-w-0 flex-1 flex-col">
        <main className="relative min-h-0 flex-1">
          {actions.error
            ? <div className="absolute top-2 left-1/2 z-20 w-[min(36rem,calc(100%-1rem))] -translate-x-1/2 rounded-md bg-popover shadow-lg">
              <ErrorLine variant="banner" message={actions.error} onClear={actions.clear} />
            </div>
            : null}
          {active && run && active.id !== run.id
            ? <div role="status" className="absolute top-0 right-0 left-0 z-10 flex h-7 items-center gap-2 border-b border-sky-500/40 bg-sky-500/10 px-3 text-[11px] text-sky-800 dark:text-sky-200">
              <LoaderCircle className={cn('size-3.5', active.status === 'running' && 'animate-spin')} />
              <span className="font-medium">{active.status === 'running' ? 'Working on a new run' : 'A new run is waiting'}</span>
              <span className="min-w-0 flex-1 truncate">{step ? `${step.label}${step.note ? ` · ${step.note}` : ''}` : ''} · showing the picked run until it is done</span>
              <button type="button" onClick={() => view(active.id)} className="shrink-0 font-medium hover:underline">Show it</button>
            </div>
            : null}
          {viewed && run && viewed === run.id && run.id !== character.stages[stage].picked
            ? <div className="absolute bottom-2 left-1/2 z-20 flex -translate-x-1/2 items-center gap-2 rounded-md border border-border bg-popover px-2 py-1 text-[11px] shadow">
              Showing a run that is not the picked one
              <button type="button" onClick={() => view('')} className="font-medium text-primary hover:underline">Back to the picked run</button>
            </div>
            : null}
          {stage === 'design' ? <DesignView character={character} live={live} onPick={onPick} onSave={onSave} />
            : stage === 'views' ? <ViewsView character={character} run={run} live={live} />
            : stage === 'hair' && hairShown(run).kind !== 'fitted' ? <HairView character={character} run={run} live={live} />
            : stage === 'motion' ? <MotionView character={character} run={run} live={live} />
            : <MeshView character={character} stage={stage} run={run} live={live} />}
        </main>
        {stripOpen ? <Resizer orientation="y" onDelta={strip.onDelta} onEnd={strip.onEnd} className="-mt-1" /> : null}
        <section aria-label="Activity" ref={stripOpen ? strip.element : undefined} style={stripOpen ? { height: strip.size } : undefined}
          className="flex shrink-0 flex-col border-t border-border">
          <button type="button" onClick={() => setStripOpen(!stripOpen)} aria-expanded={stripOpen}
            className="flex h-7 shrink-0 items-center gap-1.5 px-2 text-left text-[11px] font-medium text-muted-foreground hover:text-foreground">
            {stripOpen ? <ChevronDown className="size-3.5" /> : <ChevronUp className="size-3.5" />}
            Activity · {STAGE_LABELS[stage]}
            <span className="font-normal">{runs.length ? `${runs.length} run${runs.length === 1 ? '' : 's'}` : ''}</span>
            {live?.queued.length ? <span className="font-normal">· {live.queued.length} waiting: {live.queued.map((item) => STAGE_LABELS[item.stage]).join(', ')}</span> : null}
          </button>
          {stripOpen ? <div className="min-h-0 flex-1"><Activity runs={runs} /></div> : null}
        </section>
      </div>
    </div>
  </div>
}
