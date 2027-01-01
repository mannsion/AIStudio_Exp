import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type ReactElement, useCallback, useEffect, useRef, useState } from 'react'
import { useAgentSession } from '~/components/agent-chat/agent-panel'
import { PresenceLayer, useBitSettings, useToolEntries } from '~/components/bit'
import { ErrorLine } from '~/components/ui/alert'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import { stopAgentSession } from '~/lib/agents/api'
import { usePolicies } from '~/lib/policies/context'
import { useRemembered } from '~/store/app-store'
import type { ForgeMode, RackLora } from '~/plugins/model-studio/contracts/types'
import { cancelForgeWork, deleteForgeRenders, forgeRenderQuery, forgeSessionQuery } from '../api'
import { ForgeConfigDialog } from '../agent/forge-agent-panel'
import { FORGE_PROFILE } from '../agent/profile'
import { FORGE_BIT } from '../bit/adapter'
import { useForgeStage } from '../bit/use-forge-stage'
import { SaveDialog } from '../save-dialog'
import { type ModeProps, useForgeActions } from './actions'
import { SessionHeader } from './header'
import { DissectMode } from './modes/dissect'
import { ExploreMode } from './modes/explore'
import { ForgeMode as ForgeView } from './modes/forge'
import { HuntMode } from './modes/hunt'
import { TraceMode } from './modes/trace'
import { Rack, rackEntry, STRENGTH_MAX, STRENGTH_MIN } from './rack'
import { Renders } from './renders'
import { Shelf } from './shelf'
import { forgeShelfQuery, type ShelfLora } from './shelf-api'
import { loraKey } from './colors'

const EMPTY: never[] = []
const MODE_VIEWS: Record<ForgeMode, (props: ModeProps) => ReactElement> = { explore: ExploreMode, dissect: DissectMode, trace: TraceMode, forge: ForgeView, hunt: HuntMode }

/**
 * A LoRA Forge session on one screen, without page scroll: header, shelf, the rack and the mode below it, the renders stream.
 * Every target carries a `data-forge` id for Bit (bit/adapter.ts). The view shows a staged copy of the session
 * (bit/use-forge-stage.ts): what the forge agent changes appears as Bit performs it, and while the agent works the view is locked.
 */
export function ForgeSessionPage({ params }: { params: Record<string, string> }) {
  const sessionId = params.sessionId ?? ''
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const view = useQuery({ ...forgeSessionQuery(sessionId), enabled: Boolean(sessionId) })
  const shelf = useQuery(forgeShelfQuery)
  const live = view.data?.session
  const [count, setCount] = useRemembered('studio.run.count', '1')
  const [seedLock, setSeedLock] = useRemembered(`studio.seeds.${sessionId}`)
  const bit = useBitSettings()
  const [strip, setStrip] = useState(0)
  const [configOpen, setConfigOpen] = useState(false)
  const [saving, setSaving] = useState<string | null>(null)
  const [doomed, setDoomed] = useState<string | null>(null)

  const agent = useAgentSession(FORGE_PROFILE, sessionId)
  const entries = useToolEntries(FORGE_PROFILE, sessionId)
  const turnRunning = Boolean(agent.view.data?.turn?.running)
  // the session as shown: the agent's changes appear as Bit performs them, the user's own at once
  const staged = useForgeStage(sessionId, live, view.data?.renders, { agentRunning: turnRunning, animate: bit.on })
  const { rack, mode, renders, best } = staged
  const drafts = live?.drafts.filter((draft) => staged.drafts.includes(draft.id)) ?? EMPTY
  const stopAgent = useCallback(async () => {
    const owner = agent.view.data?.sessionId
    if (owner) await stopAgentSession({ data: { sessionId: owner } })
    await agent.refresh()
  }, [agent])

  // the last two renders picked, for Space
  const picks = useRef<string[]>([])
  const selectedNow = live?.selected ?? null
  useEffect(() => { if (selectedNow && picks.current.at(-1) !== selectedNow) picks.current = [...picks.current.filter((id) => id !== selectedNow), selectedNow].slice(-2) }, [selectedNow])
  const patchRef = useRef<(patch: { selected: string | null }) => Promise<void>>(async () => {})
  const select = useCallback((id: string | null) => { void patchRef.current({ selected: id }) }, [])
  const actions = useForgeActions(sessionId, select)
  patchRef.current = actions.patch

  const selected = live?.selected ?? null
  const render = useQuery({ ...forgeRenderQuery(sessionId, selected ?? ''), enabled: Boolean(selected) && Boolean(sessionId) })
  const renderData = selected ? render.data ?? null : null

  const addLora = useCallback((lora: Pick<ShelfLora, 'lora' | 'sha256' | 'name'>) => {
    const current = queryClient.getQueryData<typeof view.data>(['forge-session', sessionId])?.session.rack ?? []
    if (current.length >= policies.studio.rackMax || current.some((item) => loraKey(item) === loraKey(lora))) return
    void actions.patch({ rack: [...current, rackEntry(lora)] })
  }, [actions, policies.studio.rackMax, queryClient, sessionId])
  const addTrigger = (word: string) => {
    if (!live || live.concept.prompt.toLowerCase().includes(word.toLowerCase())) return
    void actions.patch({ concept: { ...live.concept, prompt: live.concept.prompt ? `${live.concept.prompt}, ${word}` : word } })
  }
  const setRack = (next: RackLora[]) => void actions.patch({ rack: next })

  const running = Boolean(view.data && (view.data.queue.running.length || view.data.queue.queued))
  const runNow = () => { if (live?.concept.prompt.trim()) void actions.run(Number(count) || 1, seedLock === '1') }
  const flip = () => { if (picks.current.length === 2) select(picks.current[0]) }

  // keys: 1-9 pick a strip, ↑/↓ nudge it, R renders, Space flips, T traces the selected render. Keys typed in a dialog, a
  // slider or a list belong to it.
  const inWidget = (event: KeyboardEvent) => Boolean((event.target as HTMLElement | null)?.closest('[role="dialog"], [role="slider"], [role="listbox"]'))
  const liveSession = () => queryClient.getQueryData<typeof view.data>(['forge-session', sessionId])?.session
  const pickStrip = (digit: number) => (event: KeyboardEvent) => {
    const rack = liveSession()?.rack
    if (inWidget(event) || !rack || digit > rack.length) return
    setStrip(digit - 1)
    event.preventDefault()
  }
  const nudge = (direction: 1 | -1) => (event: KeyboardEvent) => {
    const current = liveSession()
    const lora = current?.rack[strip]
    if (inWidget(event) || !current || !lora) return
    event.preventDefault()
    const strength = Math.round(Math.min(STRENGTH_MAX, Math.max(STRENGTH_MIN, lora.strength + (event.shiftKey ? 0.01 : 0.05) * direction)) * 100) / 100
    void actions.patch({ rack: current.rack.map((item, index) => index === strip ? { ...item, strength } : item) })
  }
  const flipKey = (event: KeyboardEvent) => {
    if (inWidget(event) || !liveSession() || (event.target as HTMLElement | null)?.closest('button, a')) return
    event.preventDefault()
    flip()
  }
  const runKey = (event: KeyboardEvent) => { if (!inWidget(event) && liveSession()) runNow() }
  const traceKey = (event: KeyboardEvent) => {
    const selectedRender = liveSession()?.selected
    if (!inWidget(event) && selectedRender) void actions.trace(selectedRender)
  }
  useHotkeys({
    ...Object.fromEntries(Array.from({ length: 9 }, (_, index) => [String(index + 1), pickStrip(index + 1)])),
    ArrowUp: nudge(1), 'Shift+ArrowUp': nudge(1), ArrowDown: nudge(-1), 'Shift+ArrowDown': nudge(-1),
    Space: flipKey, r: runKey, 'Shift+r': runKey, t: traceKey, 'Shift+t': traceKey,
  }, { enabled: Boolean(live) })

  if (!sessionId || view.isError) return <ErrorLine variant="page" message={view.error ? errorMessage(view.error) : 'This session could not be opened.'} />
  if (!view.data || !live) return <LoadingLine what="the session" className="p-6" />

  const { queue } = view.data
  const shown = { ...live, rack, mode, drafts }
  const modeProps: ModeProps = { sessionId, session: shown, renders, bestId: best, queue, render: renderData, actions, saveDraft: setSaving }
  const Mode = MODE_VIEWS[mode]
  const savable = drafts.filter((draft) => !draft.saved).at(-1) ?? drafts.at(-1)

  return <div className="relative flex h-full min-h-0 flex-col overflow-hidden bg-background">
    <SessionHeader session={shown} running={running} count={Number(count) || 1} onCount={(next) => setCount(String(next))} lockSeeds={seedLock === '1'} onLockSeeds={(on) => setSeedLock(on ? '1' : '')}
      canSave={Boolean(savable)} actions={actions}
      onSetup={() => setConfigOpen(true)} onSave={() => savable && setSaving(savable.id)} onRun={runNow} onStop={() => void actions.guard(() => cancelForgeWork({ data: { sessionId } })).then(() => queryClient.invalidateQueries({ queryKey: ['forge-session', sessionId] }))} />
    <ErrorLine variant="banner" message={actions.notice} onClear={actions.dismiss} className="mx-3 my-1.5 shrink-0" />
    <div className="@container/forge relative flex min-h-0 flex-1">
      <Shelf rack={rack} onAdd={addLora} />
      <main className="flex min-w-0 flex-1 flex-col">
        <div className="max-h-[45%] shrink-0 overflow-y-auto p-2">
          <Rack rack={rack} shelf={shelf.data ?? EMPTY} selected={strip} max={policies.studio.rackMax} onChange={setRack} onAdd={addLora} onSelect={setStrip} onTrigger={addTrigger} />
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto border-t border-border"><Mode {...modeProps} /></div>
      </main>
      <Renders sessionId={sessionId} renders={renders} bestId={best} queue={queue} selected={selected} onSelect={select} onDelete={setDoomed} />
    </div>
    <ForgeConfigDialog sessionId={sessionId} open={configOpen} onOpenChange={setConfigOpen} />
    <SaveDialog sessionId={sessionId} session={shown} draftId={saving} renders={renders} onClose={() => setSaving(null)} />
    <ConfirmDialog open={doomed !== null} onOpenChange={(open) => { if (!open) setDoomed(null) }} title="Delete this render?" destructive confirmLabel="Delete"
      description="Its picture, masks and trace are removed. Signatures made from it stay."
      onConfirm={async () => {
        const id = doomed!
        await deleteForgeRenders({ data: { sessionId, renderIds: [id] } })
        if (id === selected) await actions.patch({ selected: null })
        await queryClient.invalidateQueries({ queryKey: ['forge-session', sessionId] })
        setDoomed(null)
      }} />
    <PresenceLayer adapter={FORGE_BIT} stage={staged.stage} entries={entries} enabled={bit.on} turnRunning={turnRunning} task={live.task?.kind === 'explore'} speed={bit.speed} onStopAgent={stopAgent} />
  </div>
}
