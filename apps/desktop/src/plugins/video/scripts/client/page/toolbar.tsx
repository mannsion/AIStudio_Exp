import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { useQueryClient } from '@tanstack/react-query'
import { ChevronDown, Clapperboard, Clock, Hand, LoaderCircle, SlidersHorizontal, Square } from 'lucide-react'
import { cancelScriptsWork } from '../api'
import { memo, useCallback, useMemo, useState } from 'react'
import { useAgentBusy } from '~/components/agent-chat/agent-panel'
import { openAiQueue } from '~/components/ai-queue'
import { Button } from '~/components/ui/button'
import { Tip } from '~/components/ui/tooltip'
import { agentConversationQuery, sendAgentMessage, stopAgentSession } from '~/lib/agents/api'
import { plural } from '~/lib/format'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { SCRIPTS_AGENT } from '../../contracts/targets'
import type { Drive } from '../../contracts/types'
import { notify } from '../kit/notices'
import { useJobs, useScripts, useSelectedShot } from '../state/hooks'
import { SettingsDialog } from './settings-dialog'

/*
 * The right end of the Scripts toolbar, in the order the user reaches for it: Make it (Bit drives the whole script, a scene or a
 * shot), the work chip (what is being made, with its real percent; it opens the AI queue) and Settings. Words follow the shell's
 * width (`@container/shell`): the work in words from 1320 px and the Settings label from 1200 px; narrower keeps the icons and
 * numbers, and the tooltip says it all.
 */

type MakeScope = 'script' | 'scene' | 'shot'

const ITEM = 'flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-highlighted:bg-accent data-disabled:pointer-events-none data-disabled:opacity-45'

/** Stops Bit's turn when one runs, then clears the drive (the user takes the wheel back). */
export function useTakeWheel(): [() => Promise<void>, boolean] {
  const { sessionId, actions } = useScripts()
  const queryClient = useQueryClient()
  const busy = useAgentBusy(SCRIPTS_AGENT, sessionId)
  const [sending, setSending] = useState(false)
  const takeWheel = useCallback(async () => {
    setSending(true)
    try {
      if (busy) {
        const conversation = await queryClient.fetchQuery(agentConversationQuery(SCRIPTS_AGENT, sessionId))
        if (conversation) await stopAgentSession({ data: { sessionId: conversation.sessionId } })
      }
      await actions.change({ type: 'drive.clear' })
    } catch (cause) {
      notify('Could not take the wheel', cause instanceof Error ? cause.message : String(cause))
    } finally {
      setSending(false)
    }
  }, [actions, busy, queryClient, sessionId])
  return [takeWheel, sending]
}

/** Make it: hands Bit the whole script, the selected shot's scene or the selected shot. The request goes to his dock, which opens. */
const MakeIt = memo(function MakeIt() {
  const { sessionId, view, session, derived, actions } = useScripts()
  const host = usePluginHost()
  const busy = useAgentBusy(SCRIPTS_AGENT, sessionId)
  const [selected] = useSelectedShot()
  const [takeWheel, sending] = useTakeWheel()
  const current = selected ? derived.get(selected) : undefined
  const drive = session?.drive ?? null

  const make = useCallback((scope: MakeScope) => {
    if (!session) return
    const sceneNumber = current?.sceneNumber
    const what = scope === 'script' ? 'the whole script'
      : scope === 'scene' && current ? `scene ${sceneNumber}, "${current.scene.title}"`
      : current ? `shot ${current.number} (${current.shot.name?.trim() || 'unnamed'}) of scene ${sceneNumber}` : 'the whole script'
    const goal = `Make ${what} as takes, all the way through by yourself.`
    const scenes = scope === 'script' || !current ? null : [current.scene.id]
    const shots = scope === 'shot' && current ? [current.shot.id] : null
    const drive: Omit<Drive, 'startedAt' | 'halted'> = { goal, until: 'takes', scenes, shots }
    host.docks.open('right')
    // the page sets the drive itself, so its rules hold from Bit's first call
    actions.change({ type: 'drive.start', drive })
      .then(() => sendAgentMessage({ data: { profileId: SCRIPTS_AGENT, subjectId: sessionId, message: `Drive: ${goal}` } }))
      .then(() => notify('Bit is on it', what))
      .catch((cause) => notify('Could not send Bit the request', cause instanceof Error ? cause.message : String(cause)))
  }, [actions, current, host, session, sessionId])

  const halted = drive?.halted ?? null
  // what every take runs at, so a slow preset shows before a drive starts: the script's steps over the preset's
  const preset = session ? view?.presets?.find((one) => one.id === session.settings.preset) : undefined
  const steps = session?.settings.video?.steps ?? preset?.steps ?? null
  const renderAt = session ? `Takes render at ${preset?.label ?? session.settings.preset}${steps ? `, ${plural(steps, 'step')}` : ''}` : null
  const label = halted ? `Stopped: ${halted}` : drive ? `Bit is making: ${drive.goal}${drive.endless ? ' (keeps going until you stop it)' : ''}` : 'Make it: Bit makes the script'
  return <DropdownMenu.Root modal={false}>
    <DropdownMenu.Trigger asChild>
      <Button variant="default" size="sm" aria-label={label} title={label} disabled={sending} className="mr-1 gap-1.5" data-scripts="make-it">
        <Clapperboard className="size-3.5" />
        <span>Make it</span>
        {drive ? <span aria-hidden className={cn('size-1.5 rounded-full', halted ? 'bg-destructive' : 'bg-primary-foreground', busy && !halted && 'animate-pulse')} /> : null}
        <ChevronDown className="size-3 opacity-70" />
      </Button>
    </DropdownMenu.Trigger>
    <DropdownMenu.Portal>
      <DropdownMenu.Content align="end" sideOffset={6} collisionPadding={8} className="z-50 w-72 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg">
        <DropdownMenu.Label className="px-2 pt-1 pb-1.5 text-[11px] leading-snug text-muted-foreground">
          {halted
            ? <>Stopped: <span className="font-medium break-words text-destructive">{halted}</span></>
            : drive
            ? <>Bit is making <span className="font-medium break-words text-foreground">{drive.goal}</span>{drive.endless ? ', and keeps going scene after scene until you stop it.' : null}</>
            : 'Make it on the whole script keeps going scene after scene until you stop it. Take the wheel any time.'}
        </DropdownMenu.Label>
        {renderAt ? <DropdownMenu.Label className="px-2 pb-1.5 text-[11px] leading-snug text-muted-foreground" data-scripts="render-at">{renderAt} (Settings › Video).</DropdownMenu.Label> : null}
        {drive
          ? <DropdownMenu.Item onSelect={() => window.setTimeout(() => void takeWheel(), 0)} className={ITEM}><Hand className="size-3.5 shrink-0 text-muted-foreground" />Take the wheel</DropdownMenu.Item>
          : null}
        <DropdownMenu.Item disabled={Boolean(drive)} onSelect={() => make('script')} className={ITEM}>Write, draw and shoot the whole script</DropdownMenu.Item>
        <DropdownMenu.Item disabled={Boolean(drive) || !current} onSelect={() => make('scene')} className={ITEM}>
          <span className="truncate">{current ? `Shoot scene ${current.sceneNumber}: ${current.scene.title || 'Untitled scene'}` : 'Shoot a scene (select one of its shots first)'}</span>
        </DropdownMenu.Item>
        <DropdownMenu.Item disabled={Boolean(drive) || !current} onSelect={() => make('shot')} className={ITEM}>
          <span className="truncate">{current ? `Shoot shot ${current.number}: ${current.shot.name?.trim() || 'unnamed'}` : 'Shoot a shot (select it first)'}</span>
        </DropdownMenu.Item>
      </DropdownMenu.Content>
    </DropdownMenu.Portal>
  </DropdownMenu.Root>
})

/** The work being made (drawings, frames and takes), only while there is some: how many, and the overall percent. A click opens the AI queue. */
const WorkChip = memo(function WorkChip() {
  const { items } = useScripts()
  const jobs = useJobs()
  const policies = usePolicies()
  const open = useCallback(() => openAiQueue(policies), [policies])
  const work = useMemo(() => {
    const making = items.filter((item) => item.state === 'queued' || item.state === 'running')
    let done = 0
    let running = 0
    for (const item of making) {
      const job = jobs.find((one) => one.ownerId === item.id || one.outputId === item.id)
      if (job?.phase !== 'queued') running++
      done += job?.progress && job.progress.unit !== 'bytes' && job.progress.max > 0 ? Math.min(1, job.progress.value / job.progress.max) : 0
    }
    const takes = making.filter((item) => item.kind === 'take').length
    return { takes, drawings: making.length - takes, count: making.length, running, percent: making.length ? Math.round(done / making.length * 100) : 0 }
  }, [items, jobs])
  if (!work.count) return null
  const sentence = `Making ${[work.drawings ? plural(work.drawings, 'drawing') : '', work.takes ? plural(work.takes, 'take') : ''].filter(Boolean).join(' and ')}, ${work.percent}% done overall.`
  return <Tip label={<div><p>{sentence}</p><p className="text-muted-foreground">Click to open the AI queue.</p></div>} side="bottom">
    <button type="button" onClick={open} aria-label={`${sentence} Open the AI queue.`}
      className="mr-1 inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md bg-muted/50 px-2.5 text-[12px] whitespace-nowrap text-foreground/85 tabular-nums outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">
      {work.running ? <LoaderCircle className="size-3.5 animate-spin text-primary" /> : <Clock className="size-3.5 text-muted-foreground" />}
      <span>{work.count}<span className="hidden @min-[1320px]/shell:inline"> making</span></span>
      <span className="text-muted-foreground">{work.percent}%</span>
    </button>
  </Tip>
})

const SettingsButton = memo(function SettingsButton() {
  const [open, setOpen] = useState(false)
  const show = useCallback(() => setOpen(true), [])
  return <>
    <Button variant="ghost" size="sm" onClick={show} aria-label="Settings: drawing engine, LoRAs, preset, canvas" title="Settings: drawing engine, LoRAs, preset, canvas"
      className="gap-1.5 px-2 text-muted-foreground hover:text-foreground">
      <SlidersHorizontal className="size-4" /><span className="hidden @min-[1200px]/shell:inline">Settings</span>
    </Button>
    <SettingsDialog open={open} onOpenChange={setOpen} />
  </>
})

/**
 * Stop all, always on the toolbar: red while anything works (Bit's turn, a drive, work queued or running), muted with "Nothing is
 * running" otherwise. It stops everything of this script (the drive first, Bit's turn and every request waiting, all its work) and
 * then every running drawing and take of the workspace, as it says.
 */
const StopAll = memo(function StopAll() {
  const { sessionId, session, items, actions } = useScripts()
  const busy = useAgentBusy(SCRIPTS_AGENT, sessionId)
  const [stopping, setStopping] = useState(false)
  const working = busy || Boolean(session?.drive && !session.drive.halted) || items.some((item) => item.state === 'queued' || item.state === 'running')
  const stop = useCallback(async () => {
    setStopping(true)
    try {
      await actions.stopAll()
      const { cancelled } = await cancelScriptsWork()
      if (cancelled) notify('Stopped the rest of the workspace', `${cancelled} running or queued`)
    } catch (cause) {
      notify('Could not stop', cause instanceof Error ? cause.message : String(cause))
    } finally {
      setStopping(false)
    }
  }, [actions])
  const label = working ? 'Stop all: Bit, the drive and every drawing and take' : 'Nothing is running'
  return <Button variant={working ? 'destructive' : 'ghost'} size="sm" onClick={() => void stop()} disabled={stopping || !working} aria-label={label} title={label}
    className={cn('mr-1 gap-1.5', !working && 'text-muted-foreground')} data-scripts="stop-all">
    <Square className="size-3.5" /><span>Stop all</span>
  </Button>
})

export const ScriptsToolbar = memo(function ScriptsToolbar() {
  return <>
    <StopAll />
    <WorkChip />
    <MakeIt />
    <SettingsButton />
  </>
})
