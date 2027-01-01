import { ArrowLeft, PanelRight, Play, Square, Upload } from 'lucide-react'
import { memo, useRef } from 'react'
import { InlineName } from '~/components/ui/inline-name'
import { PluginLink, usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import { STAGE_LABELS, type Character, type StageId } from '../../contracts/types'
import { badges, isBusy, runAllPlan } from '../../domain/view'
import { CHARACTERS_HOME } from '../paths'
import type { useCharacterActions } from './state'

export const ICON_BUTTON = 'grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 aria-pressed:bg-accent aria-pressed:text-foreground'
export const TEXT_BUTTON = 'inline-flex h-7 shrink-0 items-center gap-1 rounded-md px-2 text-small outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-45 aria-disabled:cursor-default aria-disabled:opacity-50 aria-disabled:hover:bg-transparent'

type Actions = ReturnType<typeof useCharacterActions>

/**
 * The studio's toolbar, one 36px row: back, the name (double-click to rename), the body plan and height, Run all (Stop while anything
 * works), Bring in a sculpt…, and the inspector's toggle.
 */
export const StudioToolbar = memo(function StudioToolbar({ character, actions, onRunAll }: { character: Character; actions: Actions; onRunAll: (from: StageId) => void }) {
  const host = usePluginHost()
  const rightOpen = usePluginHostSelector((state) => state.docks.right.open)
  const file = useRef<HTMLInputElement | null>(null)
  const working = isBusy(badges(character))
  const plan = runAllPlan(character)
  const runAll = () => {
    if (!plan.from) return
    onRunAll(plan.from)
  }
  return <header className="flex h-9 shrink-0 items-center gap-1 border-b border-border px-1">
    <PluginLink href={CHARACTERS_HOME} aria-label="All characters" title="All characters" className={ICON_BUTTON}><ArrowLeft className="size-4" /></PluginLink>
    <InlineName value={character.name} onRename={actions.rename} ariaLabel="Character name" className="px-1.5 text-ui font-semibold" />
    <span title="The body plan the character is grown on" className="ml-1 rounded bg-muted/60 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">Human</span>
    <span title="Standing height: the sculpt is scaled to it" className="px-1 text-small text-muted-foreground tabular-nums">{character.brief.heightCm} cm</span>
    <span aria-hidden className="mx-0.5 h-4 w-px shrink-0 bg-border" />
    {working
      ? <button type="button" onClick={() => void actions.cancel()} title="Stop everything this character is doing and waiting to do" className={cn(TEXT_BUTTON, 'text-destructive')}>
        <Square className="size-3.5" />Stop
      </button>
      : <button type="button" aria-disabled={!plan.from} onClick={runAll} className={cn(TEXT_BUTTON, plan.from && 'text-primary')}
        title={plan.from ? plan.from === 'rig' ? 'Run the rig: the one stage left' : `Run from ${STAGE_LABELS[plan.from].toLowerCase()} through the rig, one stage after another` : plan.reason ?? undefined}>
        <Play className="size-3.5" />Run all
      </button>}
    {!working && plan.reason && !plan.from ? <span className="truncate text-[10px] text-muted-foreground">{plan.reason}</span> : null}
    <button type="button" onClick={() => file.current?.click()} disabled={working} className={TEXT_BUTTON}
      title={working ? 'Wait until the work stops, or stop it' : 'Bring in a sculpt you already have (.glb): it becomes a new sculpt run, and the stages after it grow from it'}>
      <Upload className="size-3.5" />Bring in a sculpt…
    </button>
    <input ref={file} type="file" accept=".glb,model/gltf-binary" className="hidden" onChange={(event) => {
      const chosen = event.target.files?.[0]
      event.target.value = ''
      if (chosen) void actions.importSculpt(chosen)
    }} />
    <span className="min-w-0 flex-1" />
    <button type="button" aria-pressed={rightOpen} onClick={() => host.docks.toggle('right')} title={rightOpen ? 'Hide the inspector' : 'Show the inspector: runs, settings, numbers, checks and files'} className={ICON_BUTTON}>
      <PanelRight className="size-4" />
    </button>
  </header>
})
