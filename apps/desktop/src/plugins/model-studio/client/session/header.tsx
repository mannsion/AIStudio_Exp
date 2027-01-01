import { ChevronDown, ChevronUp, Lock, LockOpen, Play, Save, SlidersHorizontal, Square } from 'lucide-react'
import { type ReactNode, useEffect, useState } from 'react'
import { BitDock, BitSwitch } from '~/components/bit'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import { useEngines } from '~/lib/catalog/context'
import type { ForgeMode, ForgeSession } from '~/plugins/model-studio/contracts/types'
import type { ForgeActions } from './actions'

const MODES: { id: ForgeMode; label: string; hint: string }[] = [
  { id: 'explore', label: 'Explore', hint: 'Leaderboard of rack trials' },
  { id: 'dissect', label: 'Dissect', hint: 'A render split into features' },
  { id: 'trace', label: 'Trace', hint: 'Which components pushed which feature' },
  { id: 'forge', label: 'Forge', hint: 'Drafts, previews and Save' },
  { id: 'hunt', label: 'Hunt', hint: 'A trait across many renders' },
]

/** Buttons joined into one control: one border, a line between them. */
function Group({ label, children }: { label: string; children: ReactNode }) {
  return <div role="group" aria-label={label} className="flex h-7 shrink-0 items-stretch overflow-hidden rounded-md border border-border bg-background [&>*+*]:border-l [&>*+*]:border-border">{children}</div>
}

const fileName = (value: string) => value.split(/[\\/]/).pop()!.replace(/\.(safetensors|gguf|ckpt)$/i, '')
/** The setup in a few words: the engine (LoRA Forge runs on Qwen-Image), model, steps, size. */
export const setupSummary = (setup: ForgeSession['setup'], engine: string) => [engine, setup.model ? fileName(setup.model) : 'default model', setup.steps ? `${setup.steps} steps` : 'default steps', setup.size ?? 'auto size'].join(' · ')

/**
 * The session's header, one row: its name, the concept (a button that opens its editor below), the setup chip (opens
 * /config), the seed lock, the mode switch, how many to render with Run or Stop, Save LoRA…, Bit's switch with his speed and the
 * spot he rests in between jobs.
 */
export function SessionHeader({ session, running, count, onCount, lockSeeds, onLockSeeds, canSave, actions, onSetup, onSave, onRun, onStop }: {
  session: ForgeSession
  running: boolean
  count: number; onCount: (count: number) => void
  lockSeeds: boolean; onLockSeeds: (lock: boolean) => void
  canSave: boolean
  actions: ForgeActions
  onSetup: () => void; onSave: () => void; onRun: () => void; onStop: () => void
}) {
  const [name, setName] = useState(session.name)
  const engine = useEngines().get('qwen-image')?.short ?? 'qwen-image'
  useEffect(() => { setName(session.name) }, [session.id, session.name])
  const [open, setOpen] = useState(false)
  const [prompt, setPrompt] = useState(session.concept.prompt)
  const [negative, setNegative] = useState(session.concept.negative)
  useEffect(() => { setPrompt(session.concept.prompt); setNegative(session.concept.negative) }, [session.concept.prompt, session.concept.negative])
  const changed = prompt !== session.concept.prompt || negative !== session.concept.negative
  return <header className="shrink-0 border-b border-border bg-card">
    <div className="flex min-h-11 flex-wrap items-center gap-x-2 gap-y-1.5 px-3 py-2">
      <Input value={name} aria-label="Session name" onChange={(event) => setName(event.target.value)} className="h-7 w-40 min-w-20 shrink font-medium"
        onBlur={() => { const next = name.trim(); if (next && next !== session.name) void actions.patch({ name: next }); else setName(session.name) }}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur() }} />
      <Tip label={open ? 'Close the concept editor' : 'Edit the concept'}>
        <button type="button" data-forge="concept" aria-expanded={open} onClick={() => setOpen(!open)}
          className="flex h-7 min-w-24 max-w-80 flex-1 items-center gap-1 rounded-md border border-border bg-background px-2 text-left text-small text-muted-foreground hover:bg-accent">
          <span className="min-w-0 flex-1 truncate">{session.concept.prompt || 'Describe the concept…'}</span>{open ? <ChevronUp className="size-3.5 shrink-0" /> : <ChevronDown className="size-3.5 shrink-0" />}
        </button>
      </Tip>
      <Tip label="Model, steps and size (/config)">
        <button type="button" data-forge="setup" onClick={onSetup} className="flex h-7 min-w-0 shrink items-center gap-1.5 rounded-md border border-border bg-background px-2 text-small hover:bg-accent">
          <SlidersHorizontal className="size-3.5 shrink-0 text-muted-foreground" /><span className="min-w-0 max-w-72 truncate">{setupSummary(session.setup, engine)}</span>
        </button>
      </Tip>
      <Group label="Seeds">
        <Tip label={lockSeeds ? 'Seeds locked: a run reuses the last run’s seeds, so only the rack differs' : 'Seeds free: every run uses new seeds'}>
          <button type="button" aria-pressed={lockSeeds} aria-label="Lock seeds" onClick={() => onLockSeeds(!lockSeeds)} className={cn('grid min-w-7 place-items-center text-muted-foreground hover:bg-accent hover:text-foreground', lockSeeds && 'bg-accent text-foreground')}>
            {lockSeeds ? <Lock className="size-3.5" /> : <LockOpen className="size-3.5" />}
          </button>
        </Tip>
      </Group>
      <Group label="Mode">
        {MODES.map((mode) => <Tip key={mode.id} label={mode.hint}>
          <button type="button" data-forge={`mode:${mode.id}`} aria-pressed={session.mode === mode.id} onClick={() => void actions.patch({ mode: mode.id })}
            className={cn('px-2 text-small text-muted-foreground hover:bg-accent hover:text-foreground', session.mode === mode.id && 'bg-accent font-medium text-foreground')}>{mode.label}</button>
        </Tip>)}
      </Group>
      <div className="ml-auto flex shrink-0 items-center gap-2">
        <Select aria-label="Renders per run" value={String(count)} onChange={(event) => onCount(Number(event.target.value))} containerClassName="w-16" className="h-7 pl-2 text-small">
          {[1, 2, 4, 8].map((n) => <option key={n} value={n}>×{n}</option>)}
        </Select>
        {running
          ? <Tip label="Stop the queued and running renders"><Button size="sm" variant="outline" onClick={onStop}><Square className="size-3.5" />Stop</Button></Tip>
          : <Tip label="Render the concept with the rack" keys="R"><Button size="sm" data-forge="run" onClick={onRun} disabled={!session.concept.prompt.trim()}><Play className="size-3.5" />Run</Button></Tip>}
        <Tip label={canSave ? 'Save a forged draft as a LoRA' : 'Forge a draft first'}><Button size="sm" variant="outline" data-forge="save" disabled={!canSave} onClick={onSave}><Save className="size-3.5" />Save LoRA…</Button></Tip>
        <BitSwitch />
        {/* the row keeps its height: the dock reaches into its padding */}
        <BitDock className="-my-1" />
      </div>
    </div>
    {open ? <div className="grid gap-2 border-t border-border px-3 py-2 md:grid-cols-[2fr_1fr_auto]">
      <Textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={3} aria-label="Concept prompt" placeholder="A knight in the rain at night…" />
      <Textarea value={negative} onChange={(event) => setNegative(event.target.value)} rows={3} aria-label="Negative prompt" placeholder="Negative (optional)" />
      <div className="flex items-end gap-2">
        <Button size="sm" disabled={!changed} onClick={() => void actions.patch({ concept: { prompt: prompt.trim(), negative: negative.trim() } })}>Save concept</Button>
        <Button size="sm" variant="ghost" onClick={() => { setPrompt(session.concept.prompt); setNegative(session.concept.negative); setOpen(false) }}>Close</Button>
      </div>
    </div> : null}
  </header>
}
