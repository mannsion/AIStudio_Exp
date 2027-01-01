import * as Popover from '@radix-ui/react-popover'
import { useQuery } from '@tanstack/react-query'
import { CircleAlert, Clapperboard, Music, RefreshCw, Sparkles } from 'lucide-react'
import { memo, useCallback, useRef, useState } from 'react'
import { ActionChip } from '~/components/ui/badge'
import { NumberBox } from '~/components/ui/number-input'
import { plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import { H3_FPS, H3_SECONDS, h3Frames } from '~/lib/video/h3'
import { limitsWhy, secondsLabel, useVideoLimits } from '~/lib/video/h3-limits'
import { snapSeconds } from '../../domain/changes'
import { rowOf, useRowPlan, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { scratchVideoOptionsQuery } from '../api'
import { useWords, useWordsApi } from '../words/words-context'
import { R } from './targets'

const CHIP = 'inline-flex h-5 shrink-0 items-center gap-0.5 rounded-sm px-1 whitespace-nowrap outline-none hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring'
/** The frames between two lengths H3 renders (17k+5 frames at 24 fps). */
const GRID_FRAMES = 17
/** Wheel travel (px) for one step along the grid: one notch of a mouse wheel, a short swipe of a trackpad. */
const WHEEL_STEP = 50

const randomSeed = () => Math.floor(Math.random() * 2 ** 31)
/** A length as the server takes it: inside 4 s and the longest the video engine's card runs well (the server snaps it to the grid). */
const sendable = (seconds: number, max: number = H3_SECONDS.max) => Math.min(H3_SECONDS.max, max, Math.max(H3_SECONDS.min, seconds))
const lengthText = (seconds: number) => `${seconds.toFixed(1)} s`

/**
 * A value changed here shows at once and keeps showing until the stored one moves on from where it was (the save coming back),
 * or the save is refused. `hold` returns the release for a refusal.
 */
export function useHeld<T>(stored: T): [T, (value: T) => () => void] {
  const [held, setHeld] = useState<{ value: T; base: T } | null>(null)
  const shown = held && Object.is(held.base, stored) ? held.value : stored
  const hold = (value: T) => {
    const next = { value, base: stored }
    setHeld(next)
    return () => setHeld((current) => current === next ? null : current)
  }
  return [shown, hold]
}

/**
 * A length: a row's own (`row`, on the row's chips) or the one new rows start with (`string`, in the toolbar). A click types it,
 * the wheel steps it along H3's frame grid (saved once the wheel rests). Takes already made keep their own length.
 */
export function LengthChip({ seconds, save, target, scope = 'row' }: { seconds: number; save: (seconds: number) => Promise<boolean>; target?: string; scope?: 'row' | 'string' }) {
  const limits = useVideoLimits()
  const [shown, hold] = useHeld(seconds)
  const [typing, setTyping] = useState(false)
  const commit = (value: number) => {
    const next = snapSeconds(sendable(value, limits.maxSeconds), limits.maxFrames)
    if (next === seconds) return
    const release = hold(next)
    void save(sendable(next, limits.maxSeconds)).then((done) => { if (!done) release() })
  }
  const latest = useRef({ shown, hold, commit, limits })
  latest.current = { shown, hold, commit, limits }
  // React's wheel listeners are passive: this one keeps the rows from scrolling while it steps (a trackpad's small deltas add
  // up). It steps only once the pointer has really moved onto the chip, so rows scrolling past under a still pointer never change.
  const wheel = useCallback((element: HTMLButtonElement | null) => {
    if (!element) return
    let timer = 0
    let travel = 0
    let armed = false
    let stepped: number | null = null
    const settle = () => { window.clearTimeout(timer); const value = stepped; stepped = null; if (value !== null) latest.current.commit(value) }
    const onMove = (event: PointerEvent) => { if (event.movementX || event.movementY) armed = true }
    const onLeave = () => { armed = false; travel = 0 }
    const onWheel = (event: WheelEvent) => {
      if (!armed || !event.deltaY) return
      event.preventDefault()
      travel += event.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? event.deltaY : event.deltaY * WHEEL_STEP
      if (Math.abs(travel) < WHEEL_STEP) return
      const { limits: card } = latest.current
      const frames = h3Frames(stepped ?? latest.current.shown) + (travel < 0 ? GRID_FRAMES : -GRID_FRAMES)
      travel = 0
      stepped = snapSeconds(sendable(frames / H3_FPS, card.maxSeconds), card.maxFrames)
      latest.current.hold(stepped)
      window.clearTimeout(timer)
      timer = window.setTimeout(settle, 450)
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    element.addEventListener('pointermove', onMove)
    element.addEventListener('pointerleave', onLeave)
    return () => {
      element.removeEventListener('wheel', onWheel)
      element.removeEventListener('pointermove', onMove)
      element.removeEventListener('pointerleave', onLeave)
      settle()
    }
  }, [])
  if (typing) {
    return <NumberBox autoFocus value={Number(shown.toFixed(2))} min={H3_SECONDS.min} max={Number(limits.maxSeconds.toFixed(2))} step={0.1} ariaLabel={scope === 'row' ? 'This row\'s length in seconds' : 'New rows\' length in seconds'}
      onCommit={commit} onDone={() => setTyping(false)} className="w-14" />
  }
  return <button ref={wheel} type="button" data-scratch={target} onClick={() => setTyping(true)}
    title={`${scope === 'row' ? `This row runs ${lengthText(shown)}` : `New rows start at ${lengthText(shown)}`}: ${h3Frames(shown)} frames at ${H3_FPS} fps. Click to type a length (${H3_SECONDS.min}–${secondsLabel(limits.maxSeconds)}: ${limitsWhy(limits)}), or use the wheel to step along H3's frame grid. ${scope === 'row' ? 'A row runs as long as what happens in it; its cuts move with a change' : 'Rows that ran the old length move with it (their cuts too); rows with a length of their own keep it'}; takes already made keep their length.`}
    className={cn(CHIP, 'tabular-nums')}>{scope === 'string' ? `new rows ${lengthText(shown)}` : lengthText(shown)}</button>
}

/** The row's seed: ⟳ a new one every take (a click fixes the last take's), or a fixed one (a click types it, ⟳ frees it). */
function SeedChip({ rowId, seed }: { rowId: string; seed: number | null }) {
  const { setRow, read } = useScratchActions()
  const [shown, hold] = useHeld(seed)
  const [typing, setTyping] = useState(false)
  const save = (next: number | null) => {
    if (next === seed) return
    const release = hold(next)
    void setRow(rowId, { seed: next }).then((done) => { if (!done) release() })
  }
  if (typing) {
    return <NumberBox autoFocus allowEmpty integer value={shown} min={0} step={1} ariaLabel="Seed"
      onCommit={save} onDone={() => setTyping(false)} className="w-24" />
  }
  if (shown === null) {
    // fixing the seed keeps the newest take's, so the next take matches it
    const lock = () => save(read().rowTakes.get(rowId)?.[0]?.tuning.seed ?? randomSeed())
    return <ActionChip data-scratch={R.seed(rowId)} title="A new seed every take. Click to fix one (the newest take's)." onClick={lock}>seed <RefreshCw className="size-2.5" /></ActionChip>
  }
  return <span data-scratch={R.seed(rowId)} className="inline-flex shrink-0 items-center">
    <button type="button" title="The seed every take of this row starts from. Click to type another." onClick={() => setTyping(true)} className={cn(CHIP, 'tabular-nums')}>seed {shown}</button>
    <button type="button" aria-label="A new seed every take" title="A new seed every take" onClick={() => save(null)} className={cn(CHIP, 'px-0.5')}><RefreshCw className="size-2.5" /></button>
  </span>
}

/** A later row: the row above's sound carries on into it, or MiniMax makes its sound anew. */
function CarryChip({ rowId, carry, above }: { rowId: string; carry: boolean; above: number }) {
  const { setRow } = useScratchActions()
  const [shown, hold] = useHeld(carry)
  const toggle = () => {
    const release = hold(!shown)
    void setRow(rowId, { carryAudio: !shown }).then((done) => { if (!done) release() })
  }
  return <ActionChip data-scratch={R.carry(rowId)} onClick={toggle} className={shown ? undefined : 'text-sky-600 dark:text-sky-400'}
    title={shown ? `Row ${above}'s sound carries on into this row (voices, room, music). Click: MiniMax makes new sound.` : `MiniMax makes this row's sound anew. Click: carry row ${above}'s sound on.`}>
    <Music className="size-2.5" />{shown ? `carries row ${above}` : 'new sound'}
  </ActionChip>
}

/**
 * A later row's New scene switch: on, the row continues nothing (no take of the row above, no carried sound), opens on its own
 * start picture (or its words) and joins the row above with a cut; off, it continues the row above.
 */
function SceneChip({ rowId, fresh, above }: { rowId: string; fresh: boolean; above: number }) {
  const { setRow } = useScratchActions()
  const [shown, hold] = useHeld(fresh)
  const toggle = () => {
    const release = hold(!shown)
    void setRow(rowId, { fresh: !shown }).then((done) => { if (!done) release() })
  }
  return <ActionChip data-scratch={R.scene(rowId)} onClick={toggle} className={shown ? 'text-violet-600 dark:text-violet-400' : undefined}
    title={shown
      ? `A new scene: this row opens on its own start picture (or its words) and cuts from row ${above}. Click: continue row ${above} instead.`
      : `Continues row ${above}'s last frames. Click: start a new scene here (its own start picture, a cut from row ${above}).`}>
    <Clapperboard className="size-2.5" />{shown ? 'new scene' : 'scene'}
  </ActionChip>
}

/** H3 takes at most this many style effects in one clip (the words' bounds, contracts/validation.ts). */
const EFFECTS_MAX = 8
const effectName = (name: string) => name.replace(/^minimaxh3_/, '').replaceAll('_', ' ')

/**
 * The row's effects: H3's built-in style embeddings (bullet time, spiral ascent, fire breath…) toggled on the row itself. The chip
 * names what is on; a click opens every effect as a switch.
 */
const EffectsChip = memo(function EffectsChip({ rowId }: { rowId: string }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const options = useQuery(scratchVideoOptionsQuery())
  const all = [...new Set([...options.data?.embeddings ?? [], ...words.embeddings])]
  const raw = words.raw !== null
  const on = words.embeddings
  const toggle = (name: string) => {
    update({ embeddings: on.includes(name) ? on.filter((item) => item !== name) : [...on, name] })
    flush()
  }
  const label = on.length ? `${effectName(on[0]!)}${on.length > 1 ? ` +${on.length - 1}` : ''}` : 'effects'
  return <Popover.Root>
    <Popover.Trigger asChild>
      <button type="button" data-scratch={R.field(rowId, 'embeddings')} title={on.length ? `Effects on this row: ${on.map(effectName).join(', ')}` : 'Add an H3 effect to this row: bullet time, spiral ascent, fire breath…'}
        className={cn(CHIP, on.length ? 'text-primary' : '')}><Sparkles className="size-2.5" />{label}</button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content side="bottom" align="start" sideOffset={4} collisionPadding={8}
        className="z-50 w-72 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg outline-none">
        {raw ? <p className="px-1 pb-1 text-[11px] text-muted-foreground">This row's prompt is written by hand: effects go in it as written.</p> : null}
        <div className="grid grid-cols-2 gap-0.5">
          {all.map((name) => {
            const active = on.includes(name)
            return <button key={name} type="button" aria-pressed={active} disabled={raw || (!active && on.length >= EFFECTS_MAX)} onClick={() => toggle(name)}
              className={cn('h-6 truncate rounded-sm px-1.5 text-left text-small capitalize outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-40', active ? 'bg-primary/15 font-medium text-primary hover:bg-primary/25' : 'hover:bg-muted')}>
              {effectName(name)}
            </button>
          })}
        </div>
        {all.length === 0 ? <p className="px-1 py-1 text-[11px] text-muted-foreground">No H3 effects are known to this setup.</p> : null}
        {on.length && !raw ? <button type="button" onClick={() => { update({ embeddings: [] }); flush() }} className="mt-1 h-6 w-full rounded-sm text-small text-muted-foreground hover:bg-muted hover:text-foreground">Clear effects</button> : null}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
})

/**
 * The line under a row's prompt, 20px of small clickable chips: the row's length, the seed, the effects, the sound a later row carries, the cuts,
 * the lines, a prompt written by hand, and a red ! with what keeps the row from rendering (an amber one with what may make it
 * worse); the cuts, lines, raw and ! open the row's Details.
 */
export const RowChips = memo(function RowChips({ rowId, index }: { rowId: string; index: number }) {
  const words = useWords()
  const plan = useRowPlan(rowId)
  const seed = useScratchSelect((data) => rowOf(data, rowId)?.seed ?? null)
  const carry = useScratchSelect((data) => rowOf(data, rowId)?.carryAudio ?? true)
  const fresh = useScratchSelect((data) => rowOf(data, rowId)?.fresh === true)
  const test = useScratchSelect((data) => data.session.kind === 'test')
  const seconds = useScratchSelect((data) => rowOf(data, rowId)?.seconds ?? H3_SECONDS.default)
  const { openDetails, setRow } = useScratchActions()
  const saveLength = useCallback((next: number) => setRow(rowId, { seconds: next }), [rowId, setRow])
  const show = () => openDetails(rowId, 'script')
  const cuts = words.shots.length - 1
  const lines = words.lines.length
  // the red mark is for what is wrong with the row; waiting for the row above shows in its picture box instead
  const problems = (plan?.problems ?? []).filter((text) => text !== plan?.waiting)
  const warnings = plan?.warnings ?? []
  return <div className="flex h-5 min-w-0 shrink-0 items-center gap-0.5 overflow-hidden text-[11px] text-muted-foreground">
    {test ? null : <LengthChip seconds={seconds} target={R.length(rowId)} save={saveLength} />}
    <SeedChip rowId={rowId} seed={seed} />
    <EffectsChip rowId={rowId} />
    {index > 0 && !test ? <SceneChip rowId={rowId} fresh={fresh} above={index} /> : null}
    {index > 0 && !fresh ? <CarryChip rowId={rowId} carry={carry} above={index} /> : null}
    {cuts > 0 ? <ActionChip data-bit-free="" title="The shots and their cuts (Details)" onClick={show}>+{plural(cuts, 'cut')}</ActionChip> : null}
    {lines > 0 ? <ActionChip data-bit-free="" title="The lines and who says them (Details)" onClick={show}>{plural(lines, 'line')}</ActionChip> : null}
    {words.raw !== null ? <ActionChip data-bit-free="" title="The prompt is written by hand: the fields are not sent (Details)" onClick={show} className="text-amber-600 dark:text-amber-400">raw</ActionChip> : null}
    {problems.length || warnings.length
      ? <ActionChip data-bit-free="" onClick={show} className={cn('min-w-0 shrink', problems.length ? 'text-destructive hover:text-destructive' : 'text-amber-600 hover:text-amber-600 dark:text-amber-400')}
        title={[problems.length ? 'This row cannot render yet:' : 'Worth a look:', ...[...problems, ...warnings].map((text) => `• ${text}`)].join('\n')}>
        <CircleAlert className="size-3 shrink-0" /><span className="min-w-0 truncate">{problems[0] ?? warnings[0]}{(problems.length || warnings.length) > 1 ? ` (+${(problems.length || warnings.length) - 1})` : ''}</span>
      </ActionChip>
      : null}
  </div>
})
