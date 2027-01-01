import { Bot } from 'lucide-react'
import { useEffect, useMemo, useRef } from 'react'
import { Select } from '~/components/ui/select'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import { remember, useRemembered } from '~/store/app-store'

const ON = 'bit.avatar.on'
const SPEED = 'bit.avatar.speed'
/** Where Model Studio kept the same choices before Bit had one switch everywhere: read as the fallback, cleared once set. */
const OLD_ON = 'studio.avatar.on'
const OLD_SPEED = 'studio.avatar.speed'
const SPEEDS = ['0.5', '1', '2', '4']
/** What a dock that comes after the presence layer tells it, so Bit moves in. */
export const DOCK_EVENT = 'bit-dock'
/** What the view asks Bit to say out loud (`detail`: `{ text, lifeMs }`): a bubble from wherever he is. */
export const SAY_EVENT = 'bit-say'

/**
 * Bit says `text` in a bubble, asked by the view itself (an Auto switch he cannot take, say), from any element inside the
 * view's root. Answers false when there is no element to send it from; when Bit is switched off nobody hears it, so the
 * caller shows the words its own way too.
 */
export function bitSay(from: Element | null | undefined, text: string, lifeMs = 4500): boolean {
  if (!from) return false
  from.dispatchEvent(new CustomEvent(SAY_EVENT, { bubbles: true, detail: { text, lifeMs } }))
  return true
}

export type BitSettings = { on: boolean; speed: number; setOn: (on: boolean) => void; setSpeed: (speed: number) => void }

/** Whether Bit is shown and how fast he moves: one remembered choice for every view Bit works in (on and 1× by default). */
export function useBitSettings(): BitSettings {
  const [oldOn] = useRemembered(OLD_ON, '1')
  const [oldSpeed] = useRemembered(OLD_SPEED, '1')
  const [on] = useRemembered(ON, oldOn)
  const [speed] = useRemembered(SPEED, oldSpeed)
  return useMemo<BitSettings>(() => ({
    on: on === '1',
    speed: Number(speed) || 1,
    setOn: (next) => { remember(ON, next ? '1' : '0'); remember(OLD_ON, '') },
    setSpeed: (next) => { remember(SPEED, String(next)); remember(OLD_SPEED, '') },
  }), [on, speed])
}

/** Bit's switch and his speed, for a view's toolbar: the same choice in every view Bit works in. Bit never stands on it. */
export function BitSwitch() {
  const { on, speed, setOn, setSpeed } = useBitSettings()
  return <div role="group" aria-label="Avatar" data-bit-keepout className="flex h-7 shrink-0 items-stretch overflow-hidden rounded-md border border-border bg-background [&>*+*]:border-l [&>*+*]:border-border">
    <Tip label={on ? 'Hide Bit' : 'Show Bit acting here'}>
      <button type="button" aria-pressed={on} aria-label="Avatar" onClick={() => setOn(!on)} className={cn('grid min-w-7 place-items-center text-muted-foreground hover:bg-accent hover:text-foreground', on && 'bg-accent text-foreground')}><Bot className="size-3.5" /></button>
    </Tip>
    {on ? <Tip label="Animation speed"><span className="flex"><Select aria-label="Animation speed" value={String(speed)} onChange={(event) => setSpeed(Number(event.target.value))} className="h-[1.625rem] rounded-none border-0 pr-5 pl-1.5 text-small shadow-none" containerClassName="w-auto">
      {SPEEDS.map((value) => <option key={value} value={value}>{value}×</option>)}</Select></span></Tip> : null}
  </div>
}

/**
 * Bit's home in a view's toolbar, right beside his switch: a small slot nothing else sits in. Whenever he waits (between acts,
 * while renders run, while the model thinks) he rests here, small; he leaves it only to act something out beside its target and
 * blasts back once he is done. The presence layer finds it in the view's root (`[data-bit-dock]`; without one he takes a quiet
 * corner) and lights its floor while he is home (`data-bit-home`). Nothing while he is switched off. `className` fits it into a
 * tight toolbar.
 */
export function BitDock({ className }: { className?: string }) {
  const { on } = useBitSettings()
  const slot = useRef<HTMLSpanElement>(null)
  // a dock that comes after the layer says so: Bit moves in
  useEffect(() => { if (on) slot.current?.dispatchEvent(new Event(DOCK_EVENT, { bubbles: true })) }, [on])
  if (!on) return null
  return <span ref={slot} data-bit-dock aria-hidden title="Bit waits here between jobs" className={cn('group relative block size-8 shrink-0', className)}>
    <span className="absolute inset-x-1.5 bottom-0.5 h-0.5 rounded-full bg-border transition-colors duration-300 group-data-[bit-home]:bg-primary/45 motion-reduce:transition-none" />
  </span>
}
