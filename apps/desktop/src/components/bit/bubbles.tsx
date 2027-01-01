import { type CSSProperties, useCallback, useEffect, useRef, useState } from 'react'
import type { BubblePlace } from './place'

export type Bubble = { id: number; text: string }

/** Bit's speech bubbles: `say` adds a line that fades after `lifeMs` (shorter when `fast`), the newest `max` stack. */
export function useBubbles(max = 4) {
  const [items, setItems] = useState<Bubble[]>([])
  const next = useRef(0)
  const timers = useRef(new Set<ReturnType<typeof setTimeout>>())
  useEffect(() => () => { for (const timer of timers.current) clearTimeout(timer) }, [])
  const say = useCallback((text: string, lifeMs = 3200) => {
    const id = next.current++
    setItems((current) => [...current.slice(-(max - 1)), { id, text }])
    const timer = setTimeout(() => { timers.current.delete(timer); setItems((current) => current.filter((item) => item.id !== id)) }, lifeMs)
    timers.current.add(timer)
    return id
  }, [max])
  const clear = useCallback(() => setItems([]), [])
  return { items, say, clear }
}

/** The bubbles beside Bit (`place.ts` `bubbleFor`): above him, older lines over newer ones, or below him, newer ones nearest; they
 * open toward the side away from what he acts on. In his dock they hang under its toolbar along its edge, the last two only. They
 * never take a click. */
export function BubbleStack({ items, place, lifeMs = 3200 }: { items: Bubble[]; place: BubblePlace; lifeMs?: number }) {
  if (!items.length) return null
  const shown = place.dock ? items.slice(-2) : items
  const side = place.toward === 'left' ? 'right' : 'left'
  const style: CSSProperties = { alignItems: place.toward === 'left' ? 'flex-end' : 'flex-start', flexDirection: place.below ? 'column-reverse' : 'column' }
  if (place.dock) Object.assign(style, { [place.below ? 'top' : 'bottom']: place.dock.edge, [side]: place.dock.inset })
  else Object.assign(style, place.below ? { top: '100%', marginTop: 4 } : { bottom: '100%', marginBottom: 4 }, { [side]: '70%' })
  return <div className="pointer-events-none absolute flex w-max max-w-56 gap-1" style={style}>
    {shown.map((item) => <p key={item.id} className="bit-bubble rounded-lg border border-border bg-background px-2 py-1 text-small shadow-sm" style={{ ['--bit-life' as string]: `${lifeMs}ms` }}>{item.text}</p>)}
  </div>
}
