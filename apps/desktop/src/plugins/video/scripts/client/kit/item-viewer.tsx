import { useQuery } from '@tanstack/react-query'
import { useCallback, useMemo, useSyncExternalStore } from 'react'
import { openPictureWindow, PictureViewer, pictureWindowSize } from '~/components/pictures/viewer'
import { LoadingLine } from '~/components/ui/empty-state'
import { dateTime } from '~/lib/format'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { usePolicies } from '~/lib/policies/context'
import type { AppPolicies } from '~/lib/policies/schema'
import type { ScriptsItem, ScriptsView } from '../../contracts/types'
import { removeScriptsItem } from '../api'
import { scriptsViewQuery } from '../queries'
import { useScripts } from '../state/hooks'
import { itemFileUrl, itemSideSrc, itemSrc } from './media'

const VIEWER = 'scripts-item-viewer'

/** What the item viewer shows: one item of a script and the items ← → step through. Module state, read by the floating window. */
type Target = { sessionId: string; itemId: string; among: string[] }

let current: Target | null = null
const listeners = new Set<() => void>()

function show(target: Target) {
  current = target
  listeners.forEach((listener) => listener())
}

const useTarget = (): Target | null => useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener) } }, () => current, () => null)

/** Opens an item (a drawing, frame, take or film) large in a floating window; the same window is reused, ← → stepping through `among`. */
export function openScriptsItem(host: PluginHost, policies: AppPolicies, sessionId: string, itemId: string, among: readonly string[] = [itemId]) {
  show({ sessionId, itemId, among: among.includes(itemId) ? [...among] : [itemId] })
  openPictureWindow(host, { id: VIEWER, title: 'Item', group: VIEWER, size: pictureWindowSize(policies, 'image'), content: <ScriptsItemViewer /> })
}

/** Opens an item of the open script in the viewer (inside the Scripts page). */
export function useOpenItem(): (itemId: string, among?: readonly string[]) => void {
  const host = usePluginHost()
  const policies = usePolicies()
  const { sessionId } = useScripts()
  return useCallback((itemId: string, among?: readonly string[]) => openScriptsItem(host, policies, sessionId, itemId, among), [host, policies, sessionId])
}

/** The window's content: reads the script's view itself (a window renders at the app shell, outside the page's contexts). */
export function ScriptsItemViewer() {
  const target = useTarget()
  return target ? <Loaded key={target.sessionId} target={target} /> : null
}

function Loaded({ target }: { target: Target }) {
  const query = useQuery(scriptsViewQuery(target.sessionId))
  const view = query.data
  if (!view) return query.isPending ? <LoadingLine what="the item" className="p-6" /> : <p className="p-6 text-ui text-muted-foreground">This script could not be read.</p>
  return <Viewer target={target} view={view} />
}

const text = (value: unknown): string => typeof value === 'string' ? value : ''

/** "Shot 3" for the shot an item is for: its place in story order (scenes in order, shots by scene). */
function shotNumber(view: ScriptsView, shotId: string | null): number {
  if (!shotId || !view.session) return 0
  let number = 0
  for (const scene of view.session.scenes) {
    for (const shot of view.session.shots) {
      if (shot.scene !== scene.id) continue
      number++
      if (shot.id === shotId) return number
    }
  }
  return 0
}

function subtitleOf(view: ScriptsView, item: ScriptsItem): string {
  const parts: string[] = [item.kind]
  const shot = shotNumber(view, item.for.shot)
  if (shot) parts.push(`shot ${shot}`)
  const recipe = item.recipe
  const engine = text(recipe?.engine) || text(recipe?.engineLabel)
  const model = text(recipe?.model)
  if (engine) parts.push(engine)
  if (model) parts.push(model.split('/').pop()!)
  parts.push(dateTime(item.createdAt))
  return parts.join(' · ')
}

function Viewer({ target, view }: { target: Target; view: ScriptsView }) {
  const { sessionId } = target
  const items = view.items
  const item = useMemo(() => items.find((entry) => entry.id === target.itemId) ?? null, [items, target.itemId])
  // the items that still exist, in the order they were opened among
  const among = useMemo(() => target.among.filter((id) => items.some((entry) => entry.id === id)), [target.among, items])
  const index = item ? among.indexOf(item.id) : -1
  const total = among.length
  const go = useCallback((to: number) => {
    const id = among[(to + total) % total]
    if (id) show({ ...target, itemId: id })
  }, [among, total, target])
  const steps = useMemo(() => total > 1 && index >= 0
    ? { previous: () => go(index - 1), next: () => go(index + 1), index, total }
    : undefined, [total, index, go])
  const remove = useCallback(() => {
    if (!item) return
    const next = total > 1 ? among[(index + 1) % total] : undefined
    if (next) show({ ...target, itemId: next, among: target.among.filter((id) => id !== item.id) })
    void removeScriptsItem({ data: { sessionId, itemId: item.id } })
  }, [item, total, among, index, target, sessionId])

  if (!item) return <p className="p-6 text-ui text-muted-foreground">This item is gone.</p>
  const video = item.media?.type === 'video'
  const audio = item.media?.type === 'audio'
  const ready = item.state === 'ready' && item.media !== null
  const stage = ready && video
    ? <div className="absolute inset-0 grid place-items-center bg-black">
      <video key={`${item.id}-${item.rev}`} controls autoPlay loop playsInline src={itemFileUrl(sessionId, item)} poster={itemSideSrc(sessionId, item, 'poster.jpg')} className="size-full object-contain" />
    </div>
    : ready && audio
      ? <div className="absolute inset-0 grid place-items-center bg-black"><audio key={`${item.id}-${item.rev}`} controls src={itemFileUrl(sessionId, item)} /></div>
      : !ready
        ? <div className="absolute inset-0 grid place-items-center p-6 text-center text-small text-white/70">{item.state === 'failed' ? item.error || 'This item failed.' : item.state === 'cancelled' ? 'Cancelled' : 'Being made…'}</div>
        : undefined
  return <PictureViewer src={itemSrc(sessionId, item) ?? itemFileUrl(sessionId, item)} metadata={null} title={item.label} subtitle={subtitleOf(view, item)} steps={steps}
    onDelete={remove} stage={stage} details={false} />
}
