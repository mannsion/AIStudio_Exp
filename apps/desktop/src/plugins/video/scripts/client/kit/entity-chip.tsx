import { Box, MapPin, Shirt, User } from 'lucide-react'
import { memo, type MouseEvent } from 'react'
import { cn } from '~/lib/utils'
import type { EntityKind } from '../../contracts/types'
import { scriptsTarget, SCRIPTS_ATTR } from '../../contracts/targets'
import { useScripts, useScriptsView, useWorldFocus } from '../state/hooks'

const ICON = { character: User, outfit: Shirt, object: Box, place: MapPin } as const

/** The colours of the kinds: characters blue, outfits rose, objects amber, places emerald. */
export const KIND_CHIP: Record<EntityKind, string> = {
  character: 'bg-blue-500/15 text-blue-700 hover:bg-blue-500/25 dark:text-blue-300',
  outfit: 'bg-rose-500/15 text-rose-700 hover:bg-rose-500/25 dark:text-rose-300',
  object: 'bg-amber-500/15 text-amber-700 hover:bg-amber-500/25 dark:text-amber-300',
  place: 'bg-emerald-500/15 text-emerald-700 hover:bg-emerald-500/25 dark:text-emerald-300',
}

/** The icon of a kind of World entity. */
export const KindIcon = memo(function KindIcon({ kind, className }: { kind: EntityKind; className?: string }) {
  const Icon = ICON[kind] ?? Box
  return <Icon aria-hidden className={cn('size-3.5 shrink-0', className)} />
})

/**
 * A World entity named in the script, as a small coloured pill (never braces). Clicking opens the World view on it, or does what
 * `onOpen` says. An entity that was removed shows as a quiet "removed" pill.
 */
export const EntityChip = memo(function EntityChip({ entityId, onOpen }: { entityId: string; onOpen?: (entityId: string) => void }) {
  const { session } = useScripts()
  const [, setView] = useScriptsView()
  const [, setWorld] = useWorldFocus()
  const entity = session?.entities.find((one) => one.id === entityId)
  if (!entity) return <span className="inline-flex h-5 items-center rounded-full bg-muted px-2 text-[11px] text-muted-foreground">removed</span>
  const open = (event: MouseEvent) => {
    event.stopPropagation()
    if (onOpen) return onOpen(entity.id)
    setWorld({ kind: entity.kind, entity: entity.id })
    setView('world')
  }
  return <button type="button" onClick={open} aria-label={`${entity.name}, ${entity.kind}. Open in the World`} {...{ [SCRIPTS_ATTR]: scriptsTarget.entity(entity.id) }}
    className={cn('inline-flex h-5 max-w-full items-center gap-1 rounded-full px-2 text-[11px] font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring/50', KIND_CHIP[entity.kind])}>
    <KindIcon kind={entity.kind} className="size-3" />
    <span className="truncate">{entity.name}</span>
  </button>
})
