import { Plus } from 'lucide-react'
import { memo } from 'react'
import { Button } from '~/components/ui/button'
import { plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { Entity, EntityKind, ScriptsItem } from '../../contracts/types'
import { ItemThumb } from '../kit/item-thumb'
import { KindIcon } from '../kit/entity-chip'

/** The front (people, objects) or wide (places) drawing, else any drawing that has a picture: what stands for the entity. */
function avatarItem(entity: Entity, items: ReadonlyMap<string, ScriptsItem>): ScriptsItem | null {
  const main = entity.kind === 'place' ? 'wide' : 'front'
  const drawings = entity.appearances.flatMap((appearance) => appearance.drawings).filter((drawing) => drawing.item && items.get(drawing.item)?.state === 'ready')
  const pick = drawings.find((drawing) => drawing.view === main) ?? drawings[0]
  return pick?.item ? items.get(pick.item) ?? null : null
}

const NEW_LABEL: Record<EntityKind, string> = { character: 'New character', outfit: 'New outfit', object: 'New object', place: 'New place' }

const Row = memo(function Row({ entity, scenes, picture, selected, stale, onSelect }: { entity: Entity; scenes: number; picture: ScriptsItem | null; selected: boolean; stale: boolean; onSelect: (id: string) => void }) {
  return <li>
    <button type="button" aria-current={selected ? 'true' : undefined} onClick={() => onSelect(entity.id)}
      className={cn('flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left outline-none hover:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring/50', selected && 'bg-accent')}>
      <span className="relative size-9 shrink-0 overflow-hidden rounded bg-muted/60">
        {picture ? <ItemThumb item={picture} thumb className="absolute inset-0 size-full" /> : <span className="flex size-full items-center justify-center text-muted-foreground"><KindIcon kind={entity.kind} /></span>}
      </span>
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-1.5 text-ui">
          <span className="truncate">{entity.name}{entity.kind === 'character' && typeof entity.age === 'number' ? <span className="text-muted-foreground"> · {entity.age}</span> : null}</span>
          {stale ? <span role="img" aria-label="A drawing is out of date" title="A drawing is out of date" className="size-1.5 shrink-0 rounded-full bg-amber-500" /> : null}
        </span>
        <span className="block text-[11px] text-muted-foreground">{scenes ? `in ${plural(scenes, 'scene')}` : 'in no scene'}</span>
      </span>
    </button>
  </li>
})

/** The entities of one kind, with a picture, a name and how many scenes they are in; the last row adds a new one. */
export function EntityList({ kind, entities, sceneCounts, items, selected, stale, onSelect, onAdd }: {
  kind: EntityKind
  entities: readonly Entity[]
  sceneCounts: ReadonlyMap<string, number>
  items: ReadonlyMap<string, ScriptsItem>
  selected: string | null
  /** entities with an out-of-date drawing */
  stale?: ReadonlySet<string>
  onSelect: (id: string) => void
  onAdd: () => void
}) {
  return <div className="flex min-h-0 flex-col gap-2">
    <Button size="sm" variant="outline" onClick={onAdd}><Plus className="size-3.5" />{NEW_LABEL[kind]}</Button>
    {entities.length
      ? <ul aria-label="Entries" className="min-h-0 flex-1 space-y-0.5 overflow-y-auto">
          {entities.map((entity) => <Row key={entity.id} entity={entity} scenes={sceneCounts.get(entity.id) ?? 0} picture={avatarItem(entity, items)} selected={entity.id === selected} stale={stale?.has(entity.id) ?? false} onSelect={onSelect} />)}
        </ul>
      : <p className="px-1 text-small text-muted-foreground">Nothing here yet.</p>}
  </div>
}
