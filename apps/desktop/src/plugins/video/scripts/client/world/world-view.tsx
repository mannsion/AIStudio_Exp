import { Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Tabs } from '~/components/ui/tabs'
import type { Entity, EntityKind } from '../../contracts/types'
import { useRemembered, useScripts, useWorldFocus } from '../state/hooks'
import { EntityCard } from './entity-card'
import { EntityList } from './entity-list'

const KINDS: { id: EntityKind; label: string; word: string }[] = [
  { id: 'character', label: 'Characters', word: 'character' },
  { id: 'outfit', label: 'Outfits', word: 'outfit' },
  { id: 'object', label: 'Objects', word: 'object' },
  { id: 'place', label: 'Places', word: 'place' },
]
const NO_SEARCH = ''

/** The first free "New character", "New character 2"… among every entity's name (names are unique across kinds). */
function freshName(entities: readonly Entity[], word: string): string {
  const taken = new Set(entities.map((entity) => entity.name.toLowerCase()))
  const base = `New ${word}`
  let name = base
  for (let n = 2; taken.has(name.toLowerCase()); n++) name = `${base} ${n}`
  return name
}

/**
 * The World: characters, outfits, objects and places, each with its card, appearances and drawings. Tabs by kind with a
 * search, the entries on the left and the chosen one on the right. The tab and the entry are the page's world focus, so the
 * Outline and the chips open it here.
 */
export function WorldView() {
  const { session, index, staleDrawing, actions } = useScripts()
  const [focus, setFocus] = useWorldFocus()
  const [search, setSearch] = useRemembered<string>('world.search', NO_SEARCH)
  // a new entry waits here until the session shows it; then it is selected and its name opens for typing
  const [created, setCreated] = useState<string | null>(null)
  const detail = useRef<HTMLDivElement>(null)

  const entities = session?.entities ?? []
  const kind = KINDS.some((entry) => entry.id === focus.kind) ? focus.kind : 'character'
  const itemsById = index.byId
  // entities with a drawing that no longer matches the World (each drawing's answer is remembered until what it reads changes)
  const stale = useMemo(() => {
    const result = new Set<string>()
    if (!session) return result
    for (const entity of session.entities) {
      const out = (entity.appearances ?? []).some((appearance) => (appearance.drawings ?? []).some((drawing) => {
        const item = drawing.item ? itemsById.get(drawing.item) : undefined
        return item ? staleDrawing(item) !== null : false
      }))
      if (out) result.add(entity.id)
    }
    return result
  }, [session, itemsById, staleDrawing])
  const counts = useMemo(() => {
    const result: Record<EntityKind, number> = { character: 0, outfit: 0, object: 0, place: 0 }
    for (const entity of entities) result[entity.kind]++
    return result
  }, [entities])
  const sceneCounts = useMemo(() => {
    const result = new Map<string, number>()
    for (const scene of session?.scenes ?? []) {
      const named = new Set([...scene.present ?? [], ...(scene.place ? [scene.place] : [])])
      for (const id of named) result.set(id, (result.get(id) ?? 0) + 1)
    }
    return result
  }, [session?.scenes])

  const words = search.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const listed = useMemo(
    () => entities.filter((entity) => entity.kind === kind && words.every((word) => `${entity.name} ${entity.card}`.toLowerCase().includes(word))),
    [entities, kind, search],
  )
  const chosen = entities.find((entity) => entity.id === focus.entity && entity.kind === kind) ?? listed[0] ?? null

  useEffect(() => {
    if (!created) return
    const entity = entities.find((candidate) => candidate.name.toLowerCase() === created.toLowerCase())
    if (!entity) return
    setCreated(null)
    setSearch(NO_SEARCH)
    setFocus({ kind: entity.kind, entity: entity.id })
    // the name is shown after this render: open it with F2, the way a keyboard user would
    window.setTimeout(() => {
      const name = detail.current?.querySelector<HTMLElement>('[data-entity-name] [role="button"]')
      name?.focus()
      name?.dispatchEvent(new KeyboardEvent('keydown', { key: 'F2', bubbles: true }))
    }, 0)
  }, [created, entities])

  if (!session) return null
  const add = (addKind: EntityKind) => {
    const name = freshName(entities, KINDS.find((entry) => entry.id === addKind)?.word ?? 'entry')
    setCreated(name)
    setFocus({ kind: addKind, entity: null })
    void actions.change({ type: 'entity.add', entity: { kind: addKind, name } })
  }

  if (!entities.length) {
    return <div className="flex h-full items-center justify-center p-6">
      <EmptyState title="The World is empty" action={<Button size="sm" onClick={() => add('character')}>New character</Button>}>
        Ask Bit to write the script, or add a character.
      </EmptyState>
    </div>
  }

  return <div className="@container flex h-full min-h-0 flex-col">
    <div className="flex shrink-0 flex-wrap items-center gap-3 border-b border-border/60 px-4 py-2">
      <Tabs variant="segmented" ariaLabel="World" value={kind} onChange={(id) => setFocus({ kind: id, entity: null })}
        items={KINDS.map((entry) => ({ id: entry.id, label: entry.label, badge: counts[entry.id] }))} />
      <label className="relative ml-auto w-full @md:w-64">
        <Search className="pointer-events-none absolute left-2 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
        <input aria-label="Search the World" placeholder="Search names and cards" value={search} onChange={(event) => setSearch(event.target.value)}
          className="h-7 w-full rounded-md border border-input bg-background pl-7 pr-2 text-small outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30 dark:bg-black/25" />
      </label>
    </div>
    <div className="flex min-h-0 flex-1 flex-col @3xl:flex-row">
      <div className="flex max-h-56 shrink-0 flex-col border-b border-border/60 p-3 @3xl:max-h-none @3xl:w-64 @3xl:border-b-0 @3xl:border-r">
        <EntityList kind={kind} entities={listed} sceneCounts={sceneCounts} items={itemsById} selected={chosen?.id ?? null} stale={stale}
          onSelect={(id) => setFocus({ kind, entity: id })} onAdd={() => add(kind)} />
      </div>
      <div ref={detail} className="@container min-h-0 min-w-0 flex-1 overflow-y-auto p-4">
        {chosen
          ? <EntityCard key={chosen.id} entity={chosen} />
          : <p className="text-small text-muted-foreground">{listed.length || !words.length ? 'Choose an entry, or add one.' : 'Nothing matches the search.'}</p>}
      </div>
    </div>
  </div>
}
