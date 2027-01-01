import { Plus, Sparkles, Trash2, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { ActionMenu } from '~/components/ui/action-menu'
import { Button } from '~/components/ui/button'
import { Combobox } from '~/components/ui/combobox'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { InlineName } from '~/components/ui/inline-name'
import type { Appearance, DrawingView, Entity, ScriptsSession } from '../../contracts/types'
import { KIND_VIEWS } from '../../contracts/types'
import { useRemembered, useScripts } from '../state/hooks'
import { DrawingTile } from './drawing-tile'
import { GrowText } from './grow-text'

const VIEW_LABEL: Record<DrawingView, string> = {
  front: 'Front', 'three-quarter': 'Three-quarter', side: 'Side', back: 'Back', face: 'Face', detail: 'Detail', wide: 'Wide', close: 'Close',
}
const NO_SIDES: string[] = []

type Row = { key: string; view: DrawingView; side: string | null; label: string }

/** The rows of an entity: its kind's views; a place's wide plates per camera side and its close plates per zone. */
function rowsOf(entity: Entity, sides: readonly string[]): Row[] {
  if (entity.kind !== 'place') return (KIND_VIEWS[entity.kind] ?? []).map((view) => ({ key: view, view, side: null, label: VIEW_LABEL[view] }))
  const drawn = entity.appearances.flatMap((appearance) => appearance.drawings.filter((drawing) => drawing.view === 'wide' && drawing.side).map((drawing) => drawing.side as string))
  const all = [...new Set([...drawn, ...sides])]
  return [
    { key: 'wide', view: 'wide', side: null, label: 'Wide' },
    ...all.map((side): Row => ({ key: `wide:${side}`, view: 'wide', side, label: `Wide, ${side}` })),
    { key: 'close', view: 'close', side: null, label: 'Close' },
    ...(entity.zones ?? []).map((zone): Row => ({ key: `close:${zone.id}`, view: 'close', side: zone.id, label: `Close, ${zone.name}` })),
  ]
}

/** Adds scenes to an appearance one at a time from a list of titles; the chosen ones show as chips that remove themselves. */
function ScenePicker({ session, selected, onChange, label }: { session: ScriptsSession; selected: string[]; onChange: (scenes: string[]) => void; label: string }) {
  const titles = useMemo(() => new Map(session.scenes.map((scene) => [scene.id, scene.title || 'Untitled scene'])), [session.scenes])
  const options = session.scenes.filter((scene) => !selected.includes(scene.id)).map((scene) => ({ value: scene.id, label: titles.get(scene.id) as string }))
  return <div className="space-y-1">
    <Combobox value="" onChange={(id) => { if (id) onChange([...selected, id]) }} options={options} placeholder={selected.length ? 'Add a scene…' : 'Every other scene'}
      searchPlaceholder="Find a scene…" emptyText="No more scenes" aria-label={`${label}: scenes it holds for`} className="h-7 w-full text-small" />
    {selected.length
      ? <ul className="flex flex-wrap gap-1">{selected.map((id) => <li key={id}>
          <button type="button" aria-label={`Remove ${titles.get(id) ?? 'scene'} from ${label}`} onClick={() => onChange(selected.filter((other) => other !== id))}
            className="inline-flex max-w-full items-center gap-1 rounded bg-muted px-1.5 py-0.5 text-[11px] hover:bg-accent">
            <span className="truncate">{titles.get(id) ?? 'A removed scene'}</span><X className="size-3 shrink-0" />
          </button>
        </li>)}</ul>
      : null}
  </div>
}

function AppearanceHead({ entity, appearance, session }: { entity: Entity; appearance: Appearance; session: ScriptsSession }) {
  const { actions } = useScripts()
  const [removing, setRemoving] = useState(false)
  const update = (patch: Partial<Pick<Appearance, 'label' | 'description' | 'tags' | 'scenes'>>) =>
    actions.change({ type: 'appearance.update', entity: entity.id, id: appearance.id, patch })
  return <div className="space-y-1.5">
    <div className="flex items-center gap-1">
      <InlineName value={appearance.label} ariaLabel={`Appearance name of ${entity.name}`} className="flex-1 text-ui font-medium"
        validate={(name) => entity.appearances.some((other) => other.id !== appearance.id && other.label.toLowerCase() === name.toLowerCase()) ? 'Another appearance has this name.' : null}
        onRename={(label) => update({ label })} />
      <ActionMenu label={`${appearance.label} menu`} items={[{ label: 'Remove appearance', icon: Trash2, destructive: true, disabled: entity.appearances.length < 2, onSelect: () => void actions.change({ type: 'appearance.remove', entity: entity.id, id: appearance.id }) }]} />
    </div>
    <Button size="sm" variant="outline" onClick={() => void actions.drawSheet({ entity: entity.id, appearance: appearance.id })}
      aria-label={`Draw every view of ${entity.name} (${appearance.label})`}><Sparkles className="size-3.5" />Draw all views</Button>
    <GrowText value={appearance.description} ariaLabel={`Description of ${appearance.label}`} placeholder={entity.kind === 'place' ? 'Light, dressing' : entity.kind === 'object' ? 'State, contents' : entity.kind === 'outfit' ? 'Cut, fabric, colour, fit' : 'Hair, condition'}
      className="text-small" onCommit={(description) => void update({ description })} />
    <GrowText value={appearance.tags ?? ''} ariaLabel={`Tags of ${appearance.label}`} placeholder="Tags: long hair, red dress, …" minRows={1}
      className="text-small" onCommit={(tags) => void update({ tags })} />
    <p className="text-[11px] text-muted-foreground">Danbooru tags for tag-prompted engines (Illustrious, NoobAI, Pony): 1girl, long hair, …</p>
    <ScenePicker session={session} selected={appearance.scenes ?? NO_SIDES} label={appearance.label} onChange={(scenes) => void update({ scenes })} />
    <ConfirmDialog open={removing} onOpenChange={setRemoving} title={`Remove ${appearance.label}?`} destructive confirmLabel="Remove"
      description="Its drawings go with it, and scenes that use it fall back to the first appearance." onConfirm={() => actions.change({ type: 'appearance.remove', entity: entity.id, id: appearance.id })} />
  </div>
}

/** A place's camera sides are free text labels the user adds; they are kept with the page so an empty row survives a reload. */
function AddSide({ onAdd }: { onAdd: (side: string) => void }) {
  const [adding, setAdding] = useState(false)
  const [text, setText] = useState('')
  const done = () => { const side = text.trim(); if (side) onAdd(side); setText(''); setAdding(false) }
  if (!adding) return <Button size="sm" variant="outline" onClick={() => setAdding(true)}><Plus className="size-3.5" />Camera side</Button>
  return <input autoFocus aria-label="Name of the camera side" placeholder="Camera side, e.g. from the door" value={text} onChange={(event) => setText(event.target.value)} onBlur={done}
    onKeyDown={(event) => { if (event.key === 'Enter') done(); else if (event.key === 'Escape') { setText(''); setAdding(false) } }}
    className="h-7 w-56 rounded-md border border-input bg-background px-2 text-small outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30" />
}

/** The appearances of an entity as columns and its views as rows; every cell is a drawing tile. */
export function AppearanceGrid({ entity }: { entity: Entity }) {
  const { session, actions } = useScripts()
  const [sides, setSides] = useRemembered<string[]>(`world.sides.${entity.id}`, NO_SIDES)
  const rows = useMemo(() => rowsOf(entity, sides), [entity, sides])
  if (!session) return null

  const addAppearance = () => {
    let n = entity.appearances.length + 1
    while (entity.appearances.some((appearance) => appearance.label.toLowerCase() === `appearance ${n}`)) n++
    return actions.change({ type: 'appearance.add', entity: entity.id, appearance: { label: `Appearance ${n}` } })
  }
  const columns = `6rem repeat(${entity.appearances.length}, minmax(11rem, 15rem)) 7rem`

  return <section aria-label={`Appearances of ${entity.name}`} className="space-y-2">
    <h3 className="text-ui font-medium">Appearances</h3>
    <div className="overflow-x-auto pb-2">
      <div className="grid w-max gap-x-3 gap-y-3" style={{ gridTemplateColumns: columns }}>
        <div />
        {entity.appearances.map((appearance) => <AppearanceHead key={appearance.id} entity={entity} appearance={appearance} session={session} />)}
        <div><Button size="sm" variant="outline" onClick={() => void addAppearance()}><Plus className="size-3.5" />Appearance</Button></div>
        {rows.map((row) => <RowCells key={row.key} entity={entity} row={row} rows={rows} />)}
      </div>
    </div>
    {entity.kind === 'place' ? <AddSide onAdd={(side) => { if (!sides.includes(side)) setSides([...sides, side]) }} /> : null}
  </section>
}

function RowCells({ entity, row, rows }: { entity: Entity; row: Row; rows: readonly Row[] }) {
  const { index } = useScripts()
  const readyOf = (appearance: Appearance) => rows.flatMap((one) => {
    const id = appearance.drawings.find((candidate) => candidate.view === one.view && (candidate.side ?? null) === one.side)?.item
    return id && index.byId.get(id)?.state === 'ready' ? [id] : []
  })
  return <>
    <div className="pt-1 text-small text-muted-foreground">{row.label}</div>
    {entity.appearances.map((appearance) => {
      const drawing = appearance.drawings.find((candidate) => candidate.view === row.view && (candidate.side ?? null) === row.side) ?? null
      return <DrawingTile key={appearance.id} entity={entity} appearance={appearance} view={row.view} side={row.side} drawing={drawing} among={readyOf(appearance)} title={`${entity.name}${entity.appearances.length > 1 ? ` (${appearance.label})` : ''}, ${row.label.toLowerCase()}`} />
    })}
    <div />
  </>
}
