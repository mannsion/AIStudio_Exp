import { Brush, MessageSquareText, Mic, Pencil, Pin, PinOff, Plus, TriangleAlert, Upload, UsersRound, Wand2 } from 'lucide-react'
import { type FormEvent, memo, type ReactNode, useMemo, useRef, useState } from 'react'
import { PickDialog, type PickItem } from '~/components/pictures/pick-dialog'
import { Button } from '~/components/ui/button'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { Modal, ModalForm } from '~/components/ui/modal'
import type { ScriptsItem } from '../../contracts/types'
import { type DerivedInput, type DerivedShot, frameStale } from '../../domain/derive'
import { tryOr } from '../kit/guard'
import { ItemThumb } from '../kit/item-thumb'
import { CheckBadge } from '../pool/pool-view'
import { useOpenItem } from '../kit/item-viewer'
import { inputLabel } from '../kit/looks'
import { itemFileUrl } from '../kit/media'
import { useDerived, useItem, useScripts } from '../state/hooks'

/** Which pin a dialog is choosing for: a reference (by its place in the list), a new reference, or the first or last frame. */
type PinTarget = { role: 'first' | 'last' } | { role: 'reference'; index: number } | { role: 'add' }

/** An empty frame slot: the shot has no first or last frame yet, so it can be composed or pinned. */
const emptyFrame = (role: 'first' | 'last'): DerivedInput => ({
  role, item: null, side: null, label: role === 'first' ? 'First frame' : 'Last frame', source: 'none yet: H3 starts from the references', entity: null, appearance: null, view: null, pinned: false, problem: null,
})

const ROLE_TITLE: Record<DerivedInput['role'], string> = { reference: 'Reference', first: 'First frame', last: 'Last frame', voice: 'Voice' }

const BUTTON = 'h-6 px-2 text-[11px]'

type TileProps = {
  input: DerivedInput
  derived: DerivedShot
  /** why the drawing no longer matches the World, or null */
  outOfDate: string | null
  menu: ContextMenuItem[]
  onReplace: () => void
  onUnpin: () => void
  onRedraw: () => void
  onEdit: (item: ScriptsItem) => void
  onCompose: () => void
  onDescribe: () => void
  onUse: () => void
  /** opens the picture large, or null while there is nothing ready to open */
  onView: (() => void) | null
  /** the shot starts in a pose and has no first frame yet: Compose is the next step */
  emphasise: boolean
}

/** One derived input: its picture at a fixed shape, what it is and where it came from, and the buttons that change it. */
const InputTile = memo(function InputTile({ input, derived, outOfDate, menu, onReplace, onUnpin, onRedraw, onEdit, onCompose, onDescribe, onUse, onView, emphasise }: TileProps) {
  const { session } = useScripts()
  const item = useItem(input.item)
  const wide = input.role === 'first' || input.role === 'last'
  const need = derived.needs.find((candidate) => candidate.entity === input.entity && candidate.appearance === input.appearance && candidate.view === input.view)
  const missingDrawing = input.role === 'reference' && !input.item && need?.state === 'missing'
  const canRedraw = input.role === 'reference' && Boolean(need) && !input.pinned
  const isDrawing = item?.kind === 'drawing' && item.state === 'ready'
  const name = inputLabel(session, input, item) || ROLE_TITLE[input.role]
  return <ContextMenu items={menu}>
    <div className="flex min-w-0 flex-col gap-1.5 rounded-md border border-border/60 bg-card p-1.5">
      <div className={wide ? 'aspect-video w-full' : 'aspect-[3/4] w-full'}>
        {input.role === 'voice'
          ? <div className="flex size-full flex-col items-center justify-center gap-1 rounded bg-muted/40 text-muted-foreground"><Mic className="size-5" aria-hidden /><span className="text-[10px]">{item ? 'Voice sample' : 'No sample'}</span></div>
          : <ItemThumb item={item} thumb className="size-full" onOpen={item?.state === 'ready' && onView ? onView : undefined} />}
      </div>
      <div className="min-w-0">
        <p className="truncate text-small font-medium" title={name}>{name}</p>
        <p className="truncate text-[11px] text-muted-foreground" title={input.source}>{input.pinned ? 'Pinned by you' : input.source}</p>
        {input.problem ? <p className="text-[11px] text-destructive">{input.problem}</p> : null}
        {wide && item?.kind === 'frame' && item.check ? <div className="mt-0.5 flex"><CheckBadge item={item} /></div> : null}
        {outOfDate ? <p className="flex items-start gap-1 text-[11px] text-amber-700 dark:text-amber-400"><TriangleAlert className="mt-px size-3 shrink-0" aria-hidden />{outOfDate}</p> : null}
      </div>
      <div className="flex flex-wrap gap-1">
        {canRedraw && (outOfDate || isDrawing) ? <Button variant={outOfDate ? 'default' : 'outline'} size="sm" className={BUTTON} onClick={onRedraw}><Brush className="size-3" />Redraw</Button> : null}
        {missingDrawing ? <Button variant="outline" size="sm" className={BUTTON} onClick={onRedraw}><Brush className="size-3" />Draw</Button> : null}
        {isDrawing && item ? <Button variant="outline" size="sm" className={BUTTON} onClick={() => onEdit(item)}><Pencil className="size-3" />Edit…</Button> : null}
        {wide ? <Button variant={emphasise ? 'default' : 'outline'} size="sm" className={BUTTON} onClick={onCompose}><Wand2 className="size-3" />Compose</Button> : null}
        {wide ? <Button variant="outline" size="sm" className={BUTTON} aria-label={`Describe the ${input.role} frame in your own words`} onClick={onDescribe}><MessageSquareText className="size-3" />Describe…</Button> : null}
        {wide ? <Button variant="outline" size="sm" className={BUTTON} aria-label={`Choose whose references go into the ${input.role} frame`} onClick={onUse}><UsersRound className="size-3" />Use…</Button> : null}
        {input.role !== 'voice' ? <Button variant="outline" size="sm" className={BUTTON} aria-label={`Replace ${name} with another picture`} onClick={onReplace}><Pin className="size-3" />Replace</Button> : null}
        {input.pinned ? <Button variant="ghost" size="sm" className={BUTTON} onClick={onUnpin}><PinOff className="size-3" />Unpin</Button> : null}
      </div>
    </div>
  </ContextMenu>
})

function Group({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) {
  return <div className="space-y-1.5">
    <div className="flex items-center justify-between gap-2"><h4 className="text-small font-medium text-muted-foreground">{title}</h4>{action}</div>
    <div className="grid grid-cols-[repeat(auto-fill,minmax(8.5rem,1fr))] gap-2">{children}</div>
  </div>
}

const NO_FOR: ScriptsItem['for'] = { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null }

/** Everything the next take is made from: the references, the first and last frame and the voices, each changeable in place. */
export function InputsPanel({ shotId }: { shotId: string }) {
  const { session, sessionId, items, index, staleDrawing, actions } = useScripts()
  const derived = useDerived(shotId)
  const [target, setTarget] = useState<PinTarget | null>(null)
  const [describing, setDescribing] = useState<'first' | 'last' | null>(null)
  const [words, setWords] = useState('')
  const [editing, setEditing] = useState<ScriptsItem | null>(null)
  const [instruction, setInstruction] = useState('')
  const [using, setUsing] = useState<'first' | 'last' | null>(null)
  const [whose, setWhose] = useState<string[]>([])
  const [sending, setSending] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const openItem = useOpenItem()
  const uploadFor = useRef<PinTarget | null>(null)

  const pictures = useMemo<PickItem[]>(
    () => items.filter((item: ScriptsItem) => item.state === 'ready' && item.media?.type === 'image' && (item.kind === 'drawing' || item.kind === 'upload'))
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .map((item) => ({ key: item.id, src: itemFileUrl(sessionId, item, true), label: item.label || item.kind })),
    [items, sessionId],
  )
  if (!session || !derived) return null
  const shot = derived.shot

  const pin = (picked: string, at: PinTarget) => {
    if (at.role === 'first' || at.role === 'last') return actions.change({ type: 'shot.update', id: shotId, patch: { pins: { ...shot.pins, [at.role]: picked } } })
    const current = shot.pins?.references ?? derived.references.map((input) => input.item).filter((id): id is string => id !== null)
    const replaced = at.role === 'reference' ? at.index : -1
    const next = replaced < 0 ? [...current, picked] : current.map((id, index) => (index === replaced ? picked : id))
    return actions.change({ type: 'shot.update', id: shotId, patch: { pins: { ...shot.pins, references: next } } })
  }
  const unpin = (role: DerivedInput['role']) => {
    const pins = { ...shot.pins, ...(role === 'first' ? { first: null } : role === 'last' ? { last: null } : { references: null }) }
    void actions.change({ type: 'shot.update', id: shotId, patch: { pins } })
  }
  const needOf = (input: DerivedInput) => derived.needs.find((candidate) => candidate.entity === input.entity && candidate.appearance === input.appearance && candidate.view === input.view)
  const redraw = (input: DerivedInput) => {
    const need = needOf(input)
    if (need) void actions.draw({ entity: need.entity, appearance: need.appearance, view: need.view, side: need.side })
  }
  /** Opens the file chooser; a frame is pinned by the server, a reference lands in the pool and the picture dialog opens to pin it. */
  const upload = (at: PinTarget) => { uploadFor.current = at; fileInput.current?.click() }
  const uploaded = async (files: File[]) => {
    const at = uploadFor.current
    if (!files.length || !at) return
    const forFrame = at.role === 'first' || at.role === 'last'
    await actions.upload(files, { ...NO_FOR, shot: shotId, role: forFrame ? at.role : null })
    if (!forFrame) setTarget(at)
  }
  const submitWords = async (event: FormEvent) => {
    event.preventDefault()
    if (!describing || !words.trim()) return
    setSending(true)
    try { await actions.composeFrame({ shot: shotId, role: describing, instruction: words.trim() }) } finally { setSending(false) }
    setDescribing(null)
  }
  const submitEdit = async (event: FormEvent) => {
    event.preventDefault()
    if (!editing || !instruction.trim()) return
    setSending(true)
    try { await actions.editDrawing({ item: editing.id, instruction: instruction.trim() }) } finally { setSending(false) }
    setEditing(null)
  }
  const submitUse = async (event: FormEvent) => {
    event.preventDefault()
    if (!using || !whose.length) return
    setSending(true)
    try { await actions.composeFrame({ shot: shotId, role: using, entities: whose }) } finally { setSending(false) }
    setUsing(null)
  }
  const askUse = (role: 'first' | 'last') => { setWhose((derived.scene.present ?? []).filter((id) => session.entities.some((entity) => entity.id === id && entity.kind !== 'place'))); setUsing(role) }

  const readyIds = [...derived.references, derived.first, derived.last].flatMap((input) => {
    const one = input?.item && input.role !== 'voice' ? index.byId.get(input.item) : null
    return one?.state === 'ready' ? [one.id] : []
  })
  const tile = (input: DerivedInput, position: number) => {
    const item = input.item ? index.byId.get(input.item) ?? null : null
    const at: PinTarget = input.role === 'reference' ? { role: 'reference', index: position } : { role: input.role === 'last' ? 'last' : 'first' }
    const wide = input.role === 'first' || input.role === 'last'
    const need = needOf(input)
    const menu: ContextMenuItem[] = [
      ...(input.role === 'reference' && need && !input.pinned ? [{ label: item ? 'Redraw' : 'Draw', icon: Brush, onSelect: () => redraw(input) }] : []),
      ...(item?.kind === 'drawing' && item.state === 'ready' ? [{ label: 'Edit…', icon: Pencil, onSelect: () => { setInstruction(''); setEditing(item) } }] : []),
      ...(wide ? [
        { label: 'Compose', icon: Wand2, onSelect: () => void actions.composeFrame({ shot: shotId, role: input.role as 'first' | 'last' }) },
        { label: 'Describe…', icon: MessageSquareText, onSelect: () => { setWords(''); setDescribing(input.role as 'first' | 'last') } },
        { label: 'Use…', icon: UsersRound, onSelect: () => askUse(input.role as 'first' | 'last') },
      ] : []),
      ...(input.role !== 'voice' ? [{ label: 'Replace', icon: Pin, onSelect: () => setTarget(at) }, { label: 'Upload a picture…', icon: Upload, onSelect: () => upload(at) }] : []),
      ...(input.pinned ? [{ label: 'Unpin', icon: PinOff, onSelect: () => unpin(input.role) }] : []),
    ]
    return <InputTile key={`${input.role}-${position}`} input={input} derived={derived} outOfDate={item ? (item.kind === 'frame' ? tryOr('could not tell whether a scene drawing is out of date', () => frameStale(session, items, item, derived), null) : staleDrawing(item)) : null} menu={menu}
      onReplace={() => setTarget(at)} onUnpin={() => unpin(input.role)} onRedraw={() => redraw(input)} onEdit={(one) => { setInstruction(''); setEditing(one) }}
      onCompose={() => void actions.composeFrame({ shot: shotId, role: input.role as 'first' | 'last' })}
      onDescribe={() => { setWords(''); setDescribing(input.role as 'first' | 'last') }} onUse={() => askUse(input.role as 'first' | 'last')}
      onView={input.item ? () => openItem(input.item as string, readyIds) : null}
      emphasise={input.role === 'first' && derived.wantsFrame && !derived.first?.item} />
  }
  const textarea = 'w-full resize-none rounded-md border border-input bg-background px-2 py-1.5 text-small outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30'
  const askable = session.entities.filter((entity) => entity.kind !== 'place')

  return <div className="space-y-3">
    <input ref={fileInput} type="file" accept="image/*" className="hidden" aria-hidden tabIndex={-1}
      onChange={(event) => { const files = [...(event.target.files ?? [])]; event.target.value = ''; void uploaded(files) }} />
    <Group title="References" action={<div className="flex gap-1">
      <Button variant="ghost" size="sm" className={BUTTON} onClick={() => setTarget({ role: 'add' })}><Plus className="size-3" />Add a reference</Button>
      <Button variant="ghost" size="sm" className={BUTTON} onClick={() => upload({ role: 'add' })}><Upload className="size-3" />Upload</Button>
    </div>}>
      {derived.references.length ? derived.references.map(tile) : <p className="col-span-full text-small text-muted-foreground">No references: nobody in this shot has a drawing yet.</p>}
    </Group>
    <Group title="First and last frame">
      {derived.wantsFrame && !derived.first?.item ? <p className="col-span-full text-small text-amber-700 dark:text-amber-400">This shot starts in a pose: compose its first frame.</p> : null}
      {tile(derived.first ?? emptyFrame('first'), 0)}
      {tile(derived.last ?? emptyFrame('last'), 1)}
    </Group>
    {derived.voices.length ? <Group title="Voices">{derived.voices.map(tile)}</Group> : null}
    <Modal open={describing !== null} onOpenChange={(open) => { if (!open && !sending) setDescribing(null) }} width="sm"
      title={describing === 'last' ? 'Describe the last frame' : 'Describe the first frame'} description="Your own words for how the scene should look. The drawings of the people and places are used as before.">
      <ModalForm onSubmit={(event) => void submitWords(event)} onCancel={() => setDescribing(null)} submitLabel="Compose" busy={sending} disabled={!words.trim()}>
        <textarea autoFocus aria-label="Describe the frame" rows={4} value={words} onChange={(event) => setWords(event.target.value)} placeholder="Mara stands in the doorway, rain behind her, one hand on the frame" className={textarea} />
      </ModalForm>
    </Modal>
    <Modal open={editing !== null} onOpenChange={(open) => { if (!open && !sending) setEditing(null) }} width="sm"
      title={`Edit ${editing?.label ?? 'the drawing'}`} description="Say what to change. The drawing is redrawn from this one.">
      <ModalForm onSubmit={(event) => void submitEdit(event)} onCancel={() => setEditing(null)} submitLabel="Edit" busy={sending} disabled={!instruction.trim()}>
        <textarea autoFocus aria-label="What to change" rows={3} value={instruction} onChange={(event) => setInstruction(event.target.value)} placeholder="Give her a green coat" className={textarea} />
      </ModalForm>
    </Modal>
    <Modal open={using !== null} onOpenChange={(open) => { if (!open && !sending) setUsing(null) }} width="sm"
      title={using === 'last' ? 'Whose references go in the last frame' : 'Whose references go in the first frame'} description="Anyone in the World can be asked for, not only who is in the scene.">
      <ModalForm onSubmit={(event) => void submitUse(event)} onCancel={() => setUsing(null)} submitLabel="Compose" busy={sending} disabled={!whose.length}>
        <ul className="max-h-64 space-y-1 overflow-y-auto">
          {askable.map((entity) => <li key={entity.id}><label className="flex items-center gap-2 text-small">
            <input type="checkbox" checked={whose.includes(entity.id)} onChange={(event) => setWhose(event.target.checked ? [...whose, entity.id] : whose.filter((id) => id !== entity.id))} />{entity.name}
          </label></li>)}
        </ul>
      </ModalForm>
    </Modal>
    <PickDialog open={target !== null} onOpenChange={(open) => { if (!open) setTarget(null) }} title="Choose a picture" confirmLabel="Use it" items={pictures}
      search empty="No finished pictures in this script yet." onPick={(keys) => (keys[0] && target ? pin(keys[0], target) : undefined)} />
  </div>
}
