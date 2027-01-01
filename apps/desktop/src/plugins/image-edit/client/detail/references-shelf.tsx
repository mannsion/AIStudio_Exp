import { PanelRightClose, PanelRightOpen, Trash2 } from 'lucide-react'
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Resizer } from '~/components/dock/resizer'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal } from '~/components/ui/modal'
import { errorMessage } from '~/lib/format'
import { PictureDropZone, startPictureDrag } from '~/components/pictures/drag'
import { Strip } from '~/components/pictures/strip'
import { PictureDetailsBody, PictureJsonButton, PictureViewer, pictureDetailTabs, type PictureDetailsTab } from '~/components/pictures/viewer'
import { Tabs, type TabItem } from '~/components/ui/tabs'
import { pictureMetadataQuery } from '~/lib/pictures/api'
import type { DraggedPicture, PictureRef } from '~/lib/pictures/types'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { AddFromImports } from '~/plugins/image-edit/client/add-from-imports'
import { detailReferenceDrag, detailReferenceRef } from '~/plugins/image-edit/contracts/picture'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { detailReferenceUrl, removeDetailReference, renameDetailReference, setDetailReferenceNote } from '~/plugins/image-edit/client/detail-api'
import { DETAIL_MAX_REFERENCES, type DetailReference } from '~/plugins/image-edit/contracts/detail'

const THUMB = 160

type PaneTab = 'references' | PictureDetailsTab
/** Stands in while there is no main picture (its query stays off). */
const NO_PICTURE: PictureRef = { source: 'detail-version', ref: '' }
/** The pane's drag range: px, and the most of the page's width it may take. */
const PANE_MIN = 300
const PANE_MAX_SHARE = 0.7
/** A dragged width, kept within the page's share as the window narrows. */
const paneWidth = (px: number) => `min(${px}px, ${PANE_MAX_SHARE * 100}%)`

/** A reference's picture large, in the shared picture viewer, with its name and note. */
/** The shelf's own pictures: dropping a reference back onto its shelf does nothing (a version of the session may still become one). */
const SHELF_SOURCES = ['detail-reference']

function Preview({ sessionId, reference, onClose }: { sessionId: string; reference: DetailReference | null; onClose: () => void }) {
  const id = reference?.id ?? ''
  const ref = useMemo(() => detailReferenceRef(sessionId, id), [sessionId, id])
  const metadata = useQuery({ ...pictureMetadataQuery(ref), enabled: Boolean(reference) }).data ?? null
  const name = reference?.name ?? ''
  const drag = useMemo(() => reference ? [detailReferenceDrag({ sessionId, referenceId: id, label: name, thumbnailUrl: detailReferenceUrl(sessionId, id, THUMB) })] : null, [reference, sessionId, id, name])
  return <Modal open={Boolean(reference)} onOpenChange={(open) => { if (!open) onClose() }} width="xl" title={reference ? `{{${reference.name}}}` : ''}
    description={reference ? `${reference.image.width}×${reference.image.height}${reference.note ? ` · ${reference.note}` : ''}` : undefined} bodyClassName="p-0 overflow-hidden">
    <div className="h-[min(70vh,40rem)] min-h-0">
      {reference ? <PictureViewer src={detailReferenceUrl(sessionId, reference.id)} metadata={metadata} title={reference.name} drag={drag} /> : null}
    </div>
  </Modal>
}

const ReferenceCard = memo(function ReferenceCard({ sessionId, reference, onInsert, onPreview, onChanged, onError }: {
  sessionId: string; reference: DetailReference; onInsert: (name: string) => void; onPreview: (reference: DetailReference) => void; onChanged: () => void; onError: (message: string) => void
}) {
  const [name, setName] = useState(reference.name)
  const [note, setNote] = useState(reference.note)
  useEffect(() => setName(reference.name), [reference.name])
  useEffect(() => setNote(reference.note), [reference.note])
  const attempt = (action: () => Promise<unknown>, restore: () => void) => action().then(onChanged, (cause) => { restore(); onError(errorMessage(cause)) })
  function rename() {
    const next = name.trim()
    if (!next || next === reference.name) return setName(reference.name)
    void attempt(() => renameDetailReference({ data: { sessionId, referenceId: reference.id, name: next } }), () => setName(reference.name))
  }
  function saveNote() {
    if (note.trim() === reference.note) return
    void attempt(() => setDetailReferenceNote({ data: { sessionId, referenceId: reference.id, note: note.trim() } }), () => setNote(reference.note))
  }
  return <div className="flex gap-2 rounded-lg border border-border bg-card p-2">
    <button type="button" aria-label={`Preview ${reference.name}`} title="Preview (drag it onto a picture target)" onClick={() => onPreview(reference)}
      draggable
      onDragStart={(event) => startPictureDrag(event, [detailReferenceDrag({ sessionId, referenceId: reference.id, label: reference.name, thumbnailUrl: detailReferenceUrl(sessionId, reference.id, THUMB) })])}
      className="relative size-20 shrink-0 overflow-hidden rounded-md bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-ring">
      <img src={detailReferenceUrl(sessionId, reference.id, THUMB)} alt="" draggable={false} loading="lazy" className="pointer-events-none absolute inset-0 size-full object-contain" />
    </button>
    <div className="flex min-w-0 flex-1 flex-col gap-1">
      <div className="flex items-center gap-1">
        <button type="button" title="Put {{name}} in the instruction" onClick={() => onInsert(reference.name)}
          className="shrink-0 rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[11px] text-primary outline-none hover:bg-primary/20 focus-visible:ring-2 focus-visible:ring-ring">{`{{${reference.name}}}`}</button>
        <Button size="icon-sm" variant="ghost" aria-label={`Remove ${reference.name}`} title="Remove this reference" onClick={() => void attempt(() => removeDetailReference({ data: { sessionId, referenceId: reference.id } }), () => undefined)}
          className="ml-auto size-6 text-muted-foreground hover:text-destructive"><Trash2 className="size-3.5" /></Button>
      </div>
      <Input aria-label="Reference name" value={name} maxLength={32} onChange={(event) => setName(event.target.value)} onBlur={rename}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') { setName(reference.name); event.currentTarget.blur() } }}
        className="h-6 px-1.5 text-small" />
      <Input aria-label="What it is" value={note} placeholder="What it is (the agent reads this)" onChange={(event) => setNote(event.target.value)} onBlur={saveNote}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') { setNote(reference.note); event.currentTarget.blur() } }}
        className="h-6 px-1.5 text-small" />
    </div>
  </div>
})

const referenceKey = (reference: DetailReference) => reference.id

/**
 * The side pane, collapsible, with its tabs (the open one remembered): References — each picture with its `{{name}}` chip (a
 * click puts it in the instruction), rename, note, remove, preview and a drag out — then the main picture's details (Judge,
 * Vision, Made, Origin, and `{}` for its JSON). Pictures dropped anywhere on it (or Add from imports) are copied in as
 * references, and the References tab comes forward. Its left edge drags to resize it (remembered; fluid until dragged).
 */
export function ReferencesShelf({ sessionId, references, picture, open, onToggle, onAdd, onInsert, onError, onChanged, busy }: {
  sessionId: string
  references: readonly DetailReference[]
  /** the main picture shown, whose details the other tabs show; null while there is none */
  picture: PictureRef | null
  open: boolean
  onToggle: () => void
  /** Pictures dropped on the shelf or chosen with Add from imports, to be added as references. */
  onAdd: (pictures: DraggedPicture[]) => void
  onInsert: (name: string) => void
  onError: (message: string) => void
  onChanged: () => void
  busy: boolean
}) {
  const policies = usePolicies()
  const [remembered, setTab] = usePluginRemembered('edit.detail.pane', 'references')
  const metadata = useQuery({ ...pictureMetadataQuery(picture ?? NO_PICTURE), enabled: Boolean(picture) }).data ?? null
  const detailTabs = pictureDetailTabs(metadata)
  const count = references.length
  const tabs = useMemo<readonly TabItem<PaneTab>[]>(() => [
    { id: 'references', label: 'References', badge: <span className={cn(count > DETAIL_MAX_REFERENCES && 'text-amber-600')}>{count}</span> },
    ...detailTabs,
  ], [count, detailTabs])
  const tab = (tabs.some((item) => item.id === remembered) ? remembered : 'references') as PaneTab
  const add = useCallback((pictures: DraggedPicture[]) => { setTab('references'); onAdd(pictures) }, [setTab, onAdd])
  // the left edge drags: the DOM follows the pointer and the width is remembered once the drag ends (until then, fluid)
  const [savedWidth, saveWidth] = usePluginRemembered('edit.detail.paneWidth', '')
  const width = Number(savedWidth) || 0
  const box = useRef<HTMLDivElement | null>(null)
  const dragged = useRef<number | null>(null)
  const resize = useCallback((delta: number) => {
    const element = box.current
    if (!element) return
    const room = (element.parentElement?.clientWidth ?? 0) * PANE_MAX_SHARE
    const next = Math.round(Math.min(Math.max(PANE_MIN, element.offsetWidth - delta), Math.max(PANE_MIN, room)))
    element.style.width = `${next}px`
    dragged.current = next
  }, [])
  const resized = useCallback(() => {
    const next = dragged.current
    if (next === null) return
    dragged.current = null
    if (box.current) box.current.style.width = paneWidth(next)
    saveWidth(String(next))
  }, [saveWidth])
  const [preview, setPreview] = useState<DetailReference | null>(null)
  const previewing = preview ? references.find((item) => item.id === preview.id) ?? null : null
  const closePreview = useCallback(() => setPreview(null), [])
  const renderReference = useCallback((reference: DetailReference) => <ReferenceCard sessionId={sessionId} reference={reference} onInsert={onInsert} onPreview={setPreview} onChanged={onChanged} onError={onError} />,
    [sessionId, onInsert, onChanged, onError])

  if (!open) {
    return <PictureDropZone onDrop={add} own={{ sources: SHELF_SOURCES, container: sessionId }} label="Add" className="flex w-10 shrink-0 flex-col items-center gap-2 border-l border-border py-2">
      <Button size="icon-sm" variant="ghost" aria-label="Show the references" title="Show the references and details" onClick={onToggle}><PanelRightOpen className="size-4" /></Button>
      <span className="rounded-full bg-muted px-1.5 text-[10px] tabular-nums text-muted-foreground">{references.length}</span>
    </PictureDropZone>
  }
  return <>
  <Resizer orientation="x" onDelta={resize} onEnd={resized} />
  <div ref={box} style={width ? { width: paneWidth(width) } : undefined} className={cn('flex min-h-0 shrink-0 flex-col border-l border-border', !width && 'w-[clamp(24rem,32%,38rem)]')}>
  <PictureDropZone onDrop={add} own={{ sources: SHELF_SOURCES, container: sessionId }} label="Drop to add as references" className="flex min-h-0 flex-1 flex-col">
    <div className="flex h-9 shrink-0 items-center gap-1 border-b border-border pr-1">
      <Tabs ariaLabel="References and picture details" variant="underline" value={tab} onChange={setTab} items={tabs} className="h-full min-w-0 flex-1 gap-3 overflow-x-auto border-b-0 px-2 scrollbar-none" />
      {tab === 'references'
        ? <AddFromImports onPick={add} title="Add references from imports" max={policies.edit.batchMax} disabled={busy} />
        : <PictureJsonButton metadata={metadata} />}
      <Button size="icon-sm" variant="ghost" aria-label="Hide the references" title="Hide this pane" onClick={onToggle}><PanelRightClose className="size-4" /></Button>
    </div>
    {tab === 'references'
      ? <Strip items={references} getKey={referenceKey} orientation="column" label="References" renderTile={renderReference} className="min-h-0 flex-1 p-2"
          empty={<EmptyState variant="inline" className="text-center" title={<>Drag pictures here to use in the instruction as <span className="font-mono">{'{{name}}'}</span>: a hat, a car, a logo, an outfit, a pose.</>} />} />
      : <div role="tabpanel" aria-label={`Main picture: ${tab}`} className="min-h-0 flex-1 overflow-y-auto px-3 py-2">
          <PictureDetailsBody tab={tab} metadata={metadata} />
        </div>}
    <Preview sessionId={sessionId} reference={previewing} onClose={closePreview} />
  </PictureDropZone>
  </div>
  </>
}
