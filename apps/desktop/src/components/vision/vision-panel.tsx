import { ChevronRight, RefreshCw } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '~/components/ui/collapsible'
import { cn } from '~/lib/utils'
import { visionSummaryText, type VisionPerson, type VisionRecord, type VisionResult } from '~/lib/vision/types'
import { ErrorLine } from '~/components/ui/alert'

/** A body point counts as seen at this score (the overlay draws the same ones). */
export const VISION_SEEN = 0.3

const percent = (score: number) => `${Math.round(score * 100)}%`
const boxSize = (box: { width: number; height: number }) => `${Math.round(box.width)}×${Math.round(box.height)}`
/** `left_wrist` → "L wrist". */
const pointName = (name: string) => name.replace(/^left_/, 'L ').replace(/^right_/, 'R ').replace(/_/g, ' ')

/**
 * Vision for metadata views: what the vision service found in a picture (its `metadata.vision`). Shows the summary line,
 * then people and objects in lists that fold, or why there is no result yet. `onReread` (when given) shows the Re-read
 * button; `rereading` is true while that read runs. `bare` leaves out the "Vision" heading (a tab names it): the header then holds
 * what read the picture and Re-read.
 */
export function VisionPanel({ record, onReread, rereading = false, bare = false, className }: {
  record: VisionRecord | null | undefined; onReread?: () => void; rereading?: boolean; bare?: boolean; className?: string
}) {
  const ready = record?.state === 'ready' ? record : null
  return <section aria-label="Vision" className={cn('flex flex-col gap-1.5 text-small', className)}>
    <header className="flex items-center gap-2">
      {bare ? <span className="min-w-0 flex-1 truncate text-[11px] text-muted-foreground">{ready ? engineText(ready.result, ready.engine) : ''}</span>
        : <h3 className="text-small font-medium">Vision</h3>}
      {onReread ? <Button size="xs" variant="ghost" className="ml-auto" onClick={onReread} disabled={rereading || record?.state === 'pending'} title="Read the picture again">
        <RefreshCw className={cn('size-3', rereading && 'animate-spin')} />Re-read
      </Button> : null}
    </header>
    <Body record={record ?? null} loading={rereading && !record} engine={!bare} />
  </section>
}

/** What read the picture: engine, device, time and size. */
const engineText = (result: VisionResult, engine: string) =>
  `${engine} · ${result.device} · ${(result.timings.totalMs / 1000).toFixed(1)} s · ${result.image.width}×${result.image.height}`

function Body({ record, loading, engine }: { record: VisionRecord | null; loading: boolean; engine: boolean }) {
  if (loading) return <p className="text-muted-foreground">Reading the picture…</p>
  if (!record) return <p className="text-muted-foreground">Not read yet.</p>
  // a pending record much older than the service's timeout is stale: the picture is read again with Re-read
  if (record.state === 'pending') return <p className="text-muted-foreground">Reading the picture…</p>
  if (record.state === 'unavailable') return <p className="text-muted-foreground">Not available: {record.reason}</p>
  if (record.state === 'failed') return <ErrorLine variant="inline" message={`Could not read the picture: ${record.error}`} />
  return <Result result={record.result} engine={engine ? record.engine : null} />
}

function Result({ result, engine }: { result: VisionResult; engine: string | null }) {
  const objects = result.objects.filter((object) => object.label !== 'person' || !result.people.some((person) => person.object === object.id))
  return <>
    <p>{visionSummaryText(result)}</p>
    {engine ? <p className="text-[11px] text-muted-foreground">{engineText(result, engine)}</p> : null}
    {result.people.length ? <Fold title={`People (${result.people.length})`} defaultOpen>
      {result.people.map((person, index) => <Person key={person.id} person={person} index={index} />)}
    </Fold> : null}
    {objects.length ? <Fold title={`Objects (${objects.length})`}>
      {objects.map((object) => <Row key={object.id} label={object.label} score={object.score} detail={boxSize(object.box)} />)}
    </Fold> : null}
  </>
}

function Fold({ title, defaultOpen = false, children }: { title: string; defaultOpen?: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(defaultOpen)
  return <Collapsible open={open} onOpenChange={setOpen}>
    <CollapsibleTrigger className="flex items-center gap-1 text-[11px] font-medium text-muted-foreground hover:text-foreground">
      <ChevronRight className={cn('size-3 transition-transform', open && 'rotate-90')} />{title}
    </CollapsibleTrigger>
    <CollapsibleContent className="mt-0.5 flex flex-col gap-1 border-l border-border pl-2">{children}</CollapsibleContent>
  </Collapsible>
}

function Row({ label, score, detail }: { label: string; score: number; detail: string }) {
  return <div className="flex items-baseline gap-2 text-[11px]">
    <span className="min-w-0 flex-1 truncate">{label}</span>
    <span className="shrink-0 font-mono text-muted-foreground">{percent(score)} · {detail}</span>
  </div>
}

function Person({ person, index }: { person: VisionPerson; index: number }) {
  const seen = person.body.filter((point) => point.score >= VISION_SEEN)
  const face = person.face
  const hands = person.hands.map((hand) => hand.side).join(' and ')
  return <div className="flex flex-col gap-0.5">
    <Row label={`Person ${index + 1}`} score={person.score} detail={boxSize(person.box)} />
    <p className="text-[11px] text-muted-foreground" title={seen.map((point) => pointName(point.name)).join(', ')}>
      Body points seen: {seen.length}/{person.body.length}{seen.length ? ` (${seen.map((point) => pointName(point.name)).join(', ')})` : ''}
    </p>
    {face ? <p className="text-[11px] text-muted-foreground">
      Face: {[
        face.eyes.left && face.eyes.right ? 'both eyes' : face.eyes.left || face.eyes.right ? 'one eye' : 'no eyes',
        face.mouth ? `mouth ${face.mouth.open > 0.15 ? 'open' : 'closed'} (${percent(Math.min(1, face.mouth.open))})` : 'no mouth',
      ].join(', ')}
    </p> : null}
    <p className="text-[11px] text-muted-foreground">Hands: {hands || 'none found'}</p>
  </div>
}
