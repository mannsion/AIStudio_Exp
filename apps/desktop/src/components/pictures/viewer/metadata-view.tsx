import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Braces, ClipboardCopy } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { JsonViewer } from '~/components/code'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { Tabs, type TabItem } from '~/components/ui/tabs'
import { VisionPanel } from '~/components/vision'
import { errorMessage } from '~/lib/format'
import { pictureMetadataQuery, reanalyzePicture, rejudgePicture } from '~/lib/pictures/api'
import type { PictureMetadata, PictureRef } from '~/lib/pictures/types'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { AppPolicies } from '~/lib/policies/schema'
import { usePolicies } from '~/lib/policies/context'
import { cn, formatBytes } from '~/lib/utils'
import { useRemembered } from '~/store/app-store'
import { judgeStateText, lineageText, metadataJson, originText } from './helpers'
import { openPictureWindow, pictureWindowSize } from './window'

export type PictureDetailsTab = 'judge' | 'vision' | 'made' | 'origin'

const TABS: readonly TabItem<PictureDetailsTab>[] = [{ id: 'judge', label: 'Judge' }, { id: 'vision', label: 'Vision' }, { id: 'made', label: 'Made' }, { id: 'origin', label: 'Origin' }]
/** A picture no run made (imported, uploaded) has no Made tab. */
const TABS_UNMADE = TABS.filter((tab) => tab.id !== 'made')

/** The details tabs a picture has (one of two fixed lists, so the identity only changes with Made): Judge, Vision, Made, Origin. */
export const pictureDetailTabs = (metadata: PictureMetadata | null): readonly TabItem<PictureDetailsTab>[] => metadata?.made ? TABS : TABS_UNMADE

function Facts({ rows }: { rows: [string, ReactNode][] }) {
  const shown = rows.filter(([, value]) => value !== null && value !== undefined && value !== '')
  return <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px]">
    {shown.map(([label, value]) => <div key={label} className="contents">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="min-w-0 break-words">{value}</dd>
    </div>)}
  </dl>
}

const when = (at: number) => new Date(at).toLocaleString()

/** Vision: the record with Re-read, which reads the picture again (the metadata refreshes by its event). */
function VisionTab({ metadata }: { metadata: PictureMetadata }) {
  const queryClient = useQueryClient()
  const again = useMutation({
    mutationFn: () => reanalyzePicture({ data: metadata.ref }),
    onSettled: () => queryClient.invalidateQueries({ queryKey: pictureMetadataQuery(metadata.ref).queryKey }),
  })
  return <VisionPanel bare record={metadata.vision} rereading={again.isPending} onReread={() => { if (!again.isPending) again.mutate() }} />
}

/** Judge: who judged it and when (or why not) with Judge / Judge again, then the caption and what the judge saw. */
function JudgeTab({ metadata }: { metadata: PictureMetadata }) {
  const judge = metadata.judge
  const ready = judge?.state === 'ready' ? judge : null
  const failed = judge?.state === 'failed'
  const queryClient = useQueryClient()
  const again = useMutation({
    mutationFn: () => rejudgePicture({ data: metadata.ref }),
    onSuccess: (next) => { if (next) queryClient.setQueryData(pictureMetadataQuery(metadata.ref).queryKey, next) },
  })
  const busy = again.isPending || judge?.state === 'pending'
  return <div className="flex flex-col gap-2 text-small">
    <div className="flex items-center gap-2">
      <span role={failed ? 'alert' : undefined} className={cn('min-w-0 flex-1 text-[11px]', failed ? 'text-destructive' : 'text-muted-foreground')}>
        {ready ? `${ready.model} · ${when(ready.at)}` : judgeStateText(judge)}
      </span>
      <Button type="button" size="xs" variant="outline" disabled={busy} onClick={() => { if (!busy) again.mutate() }}>
        {busy ? 'Judging…' : ready ? 'Judge again' : 'Judge'}
      </Button>
    </div>
    {again.error ? <ErrorLine variant="inline" message={errorMessage(again.error)} /> : null}
    {ready ? <>
      <p>{ready.caption}</p>
      <Facts rows={[
        ['Quality', `${ready.quality.score}/10${ready.quality.problems.length ? ` · ${ready.quality.problems.join('; ')}` : ''}`],
        ['Style', ready.style],
        ['Subjects', ready.subjects.join(', ')],
        ['Tags', ready.tags.join(', ')],
        ['Text', ready.text],
        ['Adult content', ready.nsfw ? 'Yes' : 'No'],
      ]} />
    </> : null}
  </div>
}

function OriginTab({ metadata }: { metadata: PictureMetadata }) {
  const origin = metadata.origin
  return <div className="flex flex-col gap-2 text-small">
    <p>{originText(origin)}</p>
    {origin.by === 'imported' ? <Facts rows={[
      ['File', origin.filename], ['Folder', origin.folder], ['Format', origin.format],
      ['Size', `${origin.width}×${origin.height} · ${formatBytes(origin.bytes)}`],
      ['SHA-256', <span key="sha" className="font-mono text-[10px]">{origin.sha256}</span>],
      ['Taken', origin.taken], ['Camera', origin.camera], ['Imported', when(origin.importedAt)],
    ]} /> : null}
    {metadata.lineage.length ? <ol className="flex flex-col gap-0.5 text-[11px]">
      {metadata.lineage.map((step, index) => <li key={index} className="flex gap-2">
        <span className="min-w-0 flex-1 truncate" title={`${step.ref.source}:${step.ref.ref}`}>{lineageText(step)}</span>
        <span className="shrink-0 text-muted-foreground">{when(step.at)}</span>
      </li>)}
    </ol> : null}
  </div>
}

function MadeTab({ metadata }: { metadata: PictureMetadata }) {
  const made = metadata.made
  if (!made) return null
  return <Facts rows={[
    ['Operation', made.operation], ['Workflow', made.workflow], ['Model', made.model],
    ['LoRAs', made.loras.map((lora) => `${lora.name} (${lora.strength})`).join(', ')],
    ['Seed', made.seed], ['Steps', made.steps],
    ['References', made.references.length ? `${made.references.length}` : null],
    ['Prompt', made.prompt ? <span key="p" className="whitespace-pre-wrap">{made.prompt}</span> : null],
    ['Negative', made.negative ? <span key="n" className="whitespace-pre-wrap">{made.negative}</span> : null],
  ]} />
}

/** The `{}` button: the picture's whole metadata as JSON in a floating window (never inline). */
export function PictureJsonButton({ metadata, className }: { metadata: PictureMetadata | null; className?: string }) {
  const host = usePluginHost()
  const policies = usePolicies()
  return <Button type="button" size="icon-sm" variant="ghost" aria-label="Metadata JSON" title="Metadata JSON" disabled={!metadata} className={cn('shrink-0', className)}
    onClick={() => { if (metadata) openPictureJson(host, policies, metadata) }}>
    <Braces className="size-3.5" />
  </Button>
}

/** One details tab's content; the tab strip is the caller's (PictureDetails, or a pane that puts these tabs beside its own). */
export function PictureDetailsBody({ tab, metadata }: { tab: PictureDetailsTab; metadata: PictureMetadata | null }) {
  if (!metadata) return <p className="text-small text-muted-foreground">No metadata for this picture yet.</p>
  if (tab === 'vision') return <VisionTab metadata={metadata} />
  if (tab === 'made') return <MadeTab metadata={metadata} />
  if (tab === 'origin') return <OriginTab metadata={metadata} />
  return <JudgeTab metadata={metadata} />
}

/**
 * A picture's details, one tab at a time (Judge, Vision, Made, Origin; the open tab remembered), and `{}` for the whole
 * record as JSON in a floating window. Nothing here shows raw JSON.
 */
export function PictureDetails({ metadata, className }: { metadata: PictureMetadata | null; className?: string }) {
  const [remembered, remember] = useRemembered('pictures.details.tab', 'judge')
  const tabs = pictureDetailTabs(metadata)
  const tab = tabs.find((item) => item.id === remembered) ?? tabs[0]!
  return <div className={cn('flex h-full min-h-0 flex-col', className)}>
    <div className="flex shrink-0 items-center border-b border-border/70">
      <Tabs ariaLabel="Picture details" variant="underline" value={tab.id} onChange={remember} items={tabs} className="min-w-0 flex-1 border-b-0" />
      <PictureJsonButton metadata={metadata} className="mr-1" />
    </div>
    <div role="tabpanel" aria-label={String(tab.label)} className="min-h-0 flex-1 overflow-y-auto px-3 py-2">
      <PictureDetailsBody tab={tab.id} metadata={metadata} />
    </div>
  </div>
}

/**
 * A picture's whole metadata as the app's read-only JSON viewer, with its ref and Copy JSON: what `{}` opens. `extra` is the
 * plugin's own record when it wants it shown too (the JSON then holds it with the picture's metadata as its `picture` block).
 */
export function PictureJson({ metadata, extra, className }: { metadata: PictureMetadata | null; extra?: Record<string, unknown>; className?: string }) {
  const policies = usePolicies()
  const [copied, setCopied] = useState(false)
  const value = metadataJson(metadata, extra)
  return <div className={cn('flex h-full min-h-0 flex-col', className)}>
    <div className="min-h-0 flex-1">
      {value ? <JsonViewer value={value} ariaLabel="Picture metadata" /> : <p className="p-3 text-small text-muted-foreground">No metadata for this picture.</p>}
    </div>
    <div className="flex shrink-0 items-center gap-2 border-t border-border px-3 py-1.5">
      <span className="min-w-0 flex-1 truncate font-mono text-[10px] text-muted-foreground">{metadata ? `${metadata.ref.source}:${metadata.ref.ref}` : ''}</span>
      <Button size="xs" variant="ghost" disabled={!value} onClick={() => {
        void navigator.clipboard.writeText(JSON.stringify(value, null, 2)).then(() => { setCopied(true); setTimeout(() => setCopied(false), policies.ui.clipboardFeedbackMs) })
      }}>
        <ClipboardCopy className="size-3" />{copied ? 'Copied' : 'Copy JSON'}
      </Button>
    </div>
  </div>
}

/** The JSON window's content: follows the picture's metadata as it changes (a judge or a read finishing). */
function LivePictureJson({ pictureRef, initial }: { pictureRef: PictureRef; initial: PictureMetadata }) {
  const metadata = useQuery(pictureMetadataQuery(pictureRef)).data ?? initial
  return <PictureJson metadata={metadata} />
}

/** Opens a picture's metadata JSON in a floating window (one per picture; the same picture's `{}` brings it back). */
export function openPictureJson(host: PluginHost, policies: AppPolicies, metadata: PictureMetadata) {
  return openPictureWindow(host, {
    id: `picture-json:${metadata.ref.source}:${metadata.ref.ref}`, group: 'picture-json', icon: Braces,
    title: `Metadata${metadata.label ? ` · ${metadata.label}` : ''}`, size: pictureWindowSize(policies, 'metadata'),
    content: <LivePictureJson pictureRef={metadata.ref} initial={metadata} />,
  })
}
