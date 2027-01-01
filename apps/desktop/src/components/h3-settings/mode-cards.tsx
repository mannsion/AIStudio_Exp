import type { ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { cn } from '~/lib/utils'
import { LoadingLine } from '~/components/ui/empty-state'

/** One H3 mode as a plugin lists it: what it runs, its steps and whether its files are here. */
export type H3ModeInfo = {
  id: string
  label: string
  description: string
  /** steps of a draft and a final, for shots with pictures (`frames`) */
  steps: { frames: { draft: number; final: number } }
  attention: 'kitchen' | 'pytorch'
  /** the block-sparse attention its shots use, or null */
  sparse: string | null
  /** its models and LoRAs: present, downloading, waiting, failed or missing (a missing one downloads on the mode's first take) */
  files: { title: string; state: string; progress?: { bytesDone: number; bytesTotal: number | null } | null; error: string | null }[]
}

/** True while a file's download runs or is queued: the caller polls its modes while any is. */
export const h3Downloading = (state: string) => state === 'downloading' || state === 'waiting'

/** One video mode to pick: its name, what it runs, its steps, and whether its files are here (with a download that starts them now). */
function ModeCard({ mode, chosen, onChoose, onDownload }: { mode: H3ModeInfo; chosen: boolean; onChoose: () => void; onDownload: () => void }) {
  const missing = mode.files.filter((file) => file.state !== 'present')
  const busy = missing.some((file) => h3Downloading(file.state))
  const done = missing.reduce((sum, file) => sum + (file.progress?.bytesDone ?? 0), 0)
  const total = missing.reduce((sum, file) => sum + (file.progress?.bytesTotal ?? 0), 0)
  const failed = mode.files.find((file) => file.state === 'failed')
  return <div role="radio" aria-checked={chosen} tabIndex={0} onClick={onChoose} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onChoose() } }}
    className={cn('cursor-pointer rounded-md border px-2.5 py-2 text-small transition-colors', chosen ? 'border-primary bg-primary/10' : 'border-border bg-muted/20 hover:bg-muted/40')}>
    <div className="flex items-center gap-2">
      <span className={cn('size-2.5 shrink-0 rounded-full border', chosen ? 'border-primary bg-primary' : 'border-muted-foreground')} />
      <span className="font-medium">{mode.label}</span>
      <span className="text-muted-foreground">· {mode.steps.frames.draft === mode.steps.frames.final ? `${mode.steps.frames.draft} steps` : `${mode.steps.frames.draft} draft / ${mode.steps.frames.final} final steps`}</span>
      <span className="ml-auto text-[11px]">
        {failed ? <span className="text-destructive" title={failed.error ?? undefined}>download failed</span>
          : busy ? <span className="text-muted-foreground">Downloading{total ? ` ${Math.round((done / total) * 100)}%` : '…'}</span>
          : missing.length ? <Button size="xs" variant="outline" onClick={(event) => { event.stopPropagation(); onDownload() }}>Download now</Button>
          : <span className="text-muted-foreground">Ready</span>}
      </span>
    </div>
    <p className="mt-1 pl-4.5 text-[11px] text-muted-foreground">{mode.description}{missing.length && !busy ? ' Its models download on its first take.' : ''}</p>
  </div>
}

/** The H3 modes as a radio group of cards (`modes` undefined while they load). `onDownload(modeId)` starts a mode's missing files. */
export function H3ModeCards({ modes, chosen, onChoose, onDownload, error }: {
  modes: H3ModeInfo[] | undefined; chosen: string; onChoose: (modeId: string) => void; onDownload: (modeId: string) => void; error?: ReactNode
}) {
  const current = modes?.find((item) => item.id === chosen) ?? modes?.[0]
  return <div className="space-y-1.5" role="radiogroup" aria-label="Video mode">
    <span className="block text-small font-medium">Mode</span>
    {modes?.map((item) => <ModeCard key={item.id} mode={item} chosen={item.id === current?.id} onChoose={() => onChoose(item.id)} onDownload={() => onDownload(item.id)} />)
      ?? <LoadingLine what="the video modes" className="text-small" />}
    {error ?? null}
  </div>
}
