import { useQueryClient } from '@tanstack/react-query'
import { Check, Copy, Download, Upload } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import { Segmented } from '~/components/ui/segmented'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import type { MergeCandidate } from '~/plugins/model-studio/contracts/merge'
import { exportMergeCandidate, importMergeRecipe } from './api'
import { refreshMerge } from './hooks'

type ExchangeTab = 'recipe' | 'workflow' | 'import'

/** A file the browser saves: the text as a download named `name`. */
function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

const fileName = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'merge'

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  return <Button type="button" variant="outline" size="sm" disabled={!text} onClick={() => {
    void navigator.clipboard.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500) }, () => {})
  }}>{copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}{copied ? 'Copied' : 'Copy'}</Button>
}

/** One exported text: read-only, with Copy and Download. */
function ExportedText({ text, file, hint }: { text: string; file: string; hint: string }) {
  return <div className="space-y-2">
    <p className="text-small text-muted-foreground">{hint}</p>
    <Textarea readOnly value={text} rows={14} spellCheck={false} aria-label="Exported text" className="font-mono text-[11px] leading-snug" onFocus={(event) => event.currentTarget.select()} />
    <div className="flex items-center gap-2">
      <CopyButton text={text} />
      <Button type="button" variant="outline" size="sm" disabled={!text} onClick={() => download(file, text)}><Download className="size-3.5" />Download</Button>
      <span className="ml-auto text-[11px] tabular-nums text-muted-foreground">{(text.length / 1024).toFixed(1)} KB</span>
    </div>
  </div>
}

/**
 * Take a recipe out or bring one in. Export gives a candidate as the recipe JSON (its sources named by name, record and
 * sha256, so another install can find them) and as a ComfyUI workflow (the engine's generate workflow with the merge
 * inside, ready to paste into ComfyUI). Import takes a recipe's text and makes it the working recipe, adding the sources it
 * names when the library has them.
 */
export function ExportDialog({ experimentId, candidate, open, initialTab, onClose }: {
  experimentId: string
  /** the candidate to export; without one only Import is offered */
  candidate: MergeCandidate | null
  open: boolean
  initialTab?: ExchangeTab
  onClose: () => void
}) {
  const queryClient = useQueryClient()
  const [tab, setTab] = useState<ExchangeTab>(initialTab ?? (candidate ? 'recipe' : 'import'))
  const [exported, setExported] = useState<{ recipe: string; workflow: string } | null>(null)
  const [text, setText] = useState('')
  const [done, setDone] = useState(false)
  const exporting = useAction()
  const importing = useAction()
  const candidateId = candidate?.id

  useEffect(() => {
    if (!open) return
    setTab(initialTab ?? (candidateId ? 'recipe' : 'import'))
    setDone(false)
  }, [open, initialTab, candidateId])

  useEffect(() => {
    if (!open || !candidateId) { setExported(null); return }
    let live = true
    void exporting.run(async () => {
      const result = await exportMergeCandidate({ data: { id: experimentId, candidate: candidateId } })
      if (live) setExported(result)
    })
    return () => { live = false }
    // `exporting.run` is stable per hook; the export is asked for again only when the candidate changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, experimentId, candidateId])

  const options: { value: ExchangeTab; label: string }[] = [
    ...(candidate ? [{ value: 'recipe' as const, label: 'Recipe JSON' }, { value: 'workflow' as const, label: 'ComfyUI workflow' }] : []),
    { value: 'import', label: 'Import recipe' },
  ]
  const base = fileName(candidate?.name ?? 'merge')

  function runImport() {
    void importing.run(async () => {
      await importMergeRecipe({ data: { id: experimentId, text } })
      refreshMerge(queryClient)
      setDone(true)
    })
  }

  return <Modal open={open} onOpenChange={(next) => { if (!next) onClose() }} title={candidate && tab !== 'import' ? `Export ${candidate.name}` : 'Import a recipe'} width="lg"
    description="Share a recipe as text, or bring one in. The sources travel by name and hash; the weights stay in your library.">
    <div className="space-y-3" data-merge="export-dialog">
      {options.length > 1 ? <Segmented label="What to exchange" value={tab} options={options} onChange={setTab} /> : null}
      {tab === 'recipe' || tab === 'workflow'
        ? exported
          ? tab === 'recipe'
            ? <ExportedText text={exported.recipe} file={`${base}.recipe.json`} hint="The recipe with each source’s name, record and sha256. Import it on another install, or keep it as a backup." />
            : <ExportedText text={exported.workflow} file={`${base}.workflow.json`} hint="The ComfyUI API graph with the merge in it. Paste it into ComfyUI (Ctrl/⌘+V) or load the file; it needs the model_merge nodes." />
          : exporting.error
            ? <p role="alert" className="text-small text-destructive">{exporting.error}</p>
            : <div className="space-y-2" aria-busy="true"><div className="h-4 w-2/3 animate-pulse rounded bg-muted" /><div className="h-56 animate-pulse rounded bg-muted" /></div>
        : <div className="space-y-2">
          <p className="text-small text-muted-foreground">Paste a recipe exported from Merge Exp. It becomes the working recipe; sources the library has are added by hash, then name.</p>
          <Textarea value={text} onChange={(event) => { setText(event.target.value); setDone(false) }} rows={14} spellCheck={false} placeholder='{ "recipe": { … }, "sources": [ … ] }' aria-label="Recipe text" className="font-mono text-[11px] leading-snug" />
          {importing.error ? <p role="alert" className="text-small text-destructive">{importing.error}</p> : null}
          {done ? <p role="status" className="text-small text-primary">Imported. Open Build to see it.</p> : null}
          {!text.trim() && !done ? <EmptyState variant="inline" title="Nothing pasted yet." /> : null}
          <div className="flex items-center gap-2">
            <Button type="button" size="sm" disabled={!text.trim() || importing.busy} onClick={runImport}><Upload className="size-3.5" />{importing.busy ? 'Importing…' : 'Import'}</Button>
            <Button type="button" variant="outline" size="sm" onClick={onClose}>{done ? 'Close' : 'Cancel'}</Button>
          </div>
        </div>}
    </div>
  </Modal>
}
