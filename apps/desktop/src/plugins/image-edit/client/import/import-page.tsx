import { useQuery } from '@tanstack/react-query'
import { FolderOpen, Gavel, ImagePlus, LoaderCircle, RotateCcw, Square, Trash2, X } from 'lucide-react'
import { type DragEvent, useCallback, useMemo, useRef, useState } from 'react'
import { useGridSelection } from '~/components/gallery/virtual-grid'
import { startPictureDrag } from '~/components/pictures/drag'
import { openPictureWindow, pictureWindowSize } from '~/components/pictures/viewer'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Tabs, type TabItem } from '~/components/ui/tabs'
import { errorMessage, plural } from '~/lib/format'
import { rejudgePicture } from '~/lib/pictures/api'
import { isFileDrag } from '~/lib/pictures/drag'
import { usePluginHost, usePluginRemembered } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { ImportStatus, ImportSummary } from '~/plugins/image-edit/contracts/import'
import { countByStatus, filterImports, importFolders } from '~/plugins/image-edit/domain/import'
import { cancelImportWork, importsQuery, removeImports, retryImports } from './api'
import { draggedImport } from './dragged'
import { filesOfDrop, filesOfInput, type PickedFile } from './files'
import { importKey, ImportGrid } from './import-grid'
import { ImportViewer } from './import-viewer'
import { throttle, uploadPictures, type UploadProgress, type UploadReport } from './upload'

const STATUS_TABS: { id: ImportStatus | 'all'; label: string }[] = [
  { id: 'all', label: 'All' }, { id: 'pending', label: 'Pending' }, { id: 'imported', label: 'Imported' }, { id: 'failed', label: 'Failed' },
]
const SHOWN_NOTES = 6
const PROGRESS_MS = 250

/** The folder and file inputs: `webkitdirectory` is not in React's types. */
const folderInput = { webkitdirectory: '', directory: '' } as Record<string, string>

/**
 * /image/import: the one place pictures from outside come in. Drop files or whole folders (or choose them); each is
 * decoded in the browser, scaled, uploaded and queued, then read by vision and the picture judge and marked Imported. The
 * gallery below is windowed, grouped by folder and status, and drags out to anything that takes pictures.
 */
export function ImportPage() {
  const host = usePluginHost()
  const policies = usePolicies()
  const view = useQuery(importsQuery)
  const pictures = view.data?.pictures
  const queue = view.data?.queue
  const [status, setStatus] = usePluginRemembered('import.status', 'all')
  const [folder, setFolder] = usePluginRemembered('import.folder')
  const [query, setQuery] = usePluginRemembered('import.query')
  const [sizeLabel, setSizeLabel] = usePluginRemembered('import.size', policies.ui.gallery.defaultSize)
  const [over, setOver] = useState(false)
  const [progress, setProgress] = useState<UploadProgress | null>(null)
  const [report, setReport] = useState<UploadReport | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const [doomed, setDoomed] = useState<readonly string[] | null>(null)
  const abort = useRef<AbortController | null>(null)
  const depth = useRef(0)

  const all = useMemo(() => pictures ?? [], [pictures])
  const tab = STATUS_TABS.some((item) => item.id === status) ? status as ImportStatus | 'all' : 'all'
  const filtered = useMemo(() => filterImports(all, { status: tab, folder: folder || null, query }), [all, tab, folder, query])
  const counts = useMemo(() => countByStatus(all), [all])
  const folders = useMemo(() => importFolders(all), [all])
  const edge = (policies.ui.gallery.sizes.find((item) => item.label === sizeLabel) ?? policies.ui.gallery.sizes[0]!).edge

  const selection = useGridSelection({ items: filtered, getKey: importKey })
  const { selected, select: onSelect, clear, selectAll, set: setSelection } = selection
  const statusItems = useMemo<TabItem<ImportStatus | 'all'>[]>(() => STATUS_TABS.map((item) => ({ id: item.id, label: item.label, badge: counts[item.id] })), [counts])

  // the newest values for callbacks that must keep their identity
  const latest = useRef({ all, filtered, selected })
  latest.current = { all, filtered, selected }

  const run = useCallback(async (picked: PickedFile[]) => {
    if (!picked.length || abort.current) return
    const controller = abort.current = new AbortController()
    setReport(null)
    setProblem(null)
    const known = new Map(latest.current.all.map((item) => [item.sha256, item.name]))
    // progress is shown a few times a second, whatever the speed of the files
    const shown = throttle(setProgress, PROGRESS_MS)
    try {
      const result = await uploadPictures(picked, {
        limits: policies.import, concurrency: policies.import.concurrency, known: (sha) => known.get(sha), onProgress: shown.push, signal: controller.signal,
      })
      setReport(result)
    } catch (cause) {
      setProblem(errorMessage(cause))
    } finally {
      shown.flush()
      abort.current = null
      setProgress(null)
    }
  }, [policies.import])

  const onDrop = (event: DragEvent) => {
    if (!isFileDrag(event)) return
    event.preventDefault()
    depth.current = 0
    setOver(false)
    void filesOfDrop(event.dataTransfer).then(run)
  }
  const dragEnter = (event: DragEvent) => { if (isFileDrag(event)) { event.preventDefault(); depth.current++; setOver(true) } }
  const dragLeave = (event: DragEvent) => { if (isFileDrag(event) && --depth.current <= 0) { depth.current = 0; setOver(false) } }
  const dragOver = (event: DragEvent) => { if (isFileDrag(event)) { event.preventDefault(); event.dataTransfer.dropEffect = 'copy' } }

  const act = useCallback(async (work: () => Promise<unknown>) => {
    try { setProblem(null); await work() } catch (cause) { setProblem(errorMessage(cause)) }
  }, [])
  const retry = useCallback((ids: readonly string[]) => void act(() => retryImports({ data: { ids: [...ids] } })), [act])
  const askRemove = useCallback((ids: readonly string[]) => setDoomed(ids), [])
  // the judge again, one picture after another (a judge set after these came in, or a better one); each tile follows its record's event
  const [judging, setJudging] = useState(false)
  const judge = useCallback((ids: readonly string[]) => {
    setJudging(true)
    void act(async () => { for (const id of ids) await rejudgePicture({ data: { source: 'import', ref: id } }) }).finally(() => setJudging(false))
  }, [act])
  const stop = () => { abort.current?.abort(); void act(() => cancelImportWork({ data: {} })) }

  const open = useCallback((id: string) => {
    const ids = latest.current.filtered.map((item) => item.id)
    const name = latest.current.filtered.find((item) => item.id === id)?.name ?? 'Picture'
    openPictureWindow(host, {
      id: 'import-viewer', title: name, group: 'import-viewer', size: pictureWindowSize(policies),
      content: <ImportViewer ids={ids} start={id} onRetry={(one) => retry([one])} onRemove={(one) => askRemove([one])} />,
    })
  }, [host, policies, retry, askRemove])

  const onDragStart = useCallback((id: string, event: DragEvent) => {
    const { all: list, selected: chosen } = latest.current
    const byId = new Map(list.map((item) => [item.id, item]))
    const ids = chosen.has(id) ? [...chosen] : [id]
    const items = ids.map((one) => byId.get(one)).filter((item): item is ImportSummary => item?.status === 'imported')
    if (items.length) startPictureDrag(event, items.map((item) => draggedImport(item)))
    else event.preventDefault()
  }, [])

  const dismissProblem = useCallback(() => setProblem(null), [])
  const busy = progress !== null
  const working = (queue?.waiting ?? 0) + (queue?.running ?? 0) > 0
  const selectedFailed = [...selected].filter((id) => latest.current.all.find((item) => item.id === id)?.status === 'failed')

  return <div className="relative flex h-full min-h-0 flex-col" data-file-drop onDragEnter={dragEnter} onDragLeave={dragLeave} onDragOver={dragOver} onDrop={onDrop}>
    <header className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-2 border-b border-border px-4 py-2">
      <h1 className="font-serif text-ui font-semibold">Import</h1>
      <Tabs ariaLabel="Status" variant="segmented" value={tab} items={statusItems} onChange={setStatus} />
      <Select aria-label="Folder" value={folder} onChange={(event) => setFolder(event.target.value)} containerClassName="w-52" className="h-7 text-small">
        <option value="">All folders</option>
        {folders.map((item) => <option key={item.folder} value={item.folder}>{item.folder} ({item.count})</option>)}
      </Select>
      <Input aria-label="Search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Name, folder, caption, tags" className="h-7 w-56 text-small" />
      <span className="flex-1" />
      {selected.size
        ? <span className="flex items-center gap-1">
            <span className="text-small text-muted-foreground tabular-nums">{selected.size} selected</span>
            {selectedFailed.length ? <Button size="sm" variant="outline" onClick={() => retry(selectedFailed)}><RotateCcw className="size-3.5" />Retry</Button> : null}
            <Button size="sm" variant="outline" disabled={judging} title="Have the picture judge describe the selected pictures again" onClick={() => judge([...selected])}>{judging ? <LoaderCircle className="size-3.5 animate-spin" /> : <Gavel className="size-3.5" />}Judge</Button>
            <Button size="sm" variant="outline" className="text-destructive" onClick={() => askRemove([...selected])}><Trash2 className="size-3.5" />Delete</Button>
            <Button size="icon-sm" variant="ghost" aria-label="Clear selection" onClick={clear}><X className="size-4" /></Button>
          </span>
        : <Button size="sm" variant="ghost" disabled={!filtered.length} onClick={selectAll}>Select all</Button>}
      <span className="flex items-center gap-0.5" role="group" aria-label="Tile size">
        {policies.ui.gallery.sizes.map((item) => <button key={item.label} type="button" aria-pressed={item.label === sizeLabel} onClick={() => setSizeLabel(item.label)} title={`${item.label} tiles`}
          className={cn('h-7 min-w-6 rounded px-1 text-small', item.label === sizeLabel ? 'bg-accent text-foreground' : 'text-muted-foreground hover:bg-muted')}>{item.label}</button>)}
      </span>
    </header>

    <div className={cn('mx-4 mt-3 flex shrink-0 flex-wrap items-center gap-3 rounded-xl border-2 border-dashed px-4 py-3 transition-colors', over ? 'border-primary bg-primary/10' : 'border-border bg-muted/30')}>
      <ImagePlus className="size-6 shrink-0 text-muted-foreground" />
      <div className="min-w-48 flex-1">
        <p className="text-ui font-medium">Drop pictures or whole folders here</p>
        <p className="text-small text-muted-foreground">PNG, JPEG, WebP, GIF, BMP or AVIF. Each is read by vision and the picture judge before it counts as imported. Duplicates are skipped.</p>
      </div>
      <input id="import-files" type="file" multiple accept="image/*" hidden onChange={(event) => { void run(filesOfInput(event.target.files)); event.target.value = '' }} />
      <input id="import-folder" type="file" multiple hidden {...folderInput} onChange={(event) => { void run(filesOfInput(event.target.files)); event.target.value = '' }} />
      <Button size="sm" disabled={busy} onClick={() => document.getElementById('import-files')?.click()}><ImagePlus className="size-3.5" />Choose files</Button>
      <Button size="sm" variant="outline" disabled={busy} onClick={() => document.getElementById('import-folder')?.click()}><FolderOpen className="size-3.5" />Choose folder</Button>
    </div>

    {progress || working || problem || report
      ? <div className="mx-4 mt-2 flex shrink-0 flex-col gap-1 text-small" role="status">
          {progress
            ? <span className="flex items-center gap-2 text-primary"><LoaderCircle className="size-3.5 animate-spin" />
                Uploading {Math.min(progress.done + 1, progress.total)} of {progress.total}
                {progress.duplicates ? ` · ${plural(progress.duplicates, 'duplicate')} skipped` : ''}{progress.skipped ? ` · ${progress.skipped} not imported` : ''}</span>
            : null}
          {working
            ? <span className="flex items-center gap-2 text-muted-foreground"><LoaderCircle className="size-3.5 animate-spin" />Reading pictures: {queue!.running} now, {queue!.waiting} waiting
                <button type="button" onClick={stop} className="flex items-center gap-1 rounded px-1.5 text-primary hover:bg-primary/10"><Square className="size-2.5 fill-current" />Stop</button></span>
            : null}
          <ErrorLine variant="banner" message={problem} onClear={dismissProblem} />
          {report && (report.duplicates.length || report.skipped.length)
            ? <div className="flex items-start gap-2 rounded-md border border-border bg-card p-2">
                <ul className="min-w-0 flex-1 space-y-0.5">
                  {report.duplicates.slice(0, SHOWN_NOTES).map((item, index) => <li key={`d${index}`} className="truncate text-muted-foreground">Skipped {item.name}: the same picture as {item.of}.</li>)}
                  {report.skipped.slice(0, SHOWN_NOTES).map((item, index) => <li key={`s${index}`} className="truncate text-destructive">{item.name}: {item.reason}</li>)}
                  {report.duplicates.length + report.skipped.length > SHOWN_NOTES * 2 ? <li className="text-muted-foreground">and more.</li> : null}
                </ul>
                <Button size="icon-sm" variant="ghost" aria-label="Dismiss" onClick={() => setReport(null)}><X className="size-4" /></Button>
              </div>
            : null}
        </div>
      : null}

    <ImportGrid
      items={filtered} edge={edge} selected={selected} onSelect={onSelect} onOpen={open} onSelectAll={selectAll} onClear={clear}
      onDelete={askRemove} onRetry={(id) => retry([id])} onDragStart={onDragStart}
      empty={view.isPending ? <LoadingLine what="pictures" className="justify-center p-8" />
        : <EmptyState variant="inline" title={all.length ? 'Nothing matches these filters.' : 'No pictures yet. Drop some above.'} className="m-4 text-center" />}
    />
    {over ? <div aria-hidden className="pointer-events-none absolute inset-2 z-30 flex items-center justify-center rounded-xl border-2 border-dashed border-primary bg-background/70 text-ui font-medium text-primary">Drop to import</div> : null}

    <ConfirmDialog open={doomed !== null} onOpenChange={(next) => { if (!next) setDoomed(null) }} destructive confirmLabel="Remove"
      title={doomed && doomed.length > 1 ? `Remove ${doomed.length} pictures?` : 'Remove this picture?'}
      description="They leave Image › Import. Copies already made elsewhere stay."
      onConfirm={async () => {
        const ids = doomed ?? []
        await removeImports({ data: { ids: [...ids] } })
        setSelection([...latest.current.selected].filter((id) => !ids.includes(id)))
        setDoomed(null)
      }} />
  </div>
}
