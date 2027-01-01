import { useQuery } from '@tanstack/react-query'
import { LoaderCircle, RotateCcw, Square, TriangleAlert } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { errorMessage, plural } from '~/lib/format'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import type { ImageJob } from '~/lib/image-runs/types'
import { usePolicies } from '~/lib/policies/context'
import { PictureDropZone } from '~/components/pictures/drag'
import type { DraggedPicture } from '~/lib/pictures/types'
import { refsOf } from '~/plugins/image-edit/client/add-from-imports'
import { detailVersionRef } from '~/plugins/image-edit/contracts/picture'
import {
  addDetailPictures, cancelDetailWork, detailSessionQuery, renameDetailSession, retryDetailVersion, runDetailWork, undoDetailMain,
} from '~/plugins/image-edit/client/detail-api'
import type { DetailRequest } from '~/plugins/image-edit/contracts/detail'
import { InstructionBar } from './instruction-bar'
import { MainViewer } from './main-viewer'
import { ReferencesShelf } from './references-shelf'
import { useDetailState } from './session-state'
import { VersionStrip } from './version-strip'

const NO_JOBS: ReadonlyMap<string, ImageJob> = new Map()

/** The session's own versions: dropping one back onto the main picture does nothing (Make main does that). */
const MAIN_SOURCES = ['detail-version']

/** The center of /image/edit/detail/$sessionId: the main picture, its instruction, its history and its references. */
export function DetailSessionPage({ params }: { params: Record<string, string> }) {
  const sessionId = params.sessionId ?? ''
  const policies = usePolicies()
  const result = useQuery({ ...detailSessionQuery(sessionId), enabled: Boolean(sessionId) })
  const state = useDetailState(sessionId)
  // the state object is new every render: effects and callbacks depend on its fields
  const { selected: selectedId, setSelected, shelf, setShelf } = state
  const toggleShelf = useCallback(() => setShelf(!shelf), [shelf, setShelf])
  const data = result.data
  const session = data?.session
  const queue = data?.queue

  const [text, setText] = useState('')
  const area = useRef<HTMLTextAreaElement | null>(null)
  const [bringing, setBringing] = useState(false)
  const [running, setRunning] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const [pendingMain, setPendingMain] = useState<DraggedPicture[] | null>(null)
  const [name, setName] = useState('')
  useEffect(() => setName(session?.name ?? ''), [session?.name])

  const { refetch } = result
  const refresh = useCallback(() => { void refetch() }, [refetch])
  const clearProblem = useCallback(() => setProblem(null), [])

  // newest first
  const versions = useMemo(() => session ? [...session.versions].sort((a, b) => b.createdAt - a.createdAt) : [], [session])
  const shown = session
    ? session.versions.find((item) => item.id === selectedId) ?? session.versions.find((item) => item.id === session.main) ?? versions[0] ?? null
    : null
  // when the main picture changes (the agent's edit, an undo) and the view was on the old one, it follows the new one
  const lastMain = useRef(session?.main ?? null)
  useEffect(() => {
    const main = session?.main ?? null
    if (main === lastMain.current) return
    const was = lastMain.current
    lastMain.current = main
    if (main && (!selectedId || selectedId === was)) setSelected(main)
  }, [session?.main, selectedId, setSelected])
  const jobs = useMemo(() => {
    const live = queue?.running.filter((item) => item.job)
    return live?.length ? new Map(live.map((item) => [item.versionId, item.job!] as const)) : NO_JOBS
  }, [queue?.running])
  const failed = useMemo(() => session?.versions.filter((item) => item.status === 'failed') ?? [], [session?.versions])

  // pictures dropped or chosen come in as copies: the first is the main picture when `role` says so, the rest references
  const bring = useCallback(async (pictures: DraggedPicture[], role: 'main' | 'reference') => {
    if (!pictures.length) return
    setProblem(null)
    setBringing(true)
    try {
      await addDetailPictures({ data: { sessionId, pictures: refsOf(pictures), role } })
    } catch (cause) {
      setProblem(errorMessage(cause))
    } finally {
      setBringing(false)
      refresh()
    }
  }, [sessionId, refresh])
  // a drop on the main picture replaces it, so it asks first when there is one (read through a ref: the handler keeps its identity)
  const hasMain = useRef(false)
  hasMain.current = Boolean(session?.main)
  const dropMain = useCallback((pictures: DraggedPicture[]) => { if (hasMain.current) setPendingMain(pictures); else void bring(pictures, 'main') }, [bring])
  const dropShelf = useCallback((pictures: DraggedPicture[]) => { void bring(pictures, 'reference') }, [bring])
  const addToShelf = dropShelf
  const dismissMain = useCallback((open: boolean) => { if (!open) setPendingMain(null) }, [])
  const pendingRef = useRef<DraggedPicture[] | null>(null)
  pendingRef.current = pendingMain
  const confirmMain = useCallback(() => { const pictures = pendingRef.current; setPendingMain(null); if (pictures) void bring(pictures, 'main') }, [bring])

  async function run(request: DetailRequest, count: number, label?: string) {
    if (!shown || shown.status !== 'complete') return
    setProblem(null)
    setRunning(true)
    try {
      const { versionIds } = await runDetailWork({ data: { sessionId, from: shown.id, request, count, ...(label ? { label } : {}) } })
      if (versionIds[0]) setSelected(versionIds[0])
    } catch (cause) {
      setProblem(errorMessage(cause))
    } finally {
      setRunning(false)
      refresh()
    }
  }

  async function stop() {
    setStopping(true)
    try { await cancelDetailWork({ data: { sessionId } }) } catch (cause) { setProblem(errorMessage(cause)) } finally { setStopping(false); refresh() }
  }
  async function retryFailed() {
    try { await Promise.all(failed.map((item) => retryDetailVersion({ data: { sessionId, versionId: item.id } }))) } catch (cause) { setProblem(errorMessage(cause)) } finally { refresh() }
  }
  function rename() {
    const next = name.trim()
    if (!session || !next || next === session.name) { setName(session?.name ?? ''); return }
    renameDetailSession({ data: { sessionId, name: next } }).then(refresh, (cause) => { setName(session.name); setProblem(errorMessage(cause)) })
  }

  function insert(reference: string) {
    const tag = `{{${reference}}}`
    const element = area.current
    const start = element?.selectionStart ?? text.length
    const end = element?.selectionEnd ?? text.length
    const before = text.slice(0, start)
    const gap = before && !/\s$/.test(before) ? ' ' : ''
    setText(`${before}${gap}${tag}${text.slice(end)}`)
    requestAnimationFrame(() => { element?.focus(); const at = start + gap.length + tag.length; element?.setSelectionRange(at, at) })
  }

  // ←/→ step through the versions (newer is left), Ctrl+Z puts the main picture back
  const step = (event: KeyboardEvent, direction: -1 | 1) => {
    const index = versions.findIndex((item) => item.id === shown?.id)
    const next = versions[index + direction]
    if (next) { event.preventDefault(); setSelected(next.id) }
  }
  const undoMain = (event: KeyboardEvent) => {
    const main = session?.versions.find((item) => item.id === session.main)
    if (main?.parentId) { event.preventDefault(); undoDetailMain({ data: { sessionId } }).then(refresh, (cause) => setProblem(errorMessage(cause))) }
  }
  useHotkeys({ ArrowLeft: (event) => step(event, -1), ArrowRight: (event) => step(event, 1), 'Mod+z': undoMain })

  // the pane's details follow the main picture shown, once it is finished
  const shownId = shown?.status === 'complete' ? shown.id : ''
  const shownRef = useMemo(() => shownId ? detailVersionRef(sessionId, shownId) : null, [sessionId, shownId])

  if (result.error) {
    return <ErrorLine variant="page" message={errorMessage(result.error)} onRetry={refresh} />
  }
  if (!session || !queue) return result.isPending ? <LoadingLine what="session" className="p-8" /> : <EmptyState variant="inline" title="This session no longer exists." className="m-8" />

  const busy = queue.running.length + queue.queued
  return <div className="flex h-full min-h-0 flex-col">
    <header className="flex h-11 shrink-0 items-center gap-1.5 overflow-hidden border-b border-border px-2">
      <Input aria-label="Session name" title={session.name} value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} onBlur={rename}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') { setName(session.name); event.currentTarget.blur() } }}
        className="h-7 w-52 min-w-16 shrink border-transparent bg-transparent px-1.5 text-ui font-semibold shadow-none hover:border-input focus-visible:border-input" />
      <span className="min-w-0 flex-1 truncate text-small text-muted-foreground tabular-nums">{plural(session.versions.length, 'version')} · {plural(session.references.length, 'reference')}</span>
      {bringing ? <span role="status" className="flex shrink-0 items-center gap-1 text-small text-primary"><LoaderCircle className="size-3 animate-spin" />Adding pictures</span> : null}
      {busy
        ? <span role="status" className="flex h-7 shrink-0 items-center gap-1 rounded-md border border-primary/25 bg-primary/5 pr-0.5 pl-1.5 text-small text-primary">
            <LoaderCircle className="size-3 animate-spin" />
            <span className="tabular-nums" title={`${queue.running.length} running, ${queue.queued} waiting`}>{queue.running.length} running · {queue.queued} waiting</span>
            <button type="button" aria-label="Stop all work in this session" title="Stop all work in this session" disabled={stopping} onClick={() => void stop()}
              className="flex size-5 items-center justify-center rounded text-primary outline-none hover:bg-primary/10 focus-visible:bg-primary/10 disabled:opacity-50"><Square className="size-2.5 fill-current" /></button>
          </span>
        : null}
      {queue.failed
        ? <span className="flex h-7 shrink-0 items-center gap-1 rounded-md px-1.5 text-small text-destructive"><TriangleAlert className="size-3" />{queue.failed} failed
            {failed.length ? <Button size="xs" variant="ghost" className="text-destructive" onClick={() => void retryFailed()}><RotateCcw className="size-3" />Retry</Button> : null}</span>
        : null}
    </header>

    <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
        <PictureDropZone onDrop={dropMain} own={{ sources: MAIN_SOURCES, container: sessionId }} label={session.main ? 'Drop to set the main picture' : 'Drop the main picture'} className="min-h-0 flex-1">
          <MainViewer session={session} version={shown} job={shown ? jobs.get(shown.id) ?? null : null} compare={state.compare} onCompare={state.setCompare}
            working={versions.filter((item) => (item.status === 'queued' || item.status === 'running') && item.id !== shown?.id).map((item) => ({ version: item, job: jobs.get(item.id) ?? null }))} />
        </PictureDropZone>
        <ErrorLine variant="banner" message={problem} onClear={clearProblem} className="mx-2 mb-1" />
        <InstructionBar text={text} onText={setText} area={area} references={session.references} state={state} canRun={shown?.status === 'complete'} busy={running} onInsert={insert} onRun={run} />
        <VersionStrip session={session} versions={versions} selectedId={shown?.id ?? null} jobs={jobs} onSelect={setSelected} onChanged={refresh} />
      </div>
      <ReferencesShelf sessionId={sessionId} references={session.references} picture={shownRef} open={shelf} onToggle={toggleShelf} onAdd={addToShelf}
        onInsert={insert} onError={setProblem} onChanged={refresh} busy={bringing} />
    </div>

    <ConfirmDialog open={Boolean(pendingMain)} onOpenChange={dismissMain} title="Set a new main picture?"
      description="The dropped picture becomes the main picture. The current one stays in the history." confirmLabel="Set main picture"
      onConfirm={confirmMain} />
  </div>
}
