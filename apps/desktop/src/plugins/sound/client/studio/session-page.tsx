import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AudioLines, BookmarkPlus, CheckCheck, Combine, LoaderCircle, Mic, ScrollText, Search,
  SlidersHorizontal, Square, Upload, X,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Progress } from '~/components/ui/progress'
import { Textarea } from '~/components/ui/textarea'
import { errorMessage } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { PluginLink } from '~/lib/plugins/host/context'
import { SOUND_MAKE, soundFolderPage } from '../../contracts/paths'
import type { SoundClipSummary } from '../../contracts/types'
import { folderPath } from '../../domain/scopes'
import {
  cancelSoundRun, clipAudioUrl, deleteSoundClips, rerunSoundClip, reviewSoundClips,
  saveSoundVoiceFromClip, selectSoundClip, tokenizeSoundClip, updateSoundClip,
} from '../api'
import { audioPlayer, type AudioTrack } from '../audio-player'
import { SoundRulesDialog, SoundScopeSetupDialog } from '../library/dialogs'
import {
  invalidateSoundAll, soundEnginesQuery, soundLibraryQuery, soundLiveQuery, soundSessionQuery,
  soundVoicesQuery,
} from '../queries'
import { SoundClipCard } from './clip-card'
import { ClipInspectorModal } from './clip-inspector'
import { SoundComposer, type ComposerPrefill } from './composer'
import { MicUploadDialog } from './mic-upload-dialog'
import { ProcessClipDialog, StitchClipsDialog } from './process-dialog'
import { SoundTransportBar } from './transport-bar'

function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`
  return `${Math.round(bytes / 1024)} KB`
}

/** `/sound/make/$sessionId` — Full Sound › Make Studio session page. */
export function SoundSessionPage({ params }: { params: Record<string, string> }) {
  const sessionId = params.sessionId ?? ''
  const qc = useQueryClient()
  const sessionQuery = useQuery({ ...soundSessionQuery(sessionId), enabled: Boolean(sessionId) })
  const liveQuery = useQuery({ ...soundLiveQuery(sessionId), enabled: Boolean(sessionId) })
  const libraryQuery = useQuery(soundLibraryQuery())
  const enginesQuery = useQuery(soundEnginesQuery())
  const voicesQuery = useQuery(soundVoicesQuery())

  const [filter, setFilter] = useState<'all' | 'kept' | 'dialogue' | 'clone' | 'upload'>('all')
  const [search, setSearch] = useState('')
  const [setupOpen, setSetupOpen] = useState(false)
  const [rulesOpen, setRulesOpen] = useState(false)
  const [micOpen, setMicOpen] = useState(false)
  const [droppedFile, setDroppedFile] = useState<File | null>(null)
  const [draggingOver, setDraggingOver] = useState(false)
  const [stitchOpen, setStitchOpen] = useState(false)
  const [inspectClipId, setInspectClipId] = useState<string | null>(null)
  const [processClip, setProcessClip] = useState<SoundClipSummary | null>(null)
  const [saveVoiceClip, setSaveVoiceClip] = useState<SoundClipSummary | null>(null)
  const [prefill, setPrefill] = useState<ComposerPrefill | null>(null)
  const [reviewMode, setReviewMode] = useState(false)
  const [reviewMarks, setReviewMarks] = useState<Record<string, 'keep' | 'yeet'>>({})
  const [bannerError, setBannerError] = useState<string | null>(null)

  const reviewAction = useAction()
  const data = sessionQuery.data
  const live = liveQuery.data ?? data?.live ?? null
  const isRunning = Boolean(live?.running)
  const clips = data?.clips ?? []

  // Refresh session once a live job finishes
  useEffect(() => {
    if (live && !live.running && (live.phase === 'done' || live.phase === 'error' || live.phase === 'cancelled')) {
      invalidateSoundAll(qc, sessionId)
    }
  }, [live?.id, live?.phase, live?.running, qc, sessionId]) // eslint-disable-line react-hooks/exhaustive-deps

  const activeEngine = useMemo(() => {
    const engines = enginesQuery.data ?? []
    const id = data?.resolved.engine.value
    return engines.find((e) => e.id === id) ?? engines[0] ?? null
  }, [enginesQuery.data, data?.resolved.engine.value])

  const breadcrumbs = useMemo(
    () => (libraryQuery.data && data?.session.folder ? folderPath(libraryQuery.data, data.session.folder) : []),
    [libraryQuery.data, data?.session.folder],
  )

  const filteredClips = useMemo(() => {
    let list = clips
    if (filter === 'kept') list = list.filter((c) => c.kept)
    else if (filter === 'dialogue') list = list.filter((c) => c.operation === 'dialogue' || c.operation === 'stitch')
    else if (filter === 'clone') list = list.filter((c) => c.operation === 'clone' || c.operation === 'design-clone')
    else if (filter === 'upload') list = list.filter((c) => c.operation === 'upload' || c.operation === 'record')
    const q = search.trim().toLowerCase()
    if (q) {
      list = list.filter((c) =>
        c.label.toLowerCase().includes(q)
        || c.text.toLowerCase().includes(q)
        || c.speakerLabel.toLowerCase().includes(q)
        || c.tags.some((t) => t.toLowerCase().includes(q)))
    }
    return list
  }, [clips, filter, search])

  const queue: AudioTrack[] = useMemo(() => filteredClips.map((c) => ({
    id: `clip:${c.id}`,
    url: clipAudioUrl(c.sessionId, c.id),
    label: c.label,
    subtitle: `${c.speakerLabel} · ${c.operation}`,
    peaks: c.peaks,
    durationHint: c.seconds,
    downloadUrl: clipAudioUrl(c.sessionId, c.id, { download: true, name: `${c.label.replace(/[^A-Za-z0-9_-]/g, '_')}.wav` }),
  })), [filteredClips])

  // Keyboard shortcuts (Space to play/pause)
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null
      if (target && (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable)) return
      if (event.code === 'Space' && !event.metaKey && !event.ctrlKey && !event.altKey) {
        if (audioPlayer.getSnapshot().track) {
          event.preventDefault()
          audioPlayer.toggle()
        }
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const clearPrefill = useCallback(() => setPrefill(null), [])

  const handleSelect = useCallback((clipId: string) => {
    void selectSoundClip({ data: { sessionId, clipId } }).then(() => invalidateSoundAll(qc, sessionId)).catch(() => {})
  }, [qc, sessionId])

  const handleKeepToggle = useCallback(async (clip: SoundClipSummary) => {
    try {
      await updateSoundClip({ data: { sessionId, clipId: clip.id, patch: { kept: !clip.kept } } })
      invalidateSoundAll(qc, sessionId)
    } catch (err) {
      setBannerError(errorMessage(err))
    }
  }, [qc, sessionId])

  const handleReviewMark = useCallback((clipId: string, mark: 'keep' | 'yeet') => {
    setReviewMarks((prev) => {
      if (prev[clipId] === mark) {
        const next = { ...prev }
        delete next[clipId]
        return next
      }
      return { ...prev, [clipId]: mark }
    })
  }, [])

  async function applyReview() {
    const keep = Object.entries(reviewMarks).filter(([, m]) => m === 'keep').map(([id]) => id)
    const yeet = Object.entries(reviewMarks).filter(([, m]) => m === 'yeet').map(([id]) => id)
    if (!keep.length && !yeet.length) { setReviewMode(false); return }
    const res = await reviewAction.run(() => reviewSoundClips({ data: { sessionId, keep, yeet } }))
    if (res) {
      setReviewMarks({})
      setReviewMode(false)
      invalidateSoundAll(qc, sessionId)
    }
  }

  const handleCloneFrom = useCallback((clip: SoundClipSummary) => {
    setPrefill({ mode: 'clone', sourceClipId: clip.id, refText: clip.text })
  }, [])

  const handleRerun = useCallback(async (clipId: string, mode: 'variation' | 'replay') => {
    try {
      setBannerError(null)
      await rerunSoundClip({ data: { sessionId, clipId, mode } })
      invalidateSoundAll(qc, sessionId)
    } catch (err) {
      setBannerError(errorMessage(err))
    }
  }, [qc, sessionId])

  const handleTokenize = useCallback(async (clipId: string) => {
    try {
      setBannerError(null)
      await tokenizeSoundClip({ data: { sessionId, clipId } })
      invalidateSoundAll(qc, sessionId)
    } catch (err) {
      setBannerError(errorMessage(err))
    }
  }, [qc, sessionId])

  const handleDelete = useCallback(async (clipId: string) => {
    try {
      setBannerError(null)
      await deleteSoundClips({ data: { sessionId, clipIds: [clipId] } })
      invalidateSoundAll(qc, sessionId)
    } catch (err) {
      setBannerError(errorMessage(err))
    }
  }, [qc, sessionId])

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDraggingOver(false)
    const file = event.dataTransfer.files?.[0]
    if (file && (file.type.startsWith('audio/') || /\.(wav|mp3|flac|ogg|m4a|webm)$/i.test(file.name))) {
      setDroppedFile(file)
      setMicOpen(true)
    }
  }

  if (sessionQuery.isPending) {
    return <div className="p-6"><LoadingLine what="Sound session" /></div>
  }
  if (sessionQuery.error || !data) {
    return <ErrorLine variant="page" message={sessionQuery.error ? errorMessage(sessionQuery.error) : 'Sound session not found.'} onRetry={() => void sessionQuery.refetch()} />
  }

  const { session, resolved } = data
  const keepCount = Object.values(reviewMarks).filter((m) => m === 'keep').length
  const yeetCount = Object.values(reviewMarks).filter((m) => m === 'yeet').length

  return (
    <div
      className="relative flex h-full min-h-0 flex-col"
      onDragOver={(e) => { e.preventDefault(); setDraggingOver(true) }}
      onDragLeave={() => setDraggingOver(false)}
      onDrop={onDrop}
    >
      {draggingOver && (
        <div className="pointer-events-none absolute inset-3 z-40 flex flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed border-primary bg-background/90 backdrop-blur-xs">
          <Upload className="size-8 text-primary" />
          <p className="font-serif text-ui font-semibold">Drop audio to import as a clip or voice clone reference</p>
        </div>
      )}

      {/* Header bar */}
      <header className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border px-5 py-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
            <PluginLink href={SOUND_MAKE} className="hover:text-foreground">Sound › Make</PluginLink>
            {breadcrumbs.map((folder) => (
              <span key={folder.id} className="flex items-center gap-1.5">
                <span>/</span>
                <PluginLink href={soundFolderPage(folder.id)} className="hover:text-foreground">{folder.name}</PluginLink>
              </span>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="truncate font-serif text-heading font-semibold">{session.name}</h1>
            <Badge tone="accent">{resolved.engine.value} · {resolved.variant.value}</Badge>
            <Badge tone="muted">{clips.length} clip{clips.length === 1 ? '' : 's'}</Badge>
            {session.keptCount > 0 && <Badge tone="good">{session.keptCount} kept</Badge>}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button size="sm" variant="outline" onClick={() => { setDroppedFile(null); setMicOpen(true) }}>
            <Mic className="size-3.5" /> Record / Upload
          </Button>
          <Button size="sm" variant="outline" disabled={clips.length < 2} onClick={() => setStitchOpen(true)}>
            <Combine className="size-3.5" /> Stitch
          </Button>
          <Button size="sm" variant={reviewMode ? 'default' : 'outline'} disabled={!clips.length} onClick={() => { setReviewMode((r) => !r); setReviewMarks({}) }}>
            <CheckCheck className="size-3.5" /> {reviewMode ? 'Exit review' : 'Review'}
          </Button>
          <Button size="sm" variant="outline" onClick={() => setSetupOpen(true)}>
            <SlidersHorizontal className="size-3.5" /> Setup
          </Button>
          <Button size="sm" variant="outline" onClick={() => setRulesOpen(true)}>
            <ScrollText className="size-3.5" /> Rules{resolved.activeRules.length ? ` (${resolved.activeRules.length})` : ''}
          </Button>
        </div>
      </header>

      {/* Live transparent run progress banner (Weightroom byte downloads + GPU stages + Cancel) */}
      {isRunning && live && (
        <div className="shrink-0 border-b border-border bg-primary/5 px-5 py-2.5">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-2 text-small">
              <LoaderCircle className="size-4 shrink-0 animate-spin text-primary" />
              <span className="truncate font-medium">{live.stage}</span>
              {live.progress && live.progress.max > 0 && (
                <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
                  {live.progress.unit === 'bytes'
                    ? `${formatBytes(live.progress.value)} / ${formatBytes(live.progress.max)}`
                    : `${Math.round((live.progress.value / live.progress.max) * 100)}%`}
                </span>
              )}
            </div>
            <Button size="xs" variant="outline" onClick={() => void cancelSoundRun({ data: { sessionId } })}>
              <Square className="size-3" /> Cancel
            </Button>
          </div>
          <Progress
            className="mt-2"
            size="sm"
            label={live.stage}
            fraction={live.progress && live.progress.max > 0 ? live.progress.value / live.progress.max : null}
          />
        </div>
      )}

      {/* Keep / Yeet review action bar */}
      {reviewMode && (
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border bg-muted/30 px-5 py-2 text-small">
          <span>Mark clips to <strong>Keep</strong> or <strong>Yeet</strong> (teaches Bit your vocal taste in this session).</span>
          <div className="flex items-center gap-2">
            <Badge tone="good">{keepCount} keep</Badge>
            <Badge tone="bad">{yeetCount} yeet</Badge>
            <Button size="xs" variant="ghost" onClick={() => { setReviewMarks({}); setReviewMode(false) }}>
              <X className="size-3" /> Cancel
            </Button>
            <Button size="xs" disabled={reviewAction.busy || (!keepCount && !yeetCount)} onClick={applyReview}>
              Apply review
            </Button>
          </div>
        </div>
      )}

      {/* Main scrolling workspace */}
      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4 space-y-4">
        {(bannerError || (live?.phase === 'error' && live.error)) && (
          <ErrorLine variant="banner" message={bannerError ?? live?.error} onClear={() => setBannerError(null)} />
        )}

        {activeEngine && (
          <SoundComposer
            sessionId={sessionId}
            engine={activeEngine}
            resolved={resolved}
            clips={clips}
            voices={voicesQuery.data ?? []}
            busyExternal={isRunning}
            prefill={prefill}
            onPrefillApplied={clearPrefill}
          />
        )}

        {/* Filter / Search strip */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap gap-1">
            {([
              ['all', `All (${clips.length})`],
              ['kept', `Kept (${clips.filter((c) => c.kept).length})`],
              ['dialogue', 'Dialogue & Stitch'],
              ['clone', 'Clones'],
              ['upload', 'Recorded / Uploaded'],
            ] as const).map(([id, label]) => (
              <Button key={id} size="xs" variant={filter === id ? 'secondary' : 'ghost'} onClick={() => setFilter(id)}>
                {label}
              </Button>
            ))}
          </div>
          <div className="relative ml-auto w-56">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Filter clips…" className="h-7 pl-8 text-small" />
          </div>
        </div>

        {/* Clip Feed */}
        {filteredClips.length === 0 ? (
          <EmptyState
            icon={AudioLines}
            title={clips.length === 0 ? 'No audio clips in this session yet' : 'No clips match this filter'}
          >
            {clips.length === 0
              ? 'Use the composer above, drag and drop an audio file, record your mic, or ask Bit on the right to design voices and direct takes.'
              : 'Clear your filter or search query to see every clip.'}
          </EmptyState>
        ) : (
          <div className="space-y-2.5 pb-4">
            {filteredClips.map((clip) => (
              <SoundClipCard
                key={clip.id}
                clip={clip}
                isCurrent={session.currentClipId === clip.id}
                reviewMode={reviewMode}
                reviewMark={reviewMarks[clip.id]}
                queue={queue}
                onSelect={handleSelect}
                onKeepToggle={handleKeepToggle}
                onReviewMark={handleReviewMark}
                onInspect={setInspectClipId}
                onCloneFrom={handleCloneFrom}
                onSaveVoice={setSaveVoiceClip}
                onProcess={setProcessClip}
                onRerun={handleRerun}
                onTokenize={handleTokenize}
                onDelete={handleDelete}
              />
            ))}
          </div>
        )}
      </div>

      <SoundTransportBar />

      {/* Modals */}
      <SoundScopeSetupDialog open={setupOpen} onOpenChange={setSetupOpen} target={{ kind: 'session', sessionId }} />
      <SoundRulesDialog open={rulesOpen} onOpenChange={setRulesOpen} target={{ kind: 'session', sessionId }} />
      <MicUploadDialog open={micOpen} onOpenChange={setMicOpen} target={{ kind: 'session', sessionId }} initialFile={droppedFile} />
      <StitchClipsDialog open={stitchOpen} onOpenChange={setStitchOpen} sessionId={sessionId} clips={clips} />
      <ProcessClipDialog open={Boolean(processClip)} onOpenChange={(o) => { if (!o) setProcessClip(null) }} sessionId={sessionId} clip={processClip} />
      <ClipInspectorModal open={Boolean(inspectClipId)} onOpenChange={(o) => { if (!o) setInspectClipId(null) }} sessionId={sessionId} clipId={inspectClipId} />
      <SaveVoiceFromClipDialog
        open={Boolean(saveVoiceClip)}
        onOpenChange={(o) => { if (!o) setSaveVoiceClip(null) }}
        sessionId={sessionId}
        clip={saveVoiceClip}
      />
    </div>
  )
}

function SaveVoiceFromClipDialog({
  open,
  onOpenChange,
  sessionId,
  clip,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  sessionId: string
  clip: SoundClipSummary | null
}) {
  const qc = useQueryClient()
  const { run, busy, error, clear } = useAction()
  const hydratedClipIdRef = useRef<string | null>(null)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [refText, setRefText] = useState('')

  useEffect(() => {
    if (!open) {
      hydratedClipIdRef.current = null
      return
    }
    if (clip && hydratedClipIdRef.current !== clip.id) {
      hydratedClipIdRef.current = clip.id
      setName(clip.speakerLabel && clip.speakerLabel !== 'Voice Design' ? clip.speakerLabel : clip.label)
      setDescription('')
      setRefText(clip.text)
      clear()
    }
  }, [open, clip, clear])

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    if (!clip) return
    const saved = await run(() => saveSoundVoiceFromClip({
      data: {
        sessionId,
        clipId: clip.id,
        name: name.trim(),
        description: description.trim() || undefined,
        refText: refText.trim() || undefined,
        language: clip.language,
      },
    }))
    if (!saved) return
    invalidateSoundAll(qc, sessionId)
    onOpenChange(false)
  }

  return (
    <Modal open={open} onOpenChange={onOpenChange} title="Save to Workspace Voice Bank" description="Reuse this voice across any Sound › Make session or multi-speaker dialogue." icon={BookmarkPlus} width="md">
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel="Save voice" busy={busy} disabled={!name.trim()} error={error}>
        <label className="block space-y-1">
          <span className="text-small font-medium">Voice name</span>
          <Input data-autofocus value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Captain Vane" />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Description (optional)</span>
          <Input value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Vocal timbre, character role, accent…" />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Exact spoken transcript (for full ICL voice cloning)</span>
          <Textarea rows={2} value={refText} onChange={(e) => setRefText(e.target.value)} />
        </label>
      </ModalForm>
    </Modal>
  )
}
