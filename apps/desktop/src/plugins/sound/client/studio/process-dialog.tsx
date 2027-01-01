import { useQueryClient } from '@tanstack/react-query'
import { ArrowDown, ArrowUp, Combine, Plus, Sliders, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { useAction } from '~/lib/hooks/use-action'
import {
  SOUND_EXPORT_FORMATS, SOUND_NORMALIZE_MODES,
  type SoundClipSummary, type SoundExportFormat, type SoundNormalize,
} from '../../contracts/types'
import { SOUND_BOUNDS } from '../../domain/validation'
import { processSoundClip, stitchSoundClips } from '../api'
import { invalidateSoundAll } from '../queries'

/** Non-destructive audio post-processing & export dialog (creates a new derived clip, never mutates the source). */
export function ProcessClipDialog({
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

  const [label, setLabel] = useState('')
  const [trimStart, setTrimStart] = useState<number | null>(0)
  const [trimEnd, setTrimEnd] = useState<number | null>(null)
  const [normalize, setNormalize] = useState<SoundNormalize>('lufs-16')
  const [trimSilence, setTrimSilence] = useState(false)
  const [speed, setSpeed] = useState(1.0)
  const [fadeInMs, setFadeInMs] = useState(0)
  const [fadeOutMs, setFadeOutMs] = useState(0)
  const [exportFormat, setExportFormat] = useState<SoundExportFormat>('wav')

  useEffect(() => {
    if (!open) {
      hydratedClipIdRef.current = null
      return
    }
    if (clip && hydratedClipIdRef.current !== clip.id) {
      hydratedClipIdRef.current = clip.id
      setLabel(`${clip.label} (processed)`)
      setTrimStart(0)
      setTrimEnd(Number(clip.seconds.toFixed(2)))
      setNormalize('lufs-16')
      setTrimSilence(false)
      setSpeed(1.0)
      setFadeInMs(0)
      setFadeOutMs(0)
      setExportFormat('wav')
      clear()
    }
  }, [open, clip, clear])

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    if (!clip) return
    const result = await run(() => processSoundClip({
      data: {
        sessionId,
        clipId: clip.id,
        label: label.trim() || undefined,
        trimStartSec: trimStart && trimStart > 0 ? trimStart : undefined,
        trimEndSec: trimEnd !== null && trimEnd < clip.seconds ? trimEnd : undefined,
        postprocess: { normalize, trimSilence, speed, fadeInMs, fadeOutMs, exportFormat },
      },
    }))
    if (!result) return
    invalidateSoundAll(qc, sessionId)
    onOpenChange(false)
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title="Post-process & export clip"
      description="Non-destructive FFmpeg mastering on CPU: trim, loudness normalize, adjust tempo, fade, and export."
      icon={Sliders}
      width="md"
    >
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel="Create processed clip" busy={busy} error={error}>
        <label className="block space-y-1">
          <span className="text-small font-medium">New clip label</span>
          <Input data-autofocus value={label} onChange={(e) => setLabel(e.target.value)} />
        </label>

        <div className="grid grid-cols-2 gap-3">
          <label className="space-y-1 text-small">
            <span className="font-medium">Trim start (s)</span>
            <NumberBox ariaLabel="Trim start" value={trimStart} allowEmpty min={0} max={clip?.seconds ?? 600} step={0.1} onCommit={setTrimStart} className="w-full" />
          </label>
          <label className="space-y-1 text-small">
            <span className="font-medium">Trim end (s)</span>
            <NumberBox ariaLabel="Trim end" value={trimEnd} allowEmpty min={0} max={clip?.seconds ?? 600} step={0.1} onCommit={setTrimEnd} className="w-full" />
          </label>
          <label className="space-y-1 text-small">
            <span className="font-medium">Loudness</span>
            <Select value={normalize} onChange={(e) => setNormalize(e.target.value as SoundNormalize)}>
              {SOUND_NORMALIZE_MODES.map((m) => <option key={m} value={m}>{m}</option>)}
            </Select>
          </label>
          <label className="space-y-1 text-small">
            <span className="font-medium">Export format</span>
            <Select value={exportFormat} onChange={(e) => setExportFormat(e.target.value as SoundExportFormat)}>
              {SOUND_EXPORT_FORMATS.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
            </Select>
          </label>
        </div>

        <div className="grid grid-cols-3 gap-3">
          <label className="space-y-1 text-small">
            <span className="font-medium">Speed</span>
            <NumberBox ariaLabel="Speed" value={speed} min={SOUND_BOUNDS.speed.min} max={SOUND_BOUNDS.speed.max} step={0.05} unit="×" onCommit={setSpeed} className="w-full" />
          </label>
          <label className="space-y-1 text-small">
            <span className="font-medium">Fade in</span>
            <NumberBox ariaLabel="Fade in ms" value={fadeInMs} min={0} max={SOUND_BOUNDS.fadeMs.max} integer unit="ms" onCommit={setFadeInMs} className="w-full" />
          </label>
          <label className="space-y-1 text-small">
            <span className="font-medium">Fade out</span>
            <NumberBox ariaLabel="Fade out ms" value={fadeOutMs} min={0} max={SOUND_BOUNDS.fadeMs.max} integer unit="ms" onCommit={setFadeOutMs} className="w-full" />
          </label>
        </div>

        <div className="flex items-center justify-between rounded-md border border-border px-3 py-2">
          <span className="text-small">Auto-trim leading/trailing silence</span>
          <Switch checked={trimSilence} onCheckedChange={setTrimSilence} />
        </div>
      </ModalForm>
    </Modal>
  )
}

type StitchRow = { clipId: string; pauseAfterMs: number; gainDb: number }

/** Multi-clip audio stitching dialog with reorder, per-clip pause/gain, crossfade, normalize & export. */
export function StitchClipsDialog({
  open,
  onOpenChange,
  sessionId,
  clips,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  sessionId: string
  clips: readonly SoundClipSummary[]
}) {
  const qc = useQueryClient()
  const { run, busy, error, clear } = useAction()
  const hydratedRef = useRef(false)
  const [label, setLabel] = useState('')
  const [rows, setRows] = useState<StitchRow[]>([])
  const [crossfadeMs, setCrossfadeMs] = useState(0)
  const [normalize, setNormalize] = useState<SoundNormalize>('lufs-16')
  const [exportFormat, setExportFormat] = useState<SoundExportFormat>('wav')

  useEffect(() => {
    if (!open) {
      hydratedRef.current = false
      return
    }
    if (!hydratedRef.current) {
      hydratedRef.current = true
      const kept = clips.filter((c) => c.kept)
      const initial = (kept.length >= 2 ? kept : clips.slice(0, 4)).slice().reverse()
      setRows(initial.map((c) => ({ clipId: c.id, pauseAfterMs: 300, gainDb: 0 })))
      setLabel(`Stitched sequence (${initial.length} clips)`)
      setCrossfadeMs(0)
      setNormalize('lufs-16')
      setExportFormat('wav')
      clear()
    }
  }, [open, clips, clear])

  function move(index: number, delta: -1 | 1) {
    setRows((prev) => {
      const target = index + delta
      if (target < 0 || target >= prev.length) return prev
      const next = [...prev]
      const [item] = next.splice(index, 1)
      next.splice(target, 0, item!)
      return next
    })
  }

  function addClip() {
    const first = clips[0]
    if (!first) return
    setRows((prev) => [...prev, { clipId: first.id, pauseAfterMs: 300, gainDb: 0 }])
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    if (!rows.length) return
    const result = await run(() => stitchSoundClips({
      data: {
        sessionId,
        label: label.trim() || undefined,
        clips: rows,
        crossfadeMs,
        postprocess: { normalize, exportFormat },
      },
    }))
    if (!result) return
    invalidateSoundAll(qc, sessionId)
    onOpenChange(false)
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title="Stitch clips into sequence"
      description="Combine multiple takes into one seamless track with custom pauses, gain trim, crossfades, and broadcast mastering."
      icon={Combine}
      width="lg"
    >
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel={`Stitch ${rows.length} clip${rows.length === 1 ? '' : 's'}`} busy={busy} disabled={!rows.length} error={error}>
        <label className="block space-y-1">
          <span className="text-small font-medium">Output clip label</span>
          <Input value={label} onChange={(e) => setLabel(e.target.value)} />
        </label>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-small font-medium">Sequence order</span>
            <Button type="button" size="xs" variant="outline" onClick={addClip} disabled={!clips.length}>
              <Plus className="size-3" /> Add clip
            </Button>
          </div>
          {rows.map((row, idx) => (
            <div key={idx} className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-card p-2">
              <span className="w-5 text-center font-mono text-[11px] text-muted-foreground">{idx + 1}</span>
              <Select
                containerClassName="min-w-[12rem] flex-1"
                value={row.clipId}
                onChange={(e) => setRows((prev) => prev.map((r, i) => i === idx ? { ...r, clipId: e.target.value } : r))}
              >
                {clips.map((c) => <option key={c.id} value={c.id}>{c.label} ({c.seconds.toFixed(1)}s)</option>)}
              </Select>
              <label className="flex items-center gap-1 text-[11px] text-muted-foreground">
                Pause
                <NumberBox ariaLabel="Pause ms" value={row.pauseAfterMs} min={0} max={10000} integer unit="ms" className="w-16"
                  onCommit={(v) => setRows((prev) => prev.map((r, i) => i === idx ? { ...r, pauseAfterMs: v } : r))} />
              </label>
              <label className="flex items-center gap-1 text-[11px] text-muted-foreground">
                Gain
                <NumberBox ariaLabel="Gain dB" value={row.gainDb} min={-24} max={18} step={0.5} unit="dB" className="w-14"
                  onCommit={(v) => setRows((prev) => prev.map((r, i) => i === idx ? { ...r, gainDb: v } : r))} />
              </label>
              <div className="flex items-center gap-0.5">
                <Button type="button" size="icon-sm" variant="ghost" aria-label="Move up" disabled={idx === 0} onClick={() => move(idx, -1)}><ArrowUp className="size-3" /></Button>
                <Button type="button" size="icon-sm" variant="ghost" aria-label="Move down" disabled={idx === rows.length - 1} onClick={() => move(idx, 1)}><ArrowDown className="size-3" /></Button>
                <Button type="button" size="icon-sm" variant="ghost" aria-label="Remove" onClick={() => setRows((prev) => prev.filter((_, i) => i !== idx))}><Trash2 className="size-3 text-muted-foreground" /></Button>
              </div>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-3 gap-3">
          <label className="space-y-1 text-small">
            <span className="font-medium">Crossfade</span>
            <NumberBox ariaLabel="Crossfade ms" value={crossfadeMs} min={0} max={SOUND_BOUNDS.crossfadeMs.max} integer unit="ms" onCommit={setCrossfadeMs} className="w-full" />
          </label>
          <label className="space-y-1 text-small">
            <span className="font-medium">Mastering</span>
            <Select value={normalize} onChange={(e) => setNormalize(e.target.value as SoundNormalize)}>
              {SOUND_NORMALIZE_MODES.map((m) => <option key={m} value={m}>{m}</option>)}
            </Select>
          </label>
          <label className="space-y-1 text-small">
            <span className="font-medium">Export</span>
            <Select value={exportFormat} onChange={(e) => setExportFormat(e.target.value as SoundExportFormat)}>
              {SOUND_EXPORT_FORMATS.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
            </Select>
          </label>
        </div>
      </ModalForm>
    </Modal>
  )
}
