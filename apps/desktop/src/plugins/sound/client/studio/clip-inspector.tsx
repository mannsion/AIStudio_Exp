import { useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, Code2, Download, Pause, Play, Save, Sparkles } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Modal } from '~/components/ui/modal'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { cloneReferenceAdvisories } from '../../domain/validation'
import { clipAudioUrl, updateSoundClip } from '../api'
import { audioPlayer, formatAudioTime, useAudioPlayer } from '../audio-player'
import { invalidateSoundAll, soundClipQuery } from '../queries'
import { Waveform } from '../waveform'

/** Detailed Acoustic Inspector modal/drawer: real numbers, cues, recipe, editable notes, and hidden `{}` Raw JSON toggle. */
export function ClipInspectorModal({
  open,
  onOpenChange,
  sessionId,
  clipId,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  sessionId: string
  clipId: string | null
}) {
  const qc = useQueryClient()
  const clipQuery = useQuery({ ...soundClipQuery(sessionId, clipId ?? ''), enabled: open && Boolean(clipId) })
  const clip = clipQuery.data
  const player = useAudioPlayer()
  const { run, busy, error, clear } = useAction()
  const hydratedClipIdRef = useRef<string | null>(null)

  const [label, setLabel] = useState('')
  const [tagsText, setTagsText] = useState('')
  const [notes, setNotes] = useState('')
  const [showJson, setShowJson] = useState(false)

  useEffect(() => {
    if (!open) {
      hydratedClipIdRef.current = null
      return
    }
    if (clip && hydratedClipIdRef.current !== clip.id) {
      hydratedClipIdRef.current = clip.id
      setLabel(clip.label)
      setTagsText(clip.tags.join(', '))
      setNotes(clip.notes ?? '')
      setShowJson(false)
      clear()
    }
  }, [open, clip, clear])

  const trackId = clip ? `clip:${clip.id}` : ''
  const active = Boolean(clip && player.track?.id === trackId)
  const playing = active && player.playing
  const track = clip ? {
    id: trackId,
    url: clipAudioUrl(sessionId, clip.id),
    label: clip.label,
    subtitle: `${clip.speakerLabel} · ${clip.operation}`,
    peaks: clip.peaks,
    durationHint: clip.seconds,
    downloadUrl: clipAudioUrl(sessionId, clip.id, { download: true, name: `${clip.label.replace(/[^A-Za-z0-9_-]/g, '_')}.wav` }),
    cues: clip.cues,
  } : null

  const advisories = clip ? cloneReferenceAdvisories(clip.metrics) : []

  async function saveMeta() {
    if (!clip) return
    const updated = await run(() => updateSoundClip({
      data: {
        sessionId,
        clipId: clip.id,
        patch: {
          label: label.trim() || clip.label,
          tags: tagsText.split(',').map((t) => t.trim()).filter(Boolean),
          notes,
        },
      },
    }))
    if (updated) invalidateSoundAll(qc, sessionId)
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title={clip?.label ?? 'Inspect clip'}
      description={clip ? `${clip.operation} · ${clip.engine} ${clip.variant} · ${clip.speakerLabel} · ${clip.language}` : undefined}
      icon={Sparkles}
      width="lg"
      actions={clip ? (
        <Button size="icon-sm" variant={showJson ? 'secondary' : 'ghost'} aria-label="Toggle raw JSON" title="Raw JSON metadata" onClick={() => setShowJson((s) => !s)}>
          <Code2 className="size-3.5" />
        </Button>
      ) : null}
    >
      {!clip ? (
        <p className="text-small text-muted-foreground">Loading clip details…</p>
      ) : showJson ? (
        <pre className="max-h-[60vh] overflow-auto rounded-lg border border-border bg-muted/30 p-3 font-mono text-[11px]">
          {JSON.stringify(clip, null, 2)}
        </pre>
      ) : (
        <div className="space-y-4">
          {/* Player + Waveform */}
          <div className="space-y-2 rounded-lg border border-border bg-muted/20 p-3">
            <div className="flex items-center gap-2">
              <Button size="sm" onClick={() => track && audioPlayer.toggle(track)}>
                {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
                {playing ? 'Pause' : 'Play'}
              </Button>
              <span className="text-small tabular-nums text-muted-foreground">
                {active ? formatAudioTime(player.currentTime) : '0:00'} / {formatAudioTime(clip.seconds)}
              </span>
              <div className="ml-auto flex items-center gap-1.5">
                <a href={clipAudioUrl(sessionId, clip.id, { download: true, name: `${clip.label.replace(/[^A-Za-z0-9_-]/g, '_')}.wav` })}>
                  <Button size="xs" variant="outline"><Download className="size-3" /> WAV</Button>
                </a>
                {clip.exportFormat && clip.exportFormat !== 'wav' && (
                  <a href={clipAudioUrl(sessionId, clip.id, { format: clip.exportFormat, download: true, name: `${clip.label.replace(/[^A-Za-z0-9_-]/g, '_')}.${clip.exportFormat}` })}>
                    <Button size="xs" variant="outline"><Download className="size-3" /> {clip.exportFormat.toUpperCase()}</Button>
                  </a>
                )}
              </div>
            </div>
            <Waveform
              peaks={clip.peaks}
              duration={clip.seconds}
              active={active}
              progress={active && player.duration > 0 ? player.currentTime / player.duration : 0}
              cues={clip.cues}
              height={56}
              onSeek={(f) => track && audioPlayer.seekFraction(f, track)}
            />
          </div>

          {/* Deterministic Acoustic Measurements */}
          <div className="space-y-1.5">
            <div className="text-small font-semibold">Measured Acoustics</div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <MetricCell label="Duration" value={`${clip.metrics.seconds.toFixed(2)} s`} />
              <MetricCell label="Loudness" value={`${clip.metrics.lufs.toFixed(1)} LUFS`} />
              <MetricCell label="True Peak" value={`${clip.metrics.peakDbfs.toFixed(1)} dBFS`} tone={clip.metrics.clippedSamples > 0 ? 'bad' : undefined} />
              <MetricCell label="RMS Level" value={`${clip.metrics.rmsDbfs.toFixed(1)} dBFS`} />
              <MetricCell label="Sample Rate" value={`${(clip.metrics.sampleRate / 1000).toFixed(1)} kHz · ${clip.metrics.channels}ch`} />
              <MetricCell label="Silences" value={`${clip.metrics.leadingSilenceMs}ms / ${clip.metrics.trailingSilenceMs}ms`} />
              <MetricCell label="Clipped" value={String(clip.metrics.clippedSamples)} tone={clip.metrics.clippedSamples > 0 ? 'bad' : 'good'} />
              <MetricCell label="Seed" value={clip.seed !== null ? String(clip.seed) : 'n/a'} />
              {clip.metrics.generationSeconds !== undefined && <MetricCell label="Gen Time" value={`${clip.metrics.generationSeconds.toFixed(2)} s`} />}
              {clip.metrics.rtf !== undefined && <MetricCell label="RTF" value={`${clip.metrics.rtf.toFixed(2)}×`} />}
              {clip.metrics.vramPeakGb !== undefined && <MetricCell label="VRAM Peak" value={`${clip.metrics.vramPeakGb.toFixed(2)} GB`} />}
              {clip.metrics.frames !== undefined && <MetricCell label="12Hz Codec" value={`${clip.metrics.frames} frames (${clip.metrics.frameRateHz ?? 12.5} Hz)`} />}
            </div>
          </div>

          {/* Clone reference advisories */}
          {advisories.length > 0 && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-small text-amber-700 dark:text-amber-300 space-y-1">
              <div className="flex items-center gap-1.5 font-medium"><AlertTriangle className="size-3.5" /> Voice clone reference advisories</div>
              {advisories.map((note, idx) => <p key={idx} className="text-[11px]">{note}</p>)}
            </div>
          )}

          {/* Dialogue cues (click to jump!) */}
          {clip.cues && clip.cues.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-small font-semibold">Dialogue Cues ({clip.cues.length})</div>
              <div className="max-h-40 space-y-1 overflow-y-auto rounded-lg border border-border p-2">
                {clip.cues.map((cue) => (
                  <button
                    key={cue.index}
                    type="button"
                    onClick={() => track && audioPlayer.play(track, undefined, cue.startSec)}
                    className="flex w-full items-baseline gap-2 rounded px-2 py-1 text-left text-small hover:bg-accent"
                  >
                    <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">{formatAudioTime(cue.startSec)}</span>
                    <Badge tone="accent">{cue.speaker}</Badge>
                    <span className="min-w-0 flex-1 truncate">{cue.text}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Synthesis Recipe */}
          <div className="space-y-1.5 rounded-lg border border-border bg-card p-3 text-small">
            <div className="font-semibold">Recipe</div>
            {clip.text && <p className="whitespace-pre-wrap text-foreground">&ldquo;{clip.text}&rdquo;</p>}
            {clip.recipe.instruct && (
              <p className="text-[11px] text-muted-foreground">
                <span className="font-medium text-foreground">Instruct:</span> {clip.recipe.instruct}
              </p>
            )}
            <div className="flex flex-wrap gap-1.5 pt-1">
              <Badge tone="muted">{clip.recipe.engine} · {clip.recipe.variant}</Badge>
              {clip.recipe.modelPath && <Badge tone="good">{clip.recipe.modelPath}</Badge>}
              {clip.recipe.speaker && <Badge tone="muted">speaker: {clip.recipe.speaker}</Badge>}
              {clip.recipe.voiceName && <Badge tone="muted">voice: {clip.recipe.voiceName}</Badge>}
              {clip.recipe.xVectorOnly && <Badge tone="warn">x-vector only</Badge>}
              {clip.recipe.sampling?.temperature !== undefined && <Badge tone="muted">temp {clip.recipe.sampling.temperature}</Badge>}
              {clip.recipe.postprocess?.normalize && <Badge tone="muted">{clip.recipe.postprocess.normalize}</Badge>}
            </div>
          </div>

          {/* Editable metadata */}
          <div className="space-y-2 border-t border-border pt-3">
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <label className="space-y-1">
                <span className="text-[11px] font-medium text-muted-foreground">Label</span>
                <Input value={label} onChange={(e) => setLabel(e.target.value)} />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] font-medium text-muted-foreground">Tags (comma separated)</span>
                <Input value={tagsText} onChange={(e) => setTagsText(e.target.value)} placeholder="hero, trailer, kept" />
              </label>
            </div>
            <label className="block space-y-1">
              <span className="text-[11px] font-medium text-muted-foreground">Director notes</span>
              <Textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Notes about pacing, delivery, or pronunciation…" />
            </label>
            {error && <ErrorLine variant="inline" message={error} />}
            <div className="flex justify-end">
              <Button size="sm" onClick={saveMeta} disabled={busy}>
                <Save className="size-3.5" /> Save details
              </Button>
            </div>
          </div>
        </div>
      )}
    </Modal>
  )
}

function MetricCell({ label, value, tone }: { label: string; value: string; tone?: 'good' | 'bad' }) {
  return (
    <div className="rounded-md border border-border bg-background px-2.5 py-1.5">
      <div className="text-[10px] uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className={tone === 'bad' ? 'text-small font-semibold tabular-nums text-destructive' : tone === 'good' ? 'text-small font-semibold tabular-nums text-emerald-600 dark:text-emerald-400' : 'text-small font-semibold tabular-nums'}>
        {value}
      </div>
    </div>
  )
}
