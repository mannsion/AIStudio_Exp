import {
  Activity, BookmarkPlus, Check, Copy, Download, Eye, Pause, Play, RefreshCw, Repeat2, Sliders, Trash2, X,
} from 'lucide-react'
import { memo } from 'react'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { cn } from '~/lib/utils'
import type { SoundClipSummary } from '../../contracts/types'
import { clipAudioUrl } from '../api'
import { audioPlayer, formatAudioTime, useAudioPlayer, type AudioTrack } from '../audio-player'
import { Waveform } from '../waveform'

const OP_LABEL: Record<string, string> = {
  design: 'Voice Design',
  custom: 'Custom Voice',
  clone: 'Voice Clone',
  'design-clone': 'Design → Clone',
  dialogue: 'Dialogue',
  stitch: 'Stitched',
  process: 'Processed',
  tokenize: '12Hz Codec',
  upload: 'Uploaded',
  record: 'Recorded',
}

export const SoundClipCard = memo(function SoundClipCard({
  clip,
  isCurrent,
  reviewMark,
  reviewMode,
  queue,
  onSelect,
  onKeepToggle,
  onReviewMark,
  onInspect,
  onCloneFrom,
  onSaveVoice,
  onProcess,
  onRerun,
  onTokenize,
  onDelete,
}: {
  clip: SoundClipSummary
  isCurrent: boolean
  reviewMode: boolean
  reviewMark?: 'keep' | 'yeet'
  queue: AudioTrack[]
  onSelect: (clipId: string) => void
  onKeepToggle: (clip: SoundClipSummary) => void
  onReviewMark: (clipId: string, mark: 'keep' | 'yeet') => void
  onInspect: (clipId: string) => void
  onCloneFrom: (clip: SoundClipSummary) => void
  onSaveVoice: (clip: SoundClipSummary) => void
  onProcess: (clip: SoundClipSummary) => void
  onRerun: (clipId: string, mode: 'variation' | 'replay') => void
  onTokenize: (clipId: string) => void
  onDelete: (clipId: string) => void
}) {
  const player = useAudioPlayer()
  const trackId = `clip:${clip.id}`
  const active = player.track?.id === trackId
  const playing = active && player.playing
  const track: AudioTrack = {
    id: trackId,
    url: clipAudioUrl(clip.sessionId, clip.id),
    label: clip.label,
    subtitle: `${clip.speakerLabel} · ${OP_LABEL[clip.operation] ?? clip.operation}`,
    peaks: clip.peaks,
    durationHint: clip.seconds,
    downloadUrl: clipAudioUrl(clip.sessionId, clip.id, { download: true, name: `${clip.label.replace(/[^A-Za-z0-9_-]/g, '_')}.wav` }),
  }

  const canRerun = ['design', 'custom', 'clone', 'design-clone', 'dialogue'].includes(clip.operation)

  const menuItems: ContextMenuItem[] = [
    { label: playing ? 'Pause' : 'Play', icon: playing ? Pause : Play, onSelect: () => audioPlayer.toggle(track, queue) },
    { label: 'Inspect acoustics & recipe', icon: Eye, onSelect: () => onInspect(clip.id) },
    null,
    { label: clip.kept ? 'Remove Keep mark' : 'Keep clip', icon: Check, hint: 'K', onSelect: () => onKeepToggle(clip) },
    { label: 'Clone from this clip', icon: Copy, onSelect: () => onCloneFrom(clip) },
    { label: 'Save to Voice Bank…', icon: BookmarkPlus, onSelect: () => onSaveVoice(clip) },
    { label: 'Post-process / Export…', icon: Sliders, onSelect: () => onProcess(clip) },
    ...(canRerun ? [
      null,
      { label: 'New variation (random seed)', icon: RefreshCw, onSelect: () => onRerun(clip.id, 'variation') },
      { label: 'Exact replay (same seed)', icon: Repeat2, onSelect: () => onRerun(clip.id, 'replay') },
    ] : []),
    null,
    { label: '12Hz speech tokenizer check', icon: Activity, onSelect: () => onTokenize(clip.id) },
    { label: 'Delete clip', icon: Trash2, destructive: true, onSelect: () => onDelete(clip.id) },
  ]

  return (
    <ContextMenu items={menuItems}>
      <div
        onClick={() => onSelect(clip.id)}
        className={cn(
          'group flex flex-col gap-2.5 rounded-xl border bg-card p-3.5 transition-colors',
          reviewMark === 'yeet'
            ? 'border-destructive/60 bg-destructive/5 opacity-75'
            : reviewMark === 'keep'
              ? 'border-emerald-500/60 bg-emerald-500/5'
              : active || isCurrent
                ? 'border-primary/60'
                : 'border-border hover:border-primary/40',
        )}
      >
        <div className="flex items-start gap-2.5">
          <Button
            size="icon-sm"
            variant={playing ? 'default' : 'secondary'}
            aria-label={playing ? `Pause ${clip.label}` : `Play ${clip.label}`}
            onClick={(e) => { e.stopPropagation(); onSelect(clip.id); audioPlayer.toggle(track, queue) }}
          >
            {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
          </Button>

          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5">
              <h3 className="truncate text-ui font-semibold">{clip.label}</h3>
              <Badge tone="accent">{OP_LABEL[clip.operation] ?? clip.operation}</Badge>
              {clip.kept && <Badge tone="good" icon={Check}>Kept</Badge>}
              {clip.clippedSamples > 0 && <Badge tone="bad">Clipped</Badge>}
              {clip.exportFormat && clip.exportFormat !== 'wav' && <Badge tone="muted">{clip.exportFormat.toUpperCase()}</Badge>}
            </div>
            <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-muted-foreground tabular-nums">
              <span>{clip.speakerLabel}</span>
              <span>·</span>
              <span>{clip.language}</span>
              <span>·</span>
              <span>{formatAudioTime(clip.seconds)} ({clip.seconds.toFixed(1)}s)</span>
              <span>·</span>
              <span>{clip.lufs.toFixed(1)} LUFS</span>
              <span>·</span>
              <span>peak {clip.peakDbfs.toFixed(1)} dBFS</span>
              {clip.seed !== null && <><span>·</span><span>seed {clip.seed}</span></>}
            </div>
          </div>

          {/* Review buttons or quick actions */}
          <div className="flex shrink-0 items-center gap-1" onClick={(e) => e.stopPropagation()}>
            {reviewMode ? (
              <>
                <Button
                  size="xs"
                  variant={reviewMark === 'keep' ? 'default' : 'outline'}
                  onClick={() => onReviewMark(clip.id, 'keep')}
                >
                  <Check className="size-3" /> Keep
                </Button>
                <Button
                  size="xs"
                  variant={reviewMark === 'yeet' ? 'destructive' : 'outline'}
                  onClick={() => onReviewMark(clip.id, 'yeet')}
                >
                  <X className="size-3" /> Yeet
                </Button>
              </>
            ) : (
              <>
                <Button size="icon-sm" variant={clip.kept ? 'secondary' : 'ghost'} aria-label={clip.kept ? 'Unkeep' : 'Keep'} onClick={() => onKeepToggle(clip)}>
                  <Check className={cn('size-3.5', clip.kept && 'text-emerald-500')} />
                </Button>
                <Button size="icon-sm" variant="ghost" aria-label="Clone from clip" onClick={() => onCloneFrom(clip)}>
                  <Copy className="size-3.5" />
                </Button>
                <Button size="icon-sm" variant="ghost" aria-label="Save to Voice Bank" onClick={() => onSaveVoice(clip)}>
                  <BookmarkPlus className="size-3.5" />
                </Button>
                <Button size="icon-sm" variant="ghost" aria-label="Post-process & export" onClick={() => onProcess(clip)}>
                  <Sliders className="size-3.5" />
                </Button>
                <Button size="icon-sm" variant="ghost" aria-label="Inspect acoustics" onClick={() => onInspect(clip.id)}>
                  <Eye className="size-3.5" />
                </Button>
                <a href={track.downloadUrl}>
                  <Button size="icon-sm" variant="ghost" aria-label="Download WAV">
                    <Download className="size-3.5" />
                  </Button>
                </a>
              </>
            )}
          </div>
        </div>

        <Waveform
          peaks={clip.peaks}
          duration={clip.seconds}
          active={active}
          progress={active && player.duration > 0 ? player.currentTime / player.duration : 0}
          height={42}
          onSeek={(frac) => { onSelect(clip.id); audioPlayer.seekFraction(frac, track, queue) }}
        />

        {clip.text && (
          <p className="line-clamp-2 text-small text-muted-foreground">&ldquo;{clip.text}&rdquo;</p>
        )}
      </div>
    </ContextMenu>
  )
})
