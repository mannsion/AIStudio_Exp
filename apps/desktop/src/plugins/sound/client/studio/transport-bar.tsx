import { Download, Pause, Play, Repeat, SkipBack, SkipForward, Volume2, VolumeX } from 'lucide-react'
import { Button } from '~/components/ui/button'
import { audioPlayer, formatAudioTime, useAudioPlayer } from '../audio-player'
import { Waveform } from '../waveform'

const RATES = [0.75, 1, 1.25, 1.5]

/** Persistent bottom transport bar for instant playback, scrubbing, speed, loop, and download. */
export function SoundTransportBar() {
  const state = useAudioPlayer()
  if (!state.track) return null

  const progress = state.duration > 0 ? state.currentTime / state.duration : 0
  const nextRate = () => {
    const idx = RATES.indexOf(state.rate)
    audioPlayer.setRate(RATES[(idx + 1) % RATES.length]!)
  }

  return (
    <div className="flex shrink-0 items-center gap-3 border-t border-border bg-card/95 px-4 py-2 backdrop-blur-sm">
      <div className="flex items-center gap-1">
        <Button size="icon-sm" variant="ghost" aria-label="Previous clip" disabled={state.queue.length < 2} onClick={() => audioPlayer.step(-1)}>
          <SkipBack className="size-3.5" />
        </Button>
        <Button size="icon-sm" variant="default" aria-label={state.playing ? 'Pause' : 'Play'} onClick={() => audioPlayer.toggle()}>
          {state.playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
        </Button>
        <Button size="icon-sm" variant="ghost" aria-label="Next clip" disabled={state.queue.length < 2} onClick={() => audioPlayer.step(1)}>
          <SkipForward className="size-3.5" />
        </Button>
      </div>

      <div className="min-w-0 max-w-52">
        <div className="truncate text-small font-semibold">{state.track.label}</div>
        {state.track.subtitle && <div className="truncate text-[10px] text-muted-foreground">{state.track.subtitle}</div>}
      </div>

      <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
        {formatAudioTime(state.currentTime)}
      </span>

      <div className="min-w-0 flex-1">
        <Waveform
          peaks={state.track.peaks}
          duration={state.duration}
          progress={progress}
          active
          cues={state.track.cues}
          height={30}
          onSeek={(frac) => audioPlayer.seekFraction(frac)}
        />
      </div>

      <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
        {formatAudioTime(state.duration)}
      </span>

      <div className="flex shrink-0 items-center gap-1">
        <Button size="xs" variant="ghost" title="Playback speed" onClick={nextRate} className="font-mono tabular-nums">
          {state.rate}×
        </Button>
        <Button size="icon-sm" variant={state.loop ? 'secondary' : 'ghost'} aria-label="Toggle loop" onClick={() => audioPlayer.toggleLoop()}>
          <Repeat className="size-3.5" />
        </Button>
        <Button size="icon-sm" variant="ghost" aria-label={state.muted ? 'Unmute' : 'Mute'} onClick={() => audioPlayer.toggleMute()}>
          {state.muted || state.volume === 0 ? <VolumeX className="size-3.5" /> : <Volume2 className="size-3.5" />}
        </Button>
        <input
          type="range"
          aria-label="Volume"
          min={0}
          max={1}
          step={0.05}
          value={state.muted ? 0 : state.volume}
          onChange={(e) => audioPlayer.setVolume(Number(e.target.value))}
          className="h-1 w-16 accent-primary"
        />
        {state.track.downloadUrl && (
          <a href={state.track.downloadUrl}>
            <Button size="icon-sm" variant="ghost" aria-label="Download WAV">
              <Download className="size-3.5" />
            </Button>
          </a>
        )}
      </div>
    </div>
  )
}
