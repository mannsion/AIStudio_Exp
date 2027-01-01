import { useQuery } from '@tanstack/react-query'
import {
  AudioLines, CheckCircle2, CloudDownload, ExternalLink, Mic, Pause, Play, Plus, Sparkles, Users, Volume2,
} from 'lucide-react'
import { useState } from 'react'
import { ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { modelLibraryNavigation } from '~/lib/plugins/capabilities/model-library'
import { PluginLink, usePluginHost } from '~/lib/plugins/host/context'
import { SOUND_MAKE, SOUND_VOICES, soundSessionPage } from '../contracts/paths'
import { voiceSampleUrl } from './api'
import { audioPlayer, useAudioPlayer } from './audio-player'
import { NewSessionDialog } from './library/dialogs'
import { soundEnginesQuery, soundEngineStatusesQuery, soundSessionsQuery, soundVoicesQuery } from './queries'
import { Waveform } from './waveform'

/** `/sound` — Sound Home: Qwen3-TTS engine & Weightroom checkpoint showcase, recent sessions, and Voice Bank cast. */
export function SoundHome() {
  const host = usePluginHost()
  const engines = useQuery(soundEnginesQuery())
  const statuses = useQuery(soundEngineStatusesQuery())
  const sessions = useQuery(soundSessionsQuery())
  const voices = useQuery(soundVoicesQuery())
  const player = useAudioPlayer()
  const [newSessionOpen, setNewSessionOpen] = useState(false)

  const modelLibNav = host.capabilities.get(modelLibraryNavigation)
  const openWeightroomTts = () => {
    if (modelLibNav) void modelLibNav.open('browse', { families: ['qwen3-tts'], kinds: ['tts'] })
    else void host.navigation.openPlugin('model-library')
  }

  return (
    <>
      <LibraryPage
        title="Sound"
        intro="Design original voices from plain English, direct studio speakers with emotion and style control, clone voices from 3-second samples, and produce multi-speaker dialogues locally with Qwen3-TTS."
        actions={
          <>
            <Button size="sm" variant="outline" onClick={openWeightroomTts}>
              <ExternalLink className="size-3.5" /> Browse TTS models in Weightroom
            </Button>
            <PluginLink href={SOUND_VOICES}>
              <Button size="sm" variant="outline"><Mic className="size-3.5" /> Voice Bank</Button>
            </PluginLink>
            <Button size="sm" onClick={() => setNewSessionOpen(true)}>
              <Plus className="size-3.5" /> New Sound session
            </Button>
          </>
        }
        loading={engines.isPending ? 'Sound' : false}
      >
        {/* Installed Sound Engines & Weightroom Model Status */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-small font-semibold uppercase tracking-wide text-muted-foreground">Sound Engines</h2>
            <span className="text-small text-muted-foreground">Managed by Weightroom · Runs locally on your GPU queue via ComfyUI</span>
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            {(engines.data ?? []).map((engine) => {
              const status = (statuses.data ?? []).find((s) => s.engineId === engine.id)
              const stageEntries = Object.entries(status?.stages ?? {})
              const presentStages = stageEntries.filter(([, s]) => s.present).length
              const communityModels = (status?.installed ?? []).filter((m) => !m.official)
              return (
                <div key={engine.id} className="flex flex-col gap-3 rounded-xl border border-border bg-card p-4">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="space-y-0.5">
                      <div className="flex items-center gap-2">
                        <span className="flex size-8 items-center justify-center rounded-lg bg-primary/15 text-primary">
                          <Volume2 className="size-4" />
                        </span>
                        <div>
                          <h3 className="font-serif text-ui font-semibold">{engine.label}</h3>
                          <p className="text-small text-muted-foreground">
                            {engine.license?.name ?? 'Open weights'} · {engine.sampleRate / 1000} kHz · {engine.languages.length - 1} languages · {engine.speakers.length} built-in speakers
                          </p>
                        </div>
                      </div>
                    </div>
                    <Badge tone={presentStages > 0 ? 'good' : 'muted'}>
                      {presentStages}/{stageEntries.length || 6} Weightroom stages ready
                    </Badge>
                  </div>

                  <div className="grid gap-2 sm:grid-cols-2">
                    {engine.variants.map((variant) => (
                      <div key={variant.id} className="rounded-lg border border-border/70 bg-muted/20 p-2.5 space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-small font-semibold">{variant.label}</span>
                          <Badge tone="muted">~{variant.vramGb} GB VRAM</Badge>
                        </div>
                        <p className="text-[11px] text-muted-foreground">{variant.description}</p>
                        <div className="flex flex-wrap gap-1 pt-1">
                          {variant.modes.map((m) => <Badge key={m} tone="accent">{m}</Badge>)}
                        </div>
                      </div>
                    ))}
                  </div>

                  {stageEntries.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-[11px] font-medium text-muted-foreground">Weightroom checkpoints (auto-downloaded on first use)</div>
                      <div className="flex flex-wrap gap-1.5">
                        {stageEntries.map(([stageId, info]) => (
                          <Badge key={stageId} tone={info.present ? 'good' : 'muted'} icon={info.present ? CheckCircle2 : CloudDownload} title={info.viewPath}>
                            {info.title}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  )}

                  {communityModels.length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[11px] font-medium text-muted-foreground">Community fine-tunes in Weightroom</div>
                      <div className="flex flex-wrap gap-1.5">
                        {communityModels.map((model) => (
                          <Badge key={model.id} tone="accent" title={model.viewPath}>{model.name}</Badge>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <Button size="sm" onClick={() => setNewSessionOpen(true)}>
                      <Sparkles className="size-3.5" /> Start making with {engine.short}
                    </Button>
                    <Button size="sm" variant="outline" onClick={openWeightroomTts}>
                      <ExternalLink className="size-3.5" /> Search Hugging Face fine-tunes
                    </Button>
                  </div>
                </div>
              )
            })}
          </div>
        </section>

        {/* Recent Sound › Make Sessions */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-small font-semibold uppercase tracking-wide text-muted-foreground">Recent Make Sessions</h2>
            <PluginLink href={SOUND_MAKE} className="text-small text-primary hover:underline">View all in Make</PluginLink>
          </div>
          {(sessions.data ?? []).length === 0 ? (
            <EmptyState
              variant="inline"
              title="No Sound › Make sessions yet."
            >
              <button type="button" className="text-primary underline underline-offset-2" onClick={() => setNewSessionOpen(true)}>
                Create your first session
              </button>{' '}
              or ask Bit on the right to set one up for you.
            </EmptyState>
          ) : (
            <LibraryGrid min="15rem">
              {(sessions.data ?? []).slice(0, 8).map((session) => (
                <ItemCard
                  key={session.id}
                  id={session.id}
                  href={soundSessionPage(session.id)}
                  fallbackIcon={AudioLines}
                  title={session.name}
                  subtitle={session.concept || undefined}
                  meta={`${session.engine} ${session.variant} · ${session.clipCount} clip${session.clipCount === 1 ? '' : 's'}${session.keptCount ? ` · ${session.keptCount} kept` : ''}`}
                />
              ))}
            </LibraryGrid>
          )}
        </section>

        {/* Workspace Voice Bank Preview */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-small font-semibold uppercase tracking-wide text-muted-foreground">Workspace Voice Bank</h2>
            <PluginLink href={SOUND_VOICES} className="text-small text-primary hover:underline">
              Open Casting Studio ({(voices.data ?? []).length})
            </PluginLink>
          </div>
          {(voices.data ?? []).length === 0 ? (
            <EmptyState variant="inline" title="No reusable voices saved yet.">
              <PluginLink href={SOUND_VOICES} className="text-primary underline underline-offset-2">
                Design a voice or record a 3-second sample
              </PluginLink>{' '}
              to reuse across every session and dialogue.
            </EmptyState>
          ) : (
            <LibraryGrid min="15rem">
              {(voices.data ?? []).slice(0, 6).map((voice) => {
                const trackId = `voice:${voice.id}`
                const active = player.track?.id === trackId
                const playing = active && player.playing
                const track = {
                  id: trackId,
                  url: voiceSampleUrl(voice.id),
                  label: voice.name,
                  subtitle: `${voice.origin} · ${voice.language}`,
                  peaks: voice.metrics.peaks,
                  durationHint: voice.metrics.seconds,
                }
                return (
                  <div key={voice.id} className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3">
                    <div className="flex items-center gap-2">
                      <Button size="icon-sm" variant={playing ? 'default' : 'secondary'} aria-label={playing ? 'Pause voice' : 'Play voice'} onClick={() => audioPlayer.toggle(track)}>
                        {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
                      </Button>
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-ui font-semibold">{voice.name}</div>
                        <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                          <Users className="size-3" /> {voice.origin} · {voice.language} · {voice.metrics.seconds.toFixed(1)}s
                        </div>
                      </div>
                    </div>
                    <Waveform
                      peaks={voice.metrics.peaks}
                      duration={voice.metrics.seconds}
                      active={active}
                      progress={active && player.duration > 0 ? player.currentTime / player.duration : 0}
                      height={32}
                      onSeek={(f) => audioPlayer.seekFraction(f, track)}
                    />
                    {voice.description && <p className="line-clamp-2 text-[11px] text-muted-foreground">{voice.description}</p>}
                  </div>
                )
              })}
            </LibraryGrid>
          )}
        </section>
      </LibraryPage>

      <NewSessionDialog open={newSessionOpen} onOpenChange={setNewSessionOpen} />
    </>
  )
}
