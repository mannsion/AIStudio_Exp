import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle, Download, Mic, Pause, Pencil, Play, Search, Sparkles, Trash2, Upload,
} from 'lucide-react'
import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { errorMessage } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { PluginLink } from '~/lib/plugins/host/context'
import { SOUND_HOME } from '../../contracts/paths'
import type { SoundVoice } from '../../contracts/types'
import { cloneReferenceAdvisories } from '../../domain/validation'
import { deleteSoundVoice, designSoundVoice, updateSoundVoice, voiceSampleUrl } from '../api'
import { audioPlayer, useAudioPlayer } from '../audio-player'
import { invalidateSoundAll, soundEnginesQuery, soundVoicesQuery } from '../queries'
import { MicUploadDialog } from '../studio/mic-upload-dialog'
import { Waveform } from '../waveform'

/** `/sound/voices` — Workspace Voice Bank & Casting Studio (reusable designed, recorded & uploaded voices). */
export function SoundVoicesPage() {
  const qc = useQueryClient()
  const voicesQuery = useQuery(soundVoicesQuery())
  const enginesQuery = useQuery(soundEnginesQuery())
  const player = useAudioPlayer()

  const [search, setSearch] = useState('')
  const [designOpen, setDesignOpen] = useState(false)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [editing, setEditing] = useState<SoundVoice | null>(null)
  const [error, setError] = useState<string | null>(null)

  const voices = voicesQuery.data ?? []
  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    if (!q) return voices
    return voices.filter((v) =>
      v.name.toLowerCase().includes(q)
      || v.description.toLowerCase().includes(q)
      || v.language.toLowerCase().includes(q)
      || v.tags.some((t) => t.toLowerCase().includes(q)))
  }, [voices, search])

  async function removeVoice(voiceId: string) {
    try {
      setError(null)
      await deleteSoundVoice({ data: { voiceId } })
      invalidateSoundAll(qc)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  return (
    <>
      <LibraryPage
        eyebrow={<PluginLink href={SOUND_HOME} className="hover:text-foreground">Sound</PluginLink>}
        title="Voice Bank"
        intro="Build a reusable cast of voices for your workspace. Every voice stores a canonical 24 kHz WAV sample and verbatim transcript ready for zero-shot ICL cloning and multi-speaker dialogues."
        actions={
          <>
            <Button size="sm" variant="outline" onClick={() => setUploadOpen(true)}>
              <Upload className="size-3.5" /> Record / Upload
            </Button>
            <Button size="sm" onClick={() => setDesignOpen(true)}>
              <Sparkles className="size-3.5" /> Design voice
            </Button>
          </>
        }
        toolbar={
          <div className="relative max-w-sm">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search voices by name, style, or language…" className="pl-8" />
          </div>
        }
        loading={voicesQuery.isPending ? 'Voice Bank' : false}
        error={error ?? (voicesQuery.error ? errorMessage(voicesQuery.error) : null)}
        empty={!voicesQuery.isPending && filtered.length === 0 ? (
          <EmptyState
            icon={Mic}
            title={search.trim() ? 'No matching voices' : 'Your Workspace Voice Bank is empty'}
            action={!search.trim() ? (
              <div className="flex gap-2">
                <Button size="sm" onClick={() => setDesignOpen(true)}><Sparkles className="size-3.5" /> Design a voice with Qwen3-TTS</Button>
                <Button size="sm" variant="outline" onClick={() => setUploadOpen(true)}><Upload className="size-3.5" /> Record or upload sample</Button>
              </div>
            ) : undefined}
          >
            Design original voices from plain English or capture 3–12 second reference samples to clone cleanly across every session.
          </EmptyState>
        ) : undefined}
      >
        <LibraryGrid min="15rem">
          {filtered.map((voice) => {
            const trackId = `voice:${voice.id}`
            const active = player.track?.id === trackId
            const playing = active && player.playing
            const advisories = cloneReferenceAdvisories(voice.metrics)
            const track = {
              id: trackId,
              url: voiceSampleUrl(voice.id),
              label: voice.name,
              subtitle: `${voice.origin} · ${voice.language}`,
              peaks: voice.metrics.peaks,
              durationHint: voice.metrics.seconds,
              downloadUrl: voiceSampleUrl(voice.id, { download: true, name: `${voice.name.replace(/[^A-Za-z0-9_-]/g, '_')}.wav` }),
            }
            return (
              <div key={voice.id} className="flex flex-col gap-2.5 rounded-xl border border-border bg-card p-4">
                <div className="flex items-start gap-2.5">
                  <Button size="icon-sm" variant={playing ? 'default' : 'secondary'} aria-label={playing ? `Pause ${voice.name}` : `Play ${voice.name}`} onClick={() => audioPlayer.toggle(track)}>
                    {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
                  </Button>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <h3 className="truncate font-serif text-ui font-semibold">{voice.name}</h3>
                      <Badge tone="accent">{voice.origin}</Badge>
                      <Badge tone="muted">{voice.language}</Badge>
                    </div>
                    <div className="mt-0.5 text-[11px] tabular-nums text-muted-foreground">
                      {voice.metrics.seconds.toFixed(1)}s · {voice.metrics.lufs.toFixed(1)} LUFS · {voice.refText ? 'Full ICL ready' : 'x-vector only'}
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-0.5">
                    <Button size="icon-sm" variant="ghost" aria-label={`Edit ${voice.name}`} onClick={() => setEditing(voice)}><Pencil className="size-3.5" /></Button>
                    <a href={track.downloadUrl}><Button size="icon-sm" variant="ghost" aria-label={`Download ${voice.name}`}><Download className="size-3.5" /></Button></a>
                    <Button size="icon-sm" variant="ghost" aria-label={`Delete ${voice.name}`} onClick={() => void removeVoice(voice.id)}><Trash2 className="size-3.5 text-muted-foreground hover:text-destructive" /></Button>
                  </div>
                </div>

                <Waveform
                  peaks={voice.metrics.peaks}
                  duration={voice.metrics.seconds}
                  active={active}
                  progress={active && player.duration > 0 ? player.currentTime / player.duration : 0}
                  height={38}
                  onSeek={(f) => audioPlayer.seekFraction(f, track)}
                />

                {voice.description && <p className="line-clamp-2 text-small text-muted-foreground">{voice.description}</p>}
                {voice.refText && <p className="line-clamp-2 rounded bg-muted/30 px-2 py-1 text-[11px] text-muted-foreground">&ldquo;{voice.refText}&rdquo;</p>}

                {advisories.length > 0 && (
                  <div className="flex items-start gap-1.5 text-[11px] text-amber-600 dark:text-amber-400">
                    <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                    <span>{advisories[0]}</span>
                  </div>
                )}

                {voice.tags.length > 0 && (
                  <div className="flex flex-wrap gap-1 pt-0.5">
                    {voice.tags.map((tag) => <Badge key={tag} tone="muted">{tag}</Badge>)}
                  </div>
                )}
              </div>
            )
          })}
        </LibraryGrid>
      </LibraryPage>

      <DesignVoiceModal open={designOpen} onOpenChange={setDesignOpen} languages={enginesQuery.data?.[0]?.languages ?? ['Auto', 'English']} />
      <MicUploadDialog open={uploadOpen} onOpenChange={setUploadOpen} target={{ kind: 'voice' }} />
      {editing && <EditVoiceModal key={editing.id} open onOpenChange={(o) => { if (!o) setEditing(null) }} voice={editing} languages={enginesQuery.data?.[0]?.languages ?? ['Auto', 'English']} />}
    </>
  )
}

const DEFAULT_VOICE_SAMPLE_TEXT = 'Welcome aboard. Take a breath, steady your hands, and let me show you how everything works around here.'

function DesignVoiceModal({ open, onOpenChange, languages }: { open: boolean; onOpenChange: (open: boolean) => void; languages: readonly string[] }) {
  const qc = useQueryClient()
  const { run, busy, error, clear } = useAction()
  const [name, setName] = useState('')
  const [instruct, setInstruct] = useState('')
  const [sampleText, setSampleText] = useState(DEFAULT_VOICE_SAMPLE_TEXT)
  const [language, setLanguage] = useState('English')

  useEffect(() => {
    if (open) {
      setName('')
      setInstruct('')
      setSampleText(DEFAULT_VOICE_SAMPLE_TEXT)
      setLanguage('English')
      clear()
    }
  }, [open, clear])

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    const created = await run(() => designSoundVoice({
      data: { name: name.trim(), instruct: instruct.trim(), sampleText: sampleText.trim(), language },
    }))
    if (!created) return
    invalidateSoundAll(qc)
    onOpenChange(false)
  }

  return (
    <Modal open={open} onOpenChange={onOpenChange} title="Design a new voice" description="Qwen3-TTS 1.7B VoiceDesign generates a clean reference sample and stores it with its exact transcript in your Voice Bank." icon={Sparkles} width="md">
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel="Design & save voice" busy={busy} disabled={!name.trim() || !instruct.trim() || !sampleText.trim()} error={error}>
        <div className="grid grid-cols-2 gap-3">
          <label className="block space-y-1">
            <span className="text-small font-medium">Voice name</span>
            <Input data-autofocus value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Mira Vance" />
          </label>
          <label className="block space-y-1">
            <span className="text-small font-medium">Language</span>
            <Select value={language} onChange={(e) => setLanguage(e.target.value)}>
              {languages.map((lang) => <option key={lang} value={lang}>{lang}</option>)}
            </Select>
          </label>
        </div>
        <label className="block space-y-1">
          <span className="text-small font-medium">Voice description (gender, age, pitch, timbre, pacing, emotion)</span>
          <Textarea rows={3} value={instruct} onChange={(e) => setInstruct(e.target.value)} placeholder="e.g. A confident mid-30s female starship captain with crisp articulation, resonant alto tone, calm authority and dry wit." />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Reference line (5–10s line spoken to capture this voice)</span>
          <Textarea rows={2} value={sampleText} onChange={(e) => setSampleText(e.target.value)} />
        </label>
      </ModalForm>
    </Modal>
  )
}

function EditVoiceModal({ open, onOpenChange, voice, languages }: { open: boolean; onOpenChange: (open: boolean) => void; voice: SoundVoice; languages: readonly string[] }) {
  const qc = useQueryClient()
  const action = useAction()
  const [name, setName] = useState(voice.name)
  const [description, setDescription] = useState(voice.description)
  const [refText, setRefText] = useState(voice.refText)
  const [language, setLanguage] = useState(voice.language)
  const [tags, setTags] = useState(voice.tags.join(', '))
  const [notes, setNotes] = useState(voice.notes)

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    const saved = await action.run(() => updateSoundVoice({
      data: {
        voiceId: voice.id,
        patch: {
          name: name.trim(),
          description: description.trim(),
          refText: refText.trim(),
          language,
          tags: tags.split(',').map((t) => t.trim()).filter(Boolean),
          notes,
        },
      },
    }))
    if (!saved) return
    invalidateSoundAll(qc)
    onOpenChange(false)
  }

  return (
    <Modal open={open} onOpenChange={onOpenChange} title={`Edit voice · ${voice.name}`} width="md">
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel="Save changes" busy={action.busy} disabled={!name.trim()} error={action.error}>
        <div className="grid grid-cols-2 gap-3">
          <label className="block space-y-1">
            <span className="text-small font-medium">Name</span>
            <Input data-autofocus value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="block space-y-1">
            <span className="text-small font-medium">Language</span>
            <Select value={language} onChange={(e) => setLanguage(e.target.value)}>
              {languages.map((lang) => <option key={lang} value={lang}>{lang}</option>)}
            </Select>
          </label>
        </div>
        <label className="block space-y-1">
          <span className="text-small font-medium">Description</span>
          <Textarea rows={2} value={description} onChange={(e) => setDescription(e.target.value)} />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Exact reference transcript</span>
          <Textarea rows={2} value={refText} onChange={(e) => setRefText(e.target.value)} />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Tags (comma separated)</span>
          <Input value={tags} onChange={(e) => setTags(e.target.value)} />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Notes</span>
          <Textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} />
        </label>
      </ModalForm>
    </Modal>
  )
}
