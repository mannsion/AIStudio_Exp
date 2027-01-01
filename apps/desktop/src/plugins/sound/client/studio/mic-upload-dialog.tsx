import { useQueryClient } from '@tanstack/react-query'
import { Mic, Pause, Play, Square, Upload } from 'lucide-react'
import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { Tabs } from '~/components/ui/tabs'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { encodeWavPcm16 } from '../../domain/wav'
import { uploadSessionAudioFile, uploadVoiceSampleFile } from '../api'
import { invalidateSoundAll } from '../queries'

const LANGUAGES = ['Auto', 'English', 'Chinese', 'Japanese', 'Korean', 'German', 'French', 'Russian', 'Portuguese', 'Spanish', 'Italian']

function downsampleTo24k(samples: Float32Array, fromRate: number, toRate = 24000): Float32Array {
  if (fromRate === toRate || fromRate <= 0) return samples
  const ratio = fromRate / toRate
  const length = Math.max(1, Math.round(samples.length / ratio))
  const out = new Float32Array(length)
  for (let i = 0; i < length; i++) {
    const pos = i * ratio
    const lo = Math.floor(pos)
    const hi = Math.min(samples.length - 1, lo + 1)
    const frac = pos - lo
    out[i] = samples[lo]! * (1 - frac) + samples[hi]! * frac
  }
  return out
}

/**
 * Unified Microphone Recorder + Audio File Upload modal.
 * Encodes live mic input directly to clean 24 kHz mono PCM16 WAV via `domain/wav.ts` (zero browser codec guesswork),
 * and lets the user attach an exact transcript (`refText`) for immediate full-ICL Qwen3-TTS voice cloning.
 */
export function MicUploadDialog({
  open,
  onOpenChange,
  target,
  initialFile = null,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  target: { kind: 'session'; sessionId: string } | { kind: 'voice' }
  initialFile?: File | null
}) {
  const qc = useQueryClient()
  const { run, busy, error, clear } = useAction()
  const [tab, setTab] = useState<'record' | 'upload'>(initialFile ? 'upload' : 'record')
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [refText, setRefText] = useState('')
  const [language, setLanguage] = useState('Auto')
  const [pickedFile, setPickedFile] = useState<File | null>(initialFile)

  // Mic recorder state
  const [recording, setRecording] = useState(false)
  const [elapsedSec, setElapsedSec] = useState(0)
  const [level, setLevel] = useState(0)
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [previewPlaying, setPreviewPlaying] = useState(false)
  const [micError, setMicError] = useState<string | null>(null)

  const streamRef = useRef<MediaStream | null>(null)
  const ctxRef = useRef<AudioContext | null>(null)
  const chunksRef = useRef<Float32Array[]>([])
  const sampleRateRef = useRef<number>(48000)
  const timerRef = useRef<number>(0)
  const previewAudioRef = useRef<HTMLAudioElement | null>(null)
  const previewUrlRef = useRef<string | null>(null)

  function revokePreviewUrl() {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
      previewUrlRef.current = null
    }
    setPreviewUrl(null)
  }

  function stopMicHardware() {
    if (timerRef.current) { window.clearInterval(timerRef.current); timerRef.current = 0 }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop()
      streamRef.current = null
    }
    if (ctxRef.current) {
      void ctxRef.current.close().catch(() => {})
      ctxRef.current = null
    }
    setRecording(false)
    setLevel(0)
  }

  useEffect(() => {
    if (!open) {
      stopMicHardware()
      previewAudioRef.current?.pause()
      setPreviewPlaying(false)
      revokePreviewUrl()
      setRecordedBlob(null)
      setMicError(null)
      return
    }
    setTab(initialFile ? 'upload' : 'record')
    setPickedFile(initialFile)
    setName(initialFile ? initialFile.name.replace(/\.[^.]+$/, '') : '')
    setDescription('')
    setRefText('')
    setLanguage('Auto')
    setElapsedSec(0)
    setMicError(null)
    clear()
  }, [open, initialFile, clear])

  useEffect(() => () => {
    stopMicHardware()
    previewAudioRef.current?.pause()
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
      previewUrlRef.current = null
    }
  }, [])

  async function startRecording() {
    setMicError(null)
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicError('Microphone capture is not available in this browser context.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: false } })
      const audioCtx = new AudioContext()
      sampleRateRef.current = audioCtx.sampleRate
      const source = audioCtx.createMediaStreamSource(stream)
      const processor = audioCtx.createScriptProcessor(4096, 1, 1)
      chunksRef.current = []

      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0)
        const copy = new Float32Array(input.length)
        copy.set(input)
        chunksRef.current.push(copy)
        let peak = 0
        for (let i = 0; i < copy.length; i++) {
          const a = Math.abs(copy[i]!)
          if (a > peak) peak = a
        }
        setLevel(Math.min(1, peak * 1.6))
      }

      source.connect(processor)
      processor.connect(audioCtx.destination)
      streamRef.current = stream
      ctxRef.current = audioCtx
      setRecordedBlob(null)
      revokePreviewUrl()
      setRecording(true)
      const started = Date.now()
      setElapsedSec(0)
      timerRef.current = window.setInterval(() => setElapsedSec((Date.now() - started) / 1000), 100)
    } catch (err) {
      setMicError(err instanceof Error ? err.message : 'Microphone permission denied.')
    }
  }

  function stopRecording() {
    const chunks = chunksRef.current
    const sr = sampleRateRef.current
    stopMicHardware()
    if (!chunks.length) return
    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0)
    const merged = new Float32Array(totalLen)
    let offset = 0
    for (const chunk of chunks) { merged.set(chunk, offset); offset += chunk.length }
    const mono24k = downsampleTo24k(merged, sr, 24000)
    const wavBytes = encodeWavPcm16(mono24k, 24000)
    const blob = new Blob([wavBytes.buffer as ArrayBuffer], { type: 'audio/wav' })
    setRecordedBlob(blob)
    revokePreviewUrl()
    const url = URL.createObjectURL(blob)
    previewUrlRef.current = url
    setPreviewUrl(url)
    if (!name.trim()) setName(`Mic take ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`)
  }

  function togglePreview() {
    if (!previewUrl) return
    if (!previewAudioRef.current) {
      const el = new Audio(previewUrl)
      el.addEventListener('ended', () => setPreviewPlaying(false))
      el.addEventListener('pause', () => setPreviewPlaying(false))
      previewAudioRef.current = el
    } else if (previewAudioRef.current.src !== previewUrl) {
      previewAudioRef.current.src = previewUrl
    }
    if (previewPlaying) {
      previewAudioRef.current.pause()
      setPreviewPlaying(false)
    } else {
      void previewAudioRef.current.play().then(() => setPreviewPlaying(true)).catch(() => {})
    }
  }

  function onFileInput(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null
    setPickedFile(file)
    if (file && !name.trim()) setName(file.name.replace(/\.[^.]+$/, ''))
  }

  const readyBlob = tab === 'record' ? recordedBlob : pickedFile
  const readyFileName = tab === 'record' ? `${(name.trim() || 'recording').replace(/[^A-Za-z0-9_-]/g, '_')}.wav` : (pickedFile?.name ?? 'audio.wav')

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    if (!readyBlob) return
    const ok = await run(async () => {
      if (target.kind === 'session') {
        return await uploadSessionAudioFile({
          sessionId: target.sessionId,
          file: readyBlob,
          fileName: readyFileName,
          origin: tab === 'record' ? 'record' : 'upload',
          label: name.trim() || undefined,
          refText: refText.trim() || undefined,
          language,
        })
      }
      return await uploadVoiceSampleFile({
        name: name.trim() || 'Recorded voice',
        file: readyBlob,
        fileName: readyFileName,
        origin: tab === 'record' ? 'record' : 'upload',
        description: description.trim() || undefined,
        refText: refText.trim() || undefined,
        language,
      })
    })
    if (!ok) return
    invalidateSoundAll(qc, target.kind === 'session' ? target.sessionId : undefined)
    onOpenChange(false)
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title={target.kind === 'voice' ? 'Add voice from microphone or audio file' : 'Record or upload audio'}
      description="Qwen3-TTS clones cleanest from 3–12 seconds of crisp single-speaker speech with an exact verbatim transcript."
      icon={tab === 'record' ? Mic : Upload}
      width="md"
    >
      <ModalForm
        onSubmit={onSubmit}
        onCancel={() => onOpenChange(false)}
        submitLabel={target.kind === 'voice' ? 'Save to Voice Bank' : 'Add to session'}
        busy={busy}
        disabled={!readyBlob || recording || (target.kind === 'voice' && !name.trim())}
        error={error ?? micError}
      >
        <Tabs
          ariaLabel="Audio source"
          variant="segmented"
          value={tab}
          onChange={(v) => setTab(v as 'record' | 'upload')}
          items={[
            { id: 'record', label: 'Record mic', icon: Mic },
            { id: 'upload', label: 'Upload file', icon: Upload },
          ]}
        />

        {tab === 'record' ? (
          <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-4">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                {!recording ? (
                  <Button type="button" size="sm" onClick={startRecording}>
                    <Mic className="size-3.5" /> {recordedBlob ? 'Re-record' : 'Start recording'}
                  </Button>
                ) : (
                  <Button type="button" size="sm" variant="destructive" onClick={stopRecording}>
                    <Square className="size-3.5" /> Stop ({elapsedSec.toFixed(1)}s)
                  </Button>
                )}
                {recordedBlob && !recording && (
                  <Button type="button" size="sm" variant="outline" onClick={togglePreview}>
                    {previewPlaying ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
                    {previewPlaying ? 'Pause' : `Preview (${elapsedSec.toFixed(1)}s)`}
                  </Button>
                )}
              </div>
              <Badge tone={recording ? 'bad' : recordedBlob ? (elapsedSec >= 3 && elapsedSec <= 15 ? 'good' : 'warn') : 'muted'}>
                {recording ? 'Recording 24 kHz WAV…' : recordedBlob ? `${elapsedSec.toFixed(1)}s captured` : 'Idle'}
              </Badge>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full bg-primary transition-[width] duration-75"
                style={{ width: `${Math.round(level * 100)}%` }}
              />
            </div>
            {recordedBlob && elapsedSec < 3 && (
              <p className="text-[11px] text-amber-600 dark:text-amber-400">
                Tip: clips under 3 seconds clone less accurately. Aim for 5–10 seconds of natural speech.
              </p>
            )}
          </div>
        ) : (
          <label className="flex cursor-pointer flex-col items-center gap-2 rounded-lg border border-dashed border-border bg-muted/15 p-5 text-center hover:border-primary/60">
            <Upload className="size-6 text-muted-foreground" />
            <span className="text-small font-medium">
              {pickedFile ? `${pickedFile.name} (${(pickedFile.size / 1024).toFixed(0)} KB)` : 'Choose WAV, MP3, FLAC, OGG, M4A, or WebM'}
            </span>
            <input type="file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.webm" onChange={onFileInput} className="sr-only" />
          </label>
        )}

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label className="block space-y-1">
            <span className="text-small font-medium">{target.kind === 'voice' ? 'Voice name' : 'Clip label'}</span>
            <Input value={name} onChange={(e) => setName(e.target.value)} placeholder={target.kind === 'voice' ? 'e.g. Captain Vane' : 'e.g. Reference sample'} />
          </label>
          <label className="block space-y-1">
            <span className="text-small font-medium">Spoken language</span>
            <Select value={language} onChange={(e) => setLanguage(e.target.value)}>
              {LANGUAGES.map((lang) => <option key={lang} value={lang}>{lang}</option>)}
            </Select>
          </label>
        </div>

        {target.kind === 'voice' && (
          <label className="block space-y-1">
            <span className="text-small font-medium">Voice description (optional)</span>
            <Input value={description} onChange={(e) => setDescription(e.target.value)} placeholder="e.g. Warm weathered baritone with crisp diction" />
          </label>
        )}

        <label className="block space-y-1">
          <span className="text-small font-medium">Exact spoken transcript (for full ICL voice cloning)</span>
          <Textarea
            rows={2}
            value={refText}
            onChange={(e) => setRefText(e.target.value)}
            placeholder="Type the exact words spoken in the audio. Leave blank to use x-vector-only cloning."
          />
        </label>

        {micError && <ErrorLine variant="inline" message={micError} />}
      </ModalForm>
    </Modal>
  )
}
