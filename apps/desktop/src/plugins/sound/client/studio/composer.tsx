import { useQueryClient } from '@tanstack/react-query'
import {
  ChevronDown, ChevronRight, Copy, LoaderCircle, Mic, Plus, Sparkles, Trash2, Users, Wand2,
} from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Tabs } from '~/components/ui/tabs'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import type { SoundEngine } from '~/lib/engines/types'
import {
  SOUND_EXPORT_FORMATS, SOUND_NORMALIZE_MODES,
  type SoundClipSummary, type SoundDialogueLineInput, type SoundExportFormat,
  type SoundNormalize, type SoundVoice,
} from '../../contracts/types'
import type { ResolvedSoundScope } from '../../domain/scopes'
import { SOUND_BOUNDS } from '../../domain/validation'
import { generateSound, generateSoundDialogue } from '../api'
import { invalidateSoundAll } from '../queries'

export type ComposerMode = 'design' | 'custom' | 'clone' | 'design-clone' | 'dialogue'

export type ComposerPrefill = {
  mode?: ComposerMode
  voiceId?: string | null
  sourceClipId?: string | null
  refText?: string
  speaker?: string
  instruct?: string
  text?: string
}

const VOICE_DESIGN_PRESETS = [
  { label: 'Noir Narrator', instruct: 'A weathered 50-year-old male baritone with a slow, smoky, deliberate cadence, quiet gravelly resonance, and intimate close-mic presence.' },
  { label: 'Bright Anime Heroine', instruct: 'An energetic young female voice in her early twenties, bright ringing midrange, lively playful inflection, crisp diction and enthusiastic pacing.' },
  { label: 'Warm Documentary', instruct: 'A calm, reassuring mid-30s female narrator with warm velvety tone, steady measured pacing, clear enunciation and subtle curiosity.' },
  { label: 'Grumpy Blacksmith', instruct: 'A burly older male voice with a deep rough rasp, impatient gruff delivery, short punchy phrases and dry humor.' },
]

/**
 * Direct Sound › Make Studio Composer covering every Qwen3-TTS mode cleanly:
 * - Voice Design (1.7B)
 * - Custom Voice (9 speakers + optional 1.7B style/emotion instruct; instruct hidden on 0.6B)
 * - Voice Clone (saved Voice Bank voice or any session clip, full ICL or x-vector only)
 * - Design → Clone (2-stage voice creation + multi-line consistent synthesis + save voice)
 * - Dialogue (multi-speaker script with per-line modes, pauses, gain & crossfade)
 */
export function SoundComposer({
  sessionId,
  engine,
  resolved,
  clips,
  voices,
  busyExternal,
  prefill,
  onPrefillApplied,
}: {
  sessionId: string
  engine: SoundEngine
  resolved: ResolvedSoundScope
  clips: readonly SoundClipSummary[]
  voices: readonly SoundVoice[]
  busyExternal: boolean
  prefill: ComposerPrefill | null
  onPrefillApplied?: () => void
}) {
  const qc = useQueryClient()
  const action = useAction()

  const [variantId, setVariantId] = useState(resolved.variant.value)
  const [mode, setMode] = useState<ComposerMode>(resolved.mode.value)
  const [text, setText] = useState('')
  const [language, setLanguage] = useState(resolved.language.value)
  const [speaker, setSpeaker] = useState(resolved.speaker.value || engine.speakers[0]?.id || 'Ryan')
  const [instruct, setInstruct] = useState(resolved.instruct.value)
  const [refSource, setRefSource] = useState<string>(resolved.voiceId.value ? `voice:${resolved.voiceId.value}` : '')
  const [refText, setRefText] = useState('')
  const [xVectorOnly, setXVectorOnly] = useState(false)
  const [designLinesText, setDesignLinesText] = useState('')
  const [saveVoiceName, setSaveVoiceName] = useState('')
  const [count, setCount] = useState(1)
  const [seed, setSeed] = useState<number | null>(null)
  const [normalize, setNormalize] = useState<SoundNormalize>(resolved.normalize.value)
  const [trimSilence, setTrimSilence] = useState<boolean>(resolved.trimSilence.value)
  const [exportFormat, setExportFormat] = useState<SoundExportFormat>('wav')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [temperature, setTemperature] = useState(resolved.sampling.temperature)
  const [topK, setTopK] = useState(resolved.sampling.topK)
  const [topP, setTopP] = useState(resolved.sampling.topP)
  const [repetitionPenalty, setRepetitionPenalty] = useState(resolved.sampling.repetitionPenalty)
  const [subtalkerTemperature, setSubtalkerTemperature] = useState(resolved.sampling.subtalkerTemperature)
  const [maxNewTokens, setMaxNewTokens] = useState(resolved.sampling.maxNewTokens)
  const [dialogueCrossfadeMs, setDialogueCrossfadeMs] = useState(0)
  const [dialogueLabel, setDialogueLabel] = useState('')
  const [keepLineClips, setKeepLineClips] = useState(false)
  const [dialogueLines, setDialogueLines] = useState<SoundDialogueLineInput[]>([
    { mode: 'custom', speaker: 'Ryan', speakerLabel: 'Ryan', text: '', instruct: '', language: 'Auto', pauseAfterMs: 350, gainDb: 0 },
    { mode: 'custom', speaker: 'Serena', speakerLabel: 'Serena', text: '', instruct: '', language: 'Auto', pauseAfterMs: 350, gainDb: 0 },
  ])

  // Sync defaults when session scope changes
  useEffect(() => {
    setVariantId(resolved.variant.value)
    setLanguage(resolved.language.value)
    setNormalize(resolved.normalize.value)
    setTrimSilence(resolved.trimSilence.value)
    if (resolved.speaker.value) setSpeaker(resolved.speaker.value)
    if (resolved.voiceId.value && !refSource) setRefSource(`voice:${resolved.voiceId.value}`)
  }, [resolved.variant.value, resolved.language.value, resolved.normalize.value, resolved.trimSilence.value, resolved.speaker.value, resolved.voiceId.value]) // eslint-disable-line react-hooks/exhaustive-deps

  // Handle external prefill (e.g. clicking "Clone from clip" on a clip card)
  useEffect(() => {
    if (!prefill) return
    if (prefill.mode) setMode(prefill.mode)
    if (prefill.voiceId) {
      setRefSource(`voice:${prefill.voiceId}`)
      const v = voices.find((item) => item.id === prefill.voiceId)
      if (v) setRefText(v.refText)
    } else if (prefill.sourceClipId) {
      setRefSource(`clip:${prefill.sourceClipId}`)
      const c = clips.find((item) => item.id === prefill.sourceClipId)
      if (c) setRefText(prefill.refText ?? c.text)
    }
    if (prefill.speaker) setSpeaker(prefill.speaker)
    if (prefill.instruct !== undefined) setInstruct(prefill.instruct)
    if (prefill.text !== undefined) setText(prefill.text)
    onPrefillApplied?.()
  }, [prefill, voices, clips, onPrefillApplied])

  const activeVariant = engine.variants.find((v) => v.id === variantId) ?? engine.variants[0]!
  const supportsInstruct = activeVariant.instruct
  const supportsDesign = activeVariant.modes.includes('design')

  // Enforce no dead controls: if switching to 0.6B while on design/design-clone, jump cleanly to custom
  useEffect(() => {
    if (!supportsDesign && (mode === 'design' || mode === 'design-clone')) {
      setMode('custom')
    }
  }, [supportsDesign, mode])

  function onRefSourceChange(next: string) {
    setRefSource(next)
    if (next.startsWith('voice:')) {
      const voice = voices.find((v) => v.id === next.slice(6))
      if (voice) setRefText(voice.refText)
    } else if (next.startsWith('clip:')) {
      const clip = clips.find((c) => c.id === next.slice(5))
      if (clip) setRefText(clip.text)
    }
  }

  const samplingPayload = {
    temperature,
    topK,
    topP,
    repetitionPenalty,
    subtalkerTemperature,
    maxNewTokens,
  }
  const postPayload = { normalize, trimSilence, exportFormat }

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    if (busyExternal || action.busy) return

    if (mode === 'dialogue') {
      const validLines = dialogueLines.filter((l) => l.text.trim().length > 0)
      if (!validLines.length) return
      const res = await action.run(() => generateSoundDialogue({
        data: {
          sessionId,
          label: dialogueLabel.trim() || undefined,
          engine: engine.id,
          variant: variantId,
          lines: validLines,
          crossfadeMs: dialogueCrossfadeMs,
          seed,
          sampling: samplingPayload,
          postprocess: postPayload,
          keepLineClips,
        },
      }))
      if (res) invalidateSoundAll(qc, sessionId)
      return
    }

    const lines = mode === 'design-clone'
      ? designLinesText.split('\n').map((l) => l.trim()).filter(Boolean)
      : []
    const mainText = mode === 'design-clone' ? (lines[0] ?? text.trim()) : text.trim()
    if (!mainText) return

    const voiceId = refSource.startsWith('voice:') ? refSource.slice(6) : null
    const sourceClipId = refSource.startsWith('clip:') ? refSource.slice(5) : null

    const res = await action.run(() => generateSound({
      data: {
        sessionId,
        engine: engine.id,
        variant: mode === 'design' || mode === 'design-clone' ? '1.7b' : variantId,
        mode,
        text: mainText,
        ...(mode === 'design-clone' && lines.length > 0 ? { texts: lines } : {}),
        language,
        ...(mode === 'custom' ? { speaker } : {}),
        ...(mode === 'design' || mode === 'design-clone' || (mode === 'custom' && supportsInstruct && instruct.trim())
          ? { instruct: instruct.trim() }
          : {}),
        ...(mode === 'clone' ? { voiceId, sourceClipId, refText: refText.trim() || undefined, xVectorOnly } : {}),
        ...(mode === 'design-clone' ? { refText: text.trim() || mainText } : {}),
        count: mode === 'design-clone' ? 1 : count,
        seed,
        sampling: samplingPayload,
        postprocess: postPayload,
        ...(saveVoiceName.trim() && (mode === 'design' || mode === 'design-clone')
          ? { saveVoice: { name: saveVoiceName.trim(), description: instruct.trim() } }
          : {}),
      },
    }))
    if (res) invalidateSoundAll(qc, sessionId)
  }

  const busy = busyExternal || action.busy
  const selectedSpeakerInfo = engine.speakers.find((s) => s.id === speaker)

  return (
    <form onSubmit={onSubmit} className="space-y-3 rounded-xl border border-border bg-card p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Tabs
          ariaLabel="Synthesis mode"
          variant="segmented"
          value={mode}
          onChange={(v) => setMode(v as ComposerMode)}
          items={[
            ...(supportsDesign ? [{ id: 'design', label: 'Voice Design', icon: Sparkles }] : []),
            { id: 'custom', label: 'Custom Voice', icon: Mic },
            { id: 'clone', label: 'Voice Clone', icon: Copy },
            ...(supportsDesign ? [{ id: 'design-clone', label: 'Design → Clone', icon: Wand2 }] : []),
            { id: 'dialogue', label: 'Dialogue', icon: Users },
          ]}
        />
        <div className="flex items-center gap-2">
          <Select
            aria-label="Model variant"
            containerClassName="w-36"
            className="h-7 text-small"
            value={variantId}
            onChange={(e) => setVariantId(e.target.value)}
          >
            {engine.variants.map((v) => (
              <option key={v.id} value={v.id}>{v.label}</option>
            ))}
          </Select>
          {resolved.model.value && (
            <Badge tone="good" title={`Weightroom model override: ${resolved.model.value}`}>
              {resolved.model.value.split('/').pop()}
            </Badge>
          )}
        </div>
      </div>

      {/* Mode-specific controls */}
      {mode === 'design' && (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-medium text-muted-foreground">Presets:</span>
            {VOICE_DESIGN_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setInstruct(p.instruct)}
                className="rounded-full border border-border px-2 py-0.5 text-[11px] text-muted-foreground hover:border-primary/60 hover:text-foreground"
              >
                {p.label}
              </button>
            ))}
          </div>
          <label className="block space-y-1">
            <span className="text-small font-medium">Voice description (age, gender, pitch, timbre, pacing, emotion)</span>
            <Textarea
              rows={2}
              value={instruct}
              onChange={(e) => setInstruct(e.target.value)}
              placeholder="e.g. A warm, confident 35-year-old female voice with a slight husky edge, measured cadence, and subtle smile in her tone."
            />
          </label>
          <label className="block space-y-1">
            <span className="text-small font-medium">Text to speak</span>
            <Textarea
              rows={2}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Type the dialogue or narration to synthesize…"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[11px] text-muted-foreground">Save designed voice to Voice Bank (optional)</span>
            <Input value={saveVoiceName} onChange={(e) => setSaveVoiceName(e.target.value)} placeholder="Leave blank or enter a cast name, e.g. Lady Isolde" />
          </label>
        </div>
      )}

      {mode === 'custom' && (
        <div className="space-y-2.5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="block space-y-1">
              <span className="text-small font-medium">Studio speaker</span>
              <Select value={speaker} onChange={(e) => setSpeaker(e.target.value)}>
                {engine.speakers.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label} — {s.nativeLanguage}{s.dialect ? ` (${s.dialect})` : ''}
                  </option>
                ))}
              </Select>
              {selectedSpeakerInfo && <p className="text-[11px] text-muted-foreground">{selectedSpeakerInfo.description}</p>}
            </label>
            <label className="block space-y-1">
              <span className="text-small font-medium">Language</span>
              <Select value={language} onChange={(e) => setLanguage(e.target.value)}>
                {engine.languages.map((lang) => <option key={lang} value={lang}>{lang}</option>)}
              </Select>
            </label>
          </div>
          {supportsInstruct ? (
            <label className="block space-y-1">
              <span className="text-small font-medium">Emotion / style direction (optional · 1.7B)</span>
              <Input
                value={instruct}
                onChange={(e) => setInstruct(e.target.value)}
                placeholder="e.g. Speak in a hushed, urgent whisper with rising tension"
              />
            </label>
          ) : (
            <p className="text-[11px] text-muted-foreground">
              0.6B Fast runs clean studio speakers without style instructions. Switch to 1.7B Flagship to direct emotion and delivery.
            </p>
          )}
          <label className="block space-y-1">
            <span className="text-small font-medium">Text to speak</span>
            <Textarea rows={2} value={text} onChange={(e) => setText(e.target.value)} placeholder="Type what the speaker should say…" />
          </label>
        </div>
      )}

      {mode === 'clone' && (
        <div className="space-y-2.5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="block space-y-1">
              <span className="text-small font-medium">Reference voice (Voice Bank or session clip)</span>
              <Select value={refSource} onChange={(e) => onRefSourceChange(e.target.value)}>
                <option value="">Choose a voice or clip…</option>
                {voices.length > 0 && (
                  <optgroup label="Workspace Voice Bank">
                    {voices.map((v) => (
                      <option key={v.id} value={`voice:${v.id}`}>{v.name} ({v.language} · {v.metrics.seconds.toFixed(1)}s)</option>
                    ))}
                  </optgroup>
                )}
                {clips.length > 0 && (
                  <optgroup label="Clips in this session">
                    {clips.map((c) => (
                      <option key={c.id} value={`clip:${c.id}`}>{c.label} ({c.seconds.toFixed(1)}s)</option>
                    ))}
                  </optgroup>
                )}
              </Select>
            </label>
            <label className="block space-y-1">
              <span className="text-small font-medium">Target language</span>
              <Select value={language} onChange={(e) => setLanguage(e.target.value)}>
                {engine.languages.map((lang) => <option key={lang} value={lang}>{lang}</option>)}
              </Select>
            </label>
          </div>
          <div className="flex items-center justify-between rounded-md border border-border px-3 py-2">
            <div>
              <div className="text-small font-medium">X-vector only mode</div>
              <div className="text-[11px] text-muted-foreground">Clone without transcript or across different languages (slightly lower fidelity than full ICL).</div>
            </div>
            <Switch checked={xVectorOnly} onCheckedChange={setXVectorOnly} />
          </div>
          {!xVectorOnly && (
            <label className="block space-y-1">
              <span className="text-small font-medium">Reference transcript (exact words spoken in the reference audio)</span>
              <Input value={refText} onChange={(e) => setRefText(e.target.value)} placeholder="Auto-filled from Voice Bank or clip text — verify it matches the reference audio." />
            </label>
          )}
          <label className="block space-y-1">
            <span className="text-small font-medium">New text to speak in this voice</span>
            <Textarea rows={2} value={text} onChange={(e) => setText(e.target.value)} placeholder="Type the new line(s) for the cloned voice…" />
          </label>
        </div>
      )}

      {mode === 'design-clone' && (
        <div className="space-y-2.5">
          <p className="text-[11px] text-muted-foreground">
            Designs a unique voice reference with 1.7B VoiceDesign, then locks it with 1.7B Base so every line below stays 100% consistent.
          </p>
          <label className="block space-y-1">
            <span className="text-small font-medium">Voice description (VoiceDesign)</span>
            <Textarea rows={2} value={instruct} onChange={(e) => setInstruct(e.target.value)} placeholder="Describe gender, age, timbre, pitch, rhythm, and character…" />
          </label>
          <label className="block space-y-1">
            <span className="text-small font-medium">Audition reference line (5–10s spoken line used to lock the voice)</span>
            <Input value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. Hold steady now — we only get one shot at opening the vault before sunrise." />
          </label>
          <label className="block space-y-1">
            <span className="text-small font-medium">Lines to synthesize in the locked voice (one line per row)</span>
            <Textarea rows={3} value={designLinesText} onChange={(e) => setDesignLinesText(e.target.value)} placeholder={'Line 1: Welcome to the harbor.\nLine 2: Keep your lantern low and follow me.'} />
          </label>
          <label className="block space-y-1">
            <span className="text-[11px] text-muted-foreground">Save locked voice to Workspace Voice Bank (optional)</span>
            <Input value={saveVoiceName} onChange={(e) => setSaveVoiceName(e.target.value)} placeholder="e.g. Harbor Master" />
          </label>
        </div>
      )}

      {mode === 'dialogue' && (
        <div className="space-y-2.5">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
            <label className="space-y-1 sm:col-span-2">
              <span className="text-[11px] font-medium text-muted-foreground">Scene label (optional)</span>
              <Input value={dialogueLabel} onChange={(e) => setDialogueLabel(e.target.value)} placeholder="e.g. Tavern Negotiation Scene" />
            </label>
            <label className="space-y-1">
              <span className="text-[11px] font-medium text-muted-foreground">Crossfade (ms)</span>
              <NumberBox ariaLabel="Crossfade ms" value={dialogueCrossfadeMs} min={0} max={2000} integer unit="ms" onCommit={setDialogueCrossfadeMs} className="w-full" />
            </label>
          </div>
          <div className="space-y-2">
            {dialogueLines.map((line, idx) => (
              <div key={idx} className="space-y-2 rounded-lg border border-border bg-background p-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-[11px] text-muted-foreground">#{idx + 1}</span>
                  <Select
                    containerClassName="w-32"
                    className="h-7 text-small"
                    value={line.mode}
                    onChange={(e) => setDialogueLines((prev) => prev.map((l, i) => i === idx ? { ...l, mode: e.target.value as 'custom' | 'design' | 'clone' } : l))}
                  >
                    <option value="custom">Custom speaker</option>
                    <option value="clone">Voice Bank</option>
                    <option value="design">Voice Design</option>
                  </Select>
                  {line.mode === 'custom' && (
                    <Select
                      containerClassName="w-36"
                      className="h-7 text-small"
                      value={line.speaker ?? 'Ryan'}
                      onChange={(e) => setDialogueLines((prev) => prev.map((l, i) => i === idx ? { ...l, speaker: e.target.value, speakerLabel: e.target.value } : l))}
                    >
                      {engine.speakers.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
                    </Select>
                  )}
                  {line.mode === 'clone' && (
                    <Select
                      containerClassName="w-44"
                      className="h-7 text-small"
                      value={line.voiceId ?? ''}
                      onChange={(e) => {
                        const voice = voices.find((v) => v.id === e.target.value)
                        setDialogueLines((prev) => prev.map((l, i) => i === idx ? { ...l, voiceId: e.target.value || null, speakerLabel: voice?.name ?? l.speakerLabel } : l))
                      }}
                    >
                      <option value="">Pick Voice Bank…</option>
                      {voices.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
                    </Select>
                  )}
                  {line.mode === 'design' && (
                    <Input
                      className="h-7 w-36 text-small"
                      value={line.speakerLabel ?? ''}
                      onChange={(e) => setDialogueLines((prev) => prev.map((l, i) => i === idx ? { ...l, speakerLabel: e.target.value } : l))}
                      placeholder="Character name"
                    />
                  )}
                  <label className="ml-auto flex items-center gap-1 text-[11px] text-muted-foreground">
                    Pause
                    <NumberBox ariaLabel="Pause ms" value={line.pauseAfterMs ?? 350} min={0} max={10000} integer unit="ms" className="w-16"
                      onCommit={(v) => setDialogueLines((prev) => prev.map((l, i) => i === idx ? { ...l, pauseAfterMs: v } : l))} />
                  </label>
                  <Button
                    type="button"
                    size="icon-sm"
                    variant="ghost"
                    aria-label="Remove dialogue line"
                    disabled={dialogueLines.length <= 1}
                    onClick={() => setDialogueLines((prev) => prev.filter((_, i) => i !== idx))}
                  >
                    <Trash2 className="size-3.5 text-muted-foreground" />
                  </Button>
                </div>
                {(line.mode === 'design' || (line.mode === 'custom' && supportsInstruct)) && (
                  <Input
                    className="h-7 text-small"
                    value={line.instruct ?? ''}
                    onChange={(e) => setDialogueLines((prev) => prev.map((l, i) => i === idx ? { ...l, instruct: e.target.value } : l))}
                    placeholder={line.mode === 'design' ? 'Voice description (required for VoiceDesign)…' : 'Emotion/delivery direction (optional)…'}
                  />
                )}
                <Input
                  value={line.text}
                  onChange={(e) => setDialogueLines((prev) => prev.map((l, i) => i === idx ? { ...l, text: e.target.value } : l))}
                  placeholder="Line dialogue text…"
                />
              </div>
            ))}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={() => setDialogueLines((prev) => [...prev, { mode: 'custom', speaker: 'Aiden', speakerLabel: 'Aiden', text: '', instruct: '', language: 'Auto', pauseAfterMs: 350, gainDb: 0 }])}
              >
                <Plus className="size-3" /> Add line
              </Button>
              <label className="flex items-center gap-2 text-[11px] text-muted-foreground">
                <Switch checked={keepLineClips} onCheckedChange={setKeepLineClips} /> Also save individual line clips
              </label>
            </div>
          </div>
        </div>
      )}

      {/* Shared footer bar: language (for design/design-clone), takes, seed, advanced toggle, Generate button */}
      <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3">
        {(mode === 'design' || mode === 'design-clone') && (
          <Select aria-label="Language" containerClassName="w-32" className="h-7 text-small" value={language} onChange={(e) => setLanguage(e.target.value)}>
            {engine.languages.map((lang) => <option key={lang} value={lang}>{lang}</option>)}
          </Select>
        )}
        {mode !== 'dialogue' && mode !== 'design-clone' && (
          <label className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
            Takes
            <NumberBox ariaLabel="Takes count" value={count} min={1} max={4} integer onCommit={setCount} className="w-12" />
          </label>
        )}
        <label className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
          Seed
          <NumberBox ariaLabel="Seed" value={seed} allowEmpty min={0} max={2147483647} integer placeholder="random" onCommit={setSeed} className="w-24" />
        </label>
        <Select aria-label="Loudness" containerClassName="w-28" className="h-7 text-small" value={normalize} onChange={(e) => setNormalize(e.target.value as SoundNormalize)}>
          {SOUND_NORMALIZE_MODES.map((m) => <option key={m} value={m}>{m}</option>)}
        </Select>
        <Select aria-label="Export" containerClassName="w-20" className="h-7 text-small" value={exportFormat} onChange={(e) => setExportFormat(e.target.value as SoundExportFormat)}>
          {SOUND_EXPORT_FORMATS.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
        </Select>
        <button
          type="button"
          onClick={() => setShowAdvanced((s) => !s)}
          className="inline-flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
        >
          {showAdvanced ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
          Sampling
        </button>

        <Button type="submit" size="sm" disabled={busy} className="ml-auto">
          {busy ? <LoaderCircle className="size-3.5 animate-spin" /> : <Sparkles className="size-3.5" />}
          {mode === 'dialogue' ? 'Synthesize dialogue' : mode === 'design-clone' ? 'Design & Clone' : count > 1 ? `Generate ${count} takes` : 'Generate'}
        </Button>
      </div>

      {showAdvanced && (
        <div className="grid grid-cols-2 gap-3 rounded-lg border border-border bg-muted/20 p-3 sm:grid-cols-3 lg:grid-cols-6">
          <label className="space-y-1 text-[11px] text-muted-foreground">
            <span>Temperature</span>
            <NumberBox ariaLabel="Temperature" value={temperature} min={SOUND_BOUNDS.temperature.min} max={SOUND_BOUNDS.temperature.max} step={0.05} onCommit={setTemperature} className="w-full" />
          </label>
          <label className="space-y-1 text-[11px] text-muted-foreground">
            <span>Top K</span>
            <NumberBox ariaLabel="Top K" value={topK} min={SOUND_BOUNDS.topK.min} max={SOUND_BOUNDS.topK.max} integer onCommit={setTopK} className="w-full" />
          </label>
          <label className="space-y-1 text-[11px] text-muted-foreground">
            <span>Top P</span>
            <NumberBox ariaLabel="Top P" value={topP} min={SOUND_BOUNDS.topP.min} max={SOUND_BOUNDS.topP.max} step={0.05} onCommit={setTopP} className="w-full" />
          </label>
          <label className="space-y-1 text-[11px] text-muted-foreground">
            <span>Rep penalty</span>
            <NumberBox ariaLabel="Repetition penalty" value={repetitionPenalty} min={SOUND_BOUNDS.repetitionPenalty.min} max={SOUND_BOUNDS.repetitionPenalty.max} step={0.01} onCommit={setRepetitionPenalty} className="w-full" />
          </label>
          <label className="space-y-1 text-[11px] text-muted-foreground">
            <span>Sub-talker temp</span>
            <NumberBox ariaLabel="Sub-talker temperature" value={subtalkerTemperature} min={SOUND_BOUNDS.temperature.min} max={SOUND_BOUNDS.temperature.max} step={0.05} onCommit={setSubtalkerTemperature} className="w-full" />
          </label>
          <label className="space-y-1 text-[11px] text-muted-foreground">
            <span>Max tokens</span>
            <NumberBox ariaLabel="Max new tokens" value={maxNewTokens} min={SOUND_BOUNDS.maxNewTokens.min} max={SOUND_BOUNDS.maxNewTokens.max} integer onCommit={setMaxNewTokens} className="w-full" />
          </label>
          <label className="col-span-full flex items-center gap-2 text-[11px] text-muted-foreground">
            <Switch checked={trimSilence} onCheckedChange={setTrimSilence} /> Trim leading/trailing silence
          </label>
        </div>
      )}

      {action.error && <ErrorLine variant="banner" message={action.error} onClear={action.clear} />}
    </form>
  )
}
