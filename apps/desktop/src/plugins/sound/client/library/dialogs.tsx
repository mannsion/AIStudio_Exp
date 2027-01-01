import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ExternalLink, Eye, EyeOff, FolderPlus, Plus, RotateCcw, SlidersHorizontal, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { modelLibraryNavigation } from '~/lib/plugins/capabilities/model-library'
import { usePluginHost } from '~/lib/plugins/host/context'
import { soundFolderPage, soundSessionPage } from '../../contracts/paths'
import { SOUND_NORMALIZE_MODES, type SoundFolder, type SoundNormalize, type SoundScopeConfig } from '../../contracts/types'
import { SOUND_BOUNDS } from '../../domain/validation'
import type { SoundScopeTarget } from '../../server/service'
import {
  createSoundFolder, createSoundSession, setSoundScopeRules, setSoundScopeSetup, updateSoundFolder,
} from '../api'
import {
  invalidateSoundAll, soundEnginesQuery, soundEngineStatusesQuery, soundLibraryQuery,
  soundScopeViewQuery, soundVoicesQuery,
} from '../queries'

const MODE_LABELS: Record<'design' | 'custom' | 'clone' | 'design-clone', string> = {
  design: 'Voice Design (describe any voice)',
  custom: 'Custom Voice (9 studio speakers)',
  clone: 'Voice Clone (3s reference sample)',
  'design-clone': 'Design → Clone (consistent character)',
}

const NORMALIZE_LABELS: Record<SoundNormalize, string> = {
  'lufs-16': 'Broadcast (-16 LUFS)',
  'lufs-14': 'Streaming (-14 LUFS)',
  peak: 'Peak normalize (-1 dBFS)',
  none: 'Raw (no loudness leveling)',
}

export function NewSessionDialog({
  open,
  onOpenChange,
  folder = null,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  folder?: string | null
}) {
  const host = usePluginHost()
  const qc = useQueryClient()
  const library = useQuery({ ...soundLibraryQuery(), enabled: open })
  const engines = useQuery({ ...soundEnginesQuery(), enabled: open })
  const [name, setName] = useState('')
  const [concept, setConcept] = useState('')
  const [pickedFolder, setPickedFolder] = useState<string>(folder ?? '')
  const [variant, setVariant] = useState<string>('')
  const { run, busy, error, clear } = useAction()

  useEffect(() => {
    if (open) {
      setName('')
      setConcept('')
      setPickedFolder(folder ?? '')
      setVariant('')
      clear()
    }
  }, [open, folder, clear])

  const activeEngine = engines.data?.[0]

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    const created = await run(async () => createSoundSession({
      data: {
        name: name.trim(),
        concept: concept.trim() || undefined,
        folder: pickedFolder || null,
        setup: variant ? { variant } : undefined,
      },
    }))
    if (!created) return
    invalidateSoundAll(qc, created.id)
    onOpenChange(false)
    await host.navigation.open(soundSessionPage(created.id))
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title="New Sound session"
      description="Create a Sound › Make studio for designing voices, directing speech, cloning voices, and stitching audio."
      icon={Plus}
      width="md"
    >
      <ModalForm
        onSubmit={onSubmit}
        onCancel={() => onOpenChange(false)}
        submitLabel="Create session"
        busy={busy}
        disabled={!name.trim()}
        error={error}
      >
        <label className="block space-y-1">
          <span className="text-small font-medium">Session name</span>
          <Input data-autofocus value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Tavern Keeper Voices, Trailer VO, Podcast Intro" />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Concept or goal (optional)</span>
          <Textarea rows={2} value={concept} onChange={(e) => setConcept(e.target.value)} placeholder="What voices, characters, or lines are you making here? Bit sees this." />
        </label>
        <div className="grid grid-cols-2 gap-3">
          <label className="block space-y-1">
            <span className="text-small font-medium">Folder</span>
            <Select value={pickedFolder} onChange={(e) => setPickedFolder(e.target.value)}>
              <option value="">Sound › Make (root)</option>
              {(library.data?.folders ?? []).map((f) => (
                <option key={f.id} value={f.id}>{f.name}</option>
              ))}
            </Select>
          </label>
          <label className="block space-y-1">
            <span className="text-small font-medium">Model variant</span>
            <Select value={variant} onChange={(e) => setVariant(e.target.value)}>
              <option value="">Inherit default</option>
              {(activeEngine?.variants ?? []).map((v) => (
                <option key={v.id} value={v.id}>{v.label} (~{v.vramGb} GB)</option>
              ))}
            </Select>
          </label>
        </div>
      </ModalForm>
    </Modal>
  )
}

export function NewFolderDialog({
  open,
  onOpenChange,
  parent = null,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  parent?: string | null
}) {
  const host = usePluginHost()
  const qc = useQueryClient()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const { run, busy, error, clear } = useAction()

  useEffect(() => {
    if (open) { setName(''); setDescription(''); clear() }
  }, [open, clear])

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    const created = await run(() => createSoundFolder({
      data: { name: name.trim(), description: description.trim() || undefined, parent },
    }))
    if (!created) return
    invalidateSoundAll(qc)
    onOpenChange(false)
    await host.navigation.open(soundFolderPage(created.id))
  }

  return (
    <Modal open={open} onOpenChange={onOpenChange} title={parent ? 'New subfolder' : 'New folder'} description="Folders share inherited engine setup, Weightroom model overrides, loudness targets, and voice rules." icon={FolderPlus} width="sm">
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel="Create folder" busy={busy} disabled={!name.trim()} error={error}>
        <label className="block space-y-1">
          <span className="text-small font-medium">Folder name</span>
          <Input data-autofocus value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Character Cast, Japanese Dubs, Broadcast VO" />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Description (optional)</span>
          <Textarea rows={2} value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Notes about this group of sound sessions" />
        </label>
      </ModalForm>
    </Modal>
  )
}

export function RenameFolderDialog({
  open,
  onOpenChange,
  folder,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  folder: SoundFolder
}) {
  const qc = useQueryClient()
  const [name, setName] = useState(folder.name)
  const [description, setDescription] = useState(folder.description)
  const { run, busy, error, clear } = useAction()
  const hydratedFolderIdRef = useRef<string | null>(null)

  useEffect(() => {
    if (!open) {
      hydratedFolderIdRef.current = null
      return
    }
    if (hydratedFolderIdRef.current !== folder.id) {
      hydratedFolderIdRef.current = folder.id
      setName(folder.name)
      setDescription(folder.description)
      clear()
    }
  }, [open, folder.id, folder.name, folder.description, clear])

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    const updated = await run(() => updateSoundFolder({
      data: { folderId: folder.id, patch: { name: name.trim(), description: description.trim() } },
    }))
    if (!updated) return
    invalidateSoundAll(qc)
    onOpenChange(false)
  }

  return (
    <Modal open={open} onOpenChange={onOpenChange} title="Edit folder" width="sm">
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel="Save" busy={busy} disabled={!name.trim()} error={error}>
        <label className="block space-y-1">
          <span className="text-small font-medium">Folder name</span>
          <Input data-autofocus value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <label className="block space-y-1">
          <span className="text-small font-medium">Description</span>
          <Textarea rows={2} value={description} onChange={(e) => setDescription(e.target.value)} />
        </label>
      </ModalForm>
    </Modal>
  )
}

/** `/config` dialog for Library defaults, a Folder, or a Make session — shows inheritance and Weightroom checkpoints. */
export function SoundScopeSetupDialog({
  open,
  onOpenChange,
  target,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  target: SoundScopeTarget
}) {
  const host = usePluginHost()
  const qc = useQueryClient()
  const scope = useQuery({ ...soundScopeViewQuery(target), enabled: open })
  const engines = useQuery({ ...soundEnginesQuery(), enabled: open })
  const statuses = useQuery({ ...soundEngineStatusesQuery(), enabled: open })
  const voices = useQuery({ ...soundVoicesQuery(), enabled: open })
  const { run, busy, error, clear } = useAction()
  const hydratedRef = useRef(false)

  const [draft, setDraft] = useState<SoundScopeConfig>({})

  useEffect(() => {
    if (!open) {
      hydratedRef.current = false
      return
    }
    if (scope.data && !hydratedRef.current) {
      hydratedRef.current = true
      const r = scope.data.resolved
      setDraft({
        engine: r.engine.value,
        variant: r.variant.value,
        model: r.model.value,
        mode: r.mode.value,
        language: r.language.value,
        speaker: r.speaker.value,
        voiceId: r.voiceId.value,
        instruct: r.instruct.value,
        normalize: r.normalize.value,
        trimSilence: r.trimSilence.value,
        sampling: { ...r.sampling },
      })
      clear()
    }
  }, [open, scope.data, clear])

  const engine = (engines.data ?? []).find((e) => e.id === draft.engine) ?? engines.data?.[0]
  const variant = engine?.variants.find((v) => v.id === draft.variant) ?? engine?.variants[0]
  const status = (statuses.data ?? []).find((s) => s.engineId === engine?.id)
  const installedModels = (status?.installed ?? []).filter((m) => m.role !== 'tokenizer')
  const modelLibNav = host.capabilities.get(modelLibraryNavigation)
  const inherited = scope.data?.inherited

  function browseWeightroom() {
    if (modelLibNav) {
      void modelLibNav.open('browse', { families: ['qwen3-tts'], kinds: ['tts'] })
      onOpenChange(false)
    } else {
      void host.navigation.openPlugin('model-library')
    }
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    const saved = await run(() => setSoundScopeSetup({ data: { target, setup: draft } }))
    if (!saved) return
    invalidateSoundAll(qc, target.kind === 'session' ? target.sessionId : undefined)
    onOpenChange(false)
  }

  async function resetAll() {
    const saved = await run(() => setSoundScopeSetup({ data: { target, setup: {} } }))
    if (!saved) return
    invalidateSoundAll(qc, target.kind === 'session' ? target.sessionId : undefined)
    onOpenChange(false)
  }

  const fromTag = (field: keyof Pick<NonNullable<typeof scope.data>['resolved'], 'engine' | 'variant' | 'model' | 'mode' | 'language' | 'speaker' | 'normalize'>) => {
    const src = scope.data?.resolved[field]?.from
    return src && src !== scope.data?.label ? <Badge tone="muted">{src}</Badge> : null
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title={`Sound setup · ${scope.data?.label ?? ''}`}
      description="Inherited defaults flow from Library → Folder → Session. Models are loaded directly from Weightroom."
      icon={SlidersHorizontal}
      width="lg"
    >
      <ModalForm
        onSubmit={onSubmit}
        onCancel={() => onOpenChange(false)}
        submitLabel="Save setup"
        busy={busy}
        error={error}
        extra={inherited && target.kind !== 'library' ? (
          <Button type="button" variant="ghost" size="sm" onClick={resetAll} disabled={busy}>
            <RotateCcw className="size-3.5" /> Reset to inherited
          </Button>
        ) : null}
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label className="block space-y-1">
            <span className="flex items-center gap-2 text-small font-medium">Engine {fromTag('engine')}</span>
            <Select value={draft.engine ?? ''} onChange={(e) => setDraft((d) => ({ ...d, engine: e.target.value }))}>
              {(engines.data ?? []).map((e) => (
                <option key={e.id} value={e.id}>{e.label} ({e.license?.name ?? 'Open'})</option>
              ))}
            </Select>
          </label>

          <label className="block space-y-1">
            <span className="flex items-center gap-2 text-small font-medium">Variant {fromTag('variant')}</span>
            <Select
              value={draft.variant ?? ''}
              onChange={(e) => {
                const nextVarId = e.target.value
                const nextVar = engine?.variants.find((v) => v.id === nextVarId)
                setDraft((d) => ({
                  ...d,
                  variant: nextVarId,
                  mode: nextVar && d.mode && !nextVar.modes.includes(d.mode) ? nextVar.modes[0] : d.mode,
                }))
              }}
            >
              {(engine?.variants ?? []).map((v) => (
                <option key={v.id} value={v.id}>{v.label} · ~{v.vramGb} GB VRAM</option>
              ))}
            </Select>
          </label>
        </div>

        <div className="rounded-lg border border-border bg-muted/20 p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="flex items-center gap-2 text-small font-medium">
              Weightroom checkpoint override {fromTag('model')}
            </span>
            <Button type="button" variant="outline" size="xs" onClick={browseWeightroom}>
              <ExternalLink className="size-3" /> Browse Qwen3-TTS on Hugging Face
            </Button>
          </div>
          <Select
            value={draft.model ?? ''}
            onChange={(e) => setDraft((d) => ({ ...d, model: e.target.value || null }))}
          >
            <option value="">Auto (official pinned Qwen3-TTS stage in Weightroom)</option>
            {installedModels.map((m) => (
              <option key={m.viewPath} value={m.viewPath}>
                {m.name} ({m.role}{m.variantHint ? ` · ${m.variantHint}` : ''}{m.official ? '' : ' · community'})
              </option>
            ))}
          </Select>
          <p className="text-[11px] text-muted-foreground">
            Auto downloads official Qwen3-TTS weights through Weightroom on first use, or pick any community Hugging Face fine-tune installed in Weightroom.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label className="block space-y-1">
            <span className="flex items-center gap-2 text-small font-medium">Default mode {fromTag('mode')}</span>
            <Select value={draft.mode ?? 'design'} onChange={(e) => setDraft((d) => ({ ...d, mode: e.target.value as SoundScopeConfig['mode'] }))}>
              {(variant?.modes ?? ['design', 'custom', 'clone', 'design-clone']).map((m) => (
                <option key={m} value={m}>{MODE_LABELS[m]}</option>
              ))}
            </Select>
          </label>

          <label className="block space-y-1">
            <span className="flex items-center gap-2 text-small font-medium">Default language {fromTag('language')}</span>
            <Select value={draft.language ?? 'Auto'} onChange={(e) => setDraft((d) => ({ ...d, language: e.target.value }))}>
              {(engine?.languages ?? ['Auto', 'English']).map((lang) => (
                <option key={lang} value={lang}>{lang}</option>
              ))}
            </Select>
          </label>

          <label className="block space-y-1">
            <span className="flex items-center gap-2 text-small font-medium">Default built-in speaker {fromTag('speaker')}</span>
            <Select value={draft.speaker ?? ''} onChange={(e) => setDraft((d) => ({ ...d, speaker: e.target.value }))}>
              {(engine?.speakers ?? []).map((s) => (
                <option key={s.id} value={s.id}>{s.label} ({s.nativeLanguage}{s.dialect ? ` · ${s.dialect}` : ''})</option>
              ))}
            </Select>
          </label>

          <label className="block space-y-1">
            <span className="text-small font-medium">Default Voice Bank voice</span>
            <Select value={draft.voiceId ?? ''} onChange={(e) => setDraft((d) => ({ ...d, voiceId: e.target.value || null }))}>
              <option value="">None selected</option>
              {(voices.data ?? []).map((voice) => (
                <option key={voice.id} value={voice.id}>{voice.name} ({voice.language} · {voice.metrics.seconds.toFixed(1)}s)</option>
              ))}
            </Select>
          </label>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label className="block space-y-1">
            <span className="flex items-center gap-2 text-small font-medium">Loudness target {fromTag('normalize')}</span>
            <Select value={draft.normalize ?? 'lufs-16'} onChange={(e) => setDraft((d) => ({ ...d, normalize: e.target.value as SoundNormalize }))}>
              {SOUND_NORMALIZE_MODES.map((m) => <option key={m} value={m}>{NORMALIZE_LABELS[m]}</option>)}
            </Select>
          </label>

          <div className="flex items-center justify-between rounded-md border border-border px-3 py-2 self-end h-9">
            <span className="text-small">Trim dead silence</span>
            <Switch checked={Boolean(draft.trimSilence)} onCheckedChange={(v) => setDraft((d) => ({ ...d, trimSilence: v }))} />
          </div>
        </div>

        <div className="space-y-2 rounded-lg border border-border p-3">
          <div className="text-small font-medium">Default sampling (Qwen3-TTS Talker & Sub-Talker)</div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <label className="space-y-1 text-[11px] text-muted-foreground">
              <span>Temperature</span>
              <NumberBox ariaLabel="Temperature" value={draft.sampling?.temperature ?? 0.9} min={SOUND_BOUNDS.temperature.min} max={SOUND_BOUNDS.temperature.max} step={0.05}
                onCommit={(value) => setDraft((d) => ({ ...d, sampling: { ...d.sampling, temperature: value } }))} className="w-full" />
            </label>
            <label className="space-y-1 text-[11px] text-muted-foreground">
              <span>Top K</span>
              <NumberBox ariaLabel="Top K" value={draft.sampling?.topK ?? 50} min={SOUND_BOUNDS.topK.min} max={SOUND_BOUNDS.topK.max} integer
                onCommit={(value) => setDraft((d) => ({ ...d, sampling: { ...d.sampling, topK: value } }))} className="w-full" />
            </label>
            <label className="space-y-1 text-[11px] text-muted-foreground">
              <span>Top P</span>
              <NumberBox ariaLabel="Top P" value={draft.sampling?.topP ?? 1.0} min={SOUND_BOUNDS.topP.min} max={SOUND_BOUNDS.topP.max} step={0.05}
                onCommit={(value) => setDraft((d) => ({ ...d, sampling: { ...d.sampling, topP: value } }))} className="w-full" />
            </label>
            <label className="space-y-1 text-[11px] text-muted-foreground">
              <span>Repetition penalty</span>
              <NumberBox ariaLabel="Repetition penalty" value={draft.sampling?.repetitionPenalty ?? 1.05} min={SOUND_BOUNDS.repetitionPenalty.min} max={SOUND_BOUNDS.repetitionPenalty.max} step={0.01}
                onCommit={(value) => setDraft((d) => ({ ...d, sampling: { ...d.sampling, repetitionPenalty: value } }))} className="w-full" />
            </label>
          </div>
        </div>
      </ModalForm>
    </Modal>
  )
}

/** `/rules` dialog for Library, Folder, or Session sound rules (Bit reads active rules on every turn). */
export function SoundRulesDialog({
  open,
  onOpenChange,
  target,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  target: SoundScopeTarget
}) {
  const qc = useQueryClient()
  const scope = useQuery({ ...soundScopeViewQuery(target), enabled: open })
  const [rules, setRules] = useState<string[]>([])
  const [hidden, setHidden] = useState<Set<string>>(new Set())
  const [newRule, setNewRule] = useState('')
  const { run, busy, error, clear } = useAction()
  const hydratedRef = useRef(false)

  useEffect(() => {
    if (!open) {
      hydratedRef.current = false
      return
    }
    if (scope.data && !hydratedRef.current) {
      hydratedRef.current = true
      setRules(scope.data.ownRules)
      setHidden(new Set(scope.data.hiddenRules))
      setNewRule('')
      clear()
    }
  }, [open, scope.data, clear])

  const inheritedRules = (scope.data?.resolved.rules ?? []).filter((r) => r.inherited)

  function addRule() {
    const trimmed = newRule.trim()
    if (!trimmed) return
    setRules((prev) => [...prev, trimmed])
    setNewRule('')
  }

  function toggleHidden(text: string) {
    setHidden((prev) => {
      const next = new Set(prev)
      if (next.has(text)) next.delete(text)
      else next.add(text)
      return next
    })
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    const saved = await run(() => setSoundScopeRules({
      data: { target, rules, hiddenRules: target.kind === 'library' ? undefined : [...hidden] },
    }))
    if (!saved) return
    invalidateSoundAll(qc, target.kind === 'session' ? target.sessionId : undefined)
    onOpenChange(false)
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title={`Sound rules · ${scope.data?.label ?? ''}`}
      description="Bit follows these vocal direction, pronunciation, casting, and loudness rules automatically."
      width="md"
    >
      <ModalForm onSubmit={onSubmit} onCancel={() => onOpenChange(false)} submitLabel="Save rules" busy={busy} error={error}>
        <div className="space-y-2">
          <div className="text-small font-medium">Rules here</div>
          <div className="flex gap-2">
            <Input
              data-autofocus
              value={newRule}
              onChange={(e) => setNewRule(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); addRule() } }}
              placeholder="e.g. Keep narrator warm, unhurried, and -16 LUFS broadcast level"
            />
            <Button type="button" size="sm" variant="secondary" onClick={addRule} disabled={!newRule.trim()}>Add</Button>
          </div>
          {rules.length === 0 ? (
            <p className="text-small text-muted-foreground">No rules written at this level yet.</p>
          ) : (
            <ul className="space-y-1.5">
              {rules.map((rule, index) => (
                <li key={index} className="flex items-center gap-2 rounded-md border border-border bg-card px-2.5 py-1.5 text-small">
                  <span className="min-w-0 flex-1">{rule}</span>
                  <Button type="button" size="icon-sm" variant="ghost" aria-label="Remove rule" onClick={() => setRules((prev) => prev.filter((_, i) => i !== index))}>
                    <Trash2 className="size-3.5 text-muted-foreground" />
                  </Button>
                </li>
              ))}
            </ul>
          )}
        </div>

        {inheritedRules.length > 0 && (
          <div className="space-y-2 pt-2 border-t border-border">
            <div className="text-small font-medium">Inherited rules</div>
            <ul className="space-y-1.5">
              {inheritedRules.map((rule) => {
                const isHidden = hidden.has(rule.text)
                return (
                  <li key={`${rule.source}:${rule.text}`} className="flex items-center gap-2 rounded-md border border-border/60 bg-muted/20 px-2.5 py-1.5 text-small">
                    <span className={isHidden ? 'min-w-0 flex-1 line-through text-muted-foreground' : 'min-w-0 flex-1'}>
                      {rule.text}
                    </span>
                    <Badge tone="muted">{rule.source}</Badge>
                    <Button type="button" size="icon-sm" variant="ghost" aria-label={isHidden ? 'Re-enable inherited rule' : 'Hide inherited rule here'} onClick={() => toggleHidden(rule.text)}>
                      {isHidden ? <EyeOff className="size-3.5 text-muted-foreground" /> : <Eye className="size-3.5 text-muted-foreground" />}
                    </Button>
                  </li>
                )
              })}
            </ul>
          </div>
        )}
      </ModalForm>
    </Modal>
  )
}
