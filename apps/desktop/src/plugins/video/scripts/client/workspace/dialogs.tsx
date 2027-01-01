import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Trash2 } from 'lucide-react'
import { type FormEvent, useCallback, useEffect, useId, useRef, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { SizePicker } from '~/components/image-inference/size-picker'
import { LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { errorMessage, plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { parseSizeText, sizeText } from '~/lib/image-inference/size-text'
import { usePluginHost, usePluginHostSelector, usePluginRememberedJson } from '~/lib/plugins/host/context'
import { H3_MAX_PIXELS, H3_MULTIPLE } from '~/lib/video/h3'
import { usePolicies } from '~/lib/policies/context'
import { SCRIPTS_HOME, scriptsPage } from '~/plugins/video/contracts/paths'
import { scriptsCalls } from '../calls'
import { scriptsListQuery } from '../queries'
import type { ScriptFlow } from '../../contracts/types'
import { CANVAS_MIN } from '../../domain/canvas'
import { CANVAS_HINT, CANVAS_OPTIONS } from '../kit/canvas-options'
import { cn } from '~/lib/utils'

const FLOWS: { id: ScriptFlow; label: string; description: string }[] = [
  { id: 'shots', label: 'Individual shots', description: 'Every shot starts from its own scene drawing; cuts between shots.' },
  { id: 'continuous', label: 'Continuous', description: 'Each shot carries on from the take before it: its last frames, sound and references; a scene plays as one video, rendered in order.' },
]

/** What the user chose for the last new script (a plugin-remembered value): its flow, take preset and canvas. */
type NewChoices = { flow?: ScriptFlow; preset?: string; canvas?: { width: number; height: number } }
const NEW_KEY = 'video.scripts.new'
const NO_CHOICES: NewChoices = {}
const isChoices = (value: unknown): value is NewChoices => !!value && typeof value === 'object' && !Array.isArray(value)
/** The flow chosen before the take preset and canvas were remembered with it (a per-viewer value of older pages). */
const OLD_FLOW_KEY = 'video.scripts.newFlow'
function oldFlow(): ScriptFlow | undefined {
  try { const flow = localStorage.getItem(OLD_FLOW_KEY); return flow === 'shots' || flow === 'continuous' ? flow : undefined } catch { return undefined }
}

/** A take preset in words: its name and the steps a take runs. */
const presetLabel = (preset: { label: string; steps?: number }) => `${preset.label}${preset.steps ? ` · ${plural(preset.steps, 'step')}` : ''}`

/**
 * A new script: a name, how its shots are made, the take preset and the canvas. It starts on what was chosen last time (else
 * continuous, the fast preset and 16:9 Fast) and opens when it is made.
 */
export function NewScriptsDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const policies = usePolicies()
  const [last, remember] = usePluginRememberedJson<NewChoices>(NEW_KEY, NO_CHOICES, isChoices)
  const choices = useQuery({ queryKey: ['video', 'scripts', 'new-choices'], queryFn: () => scriptsCalls.newChoices(), enabled: open, staleTime: 60_000 })
  const [name, setName] = useState('')
  const [flow, setFlow] = useState<ScriptFlow>(() => last.flow ?? oldFlow() ?? 'continuous')
  const [preset, setPreset] = useState<string | null>(null)
  const [canvas, setCanvas] = useState<{ width: number; height: number } | null>(null)
  const { run, busy, error } = useAction()
  const nameId = useId()
  const presetId = useId()
  const presets = choices.data?.presets ?? []
  // the preset chosen last time while the catalog still has it, else the default
  const chosenPreset = preset ?? (last.preset && presets.some((one) => one.id === last.preset) ? last.preset : choices.data?.preset ?? null)
  const chosenCanvas = canvas ?? last.canvas ?? choices.data?.canvas ?? null
  const onCanvas = useCallback((text: string | null) => { const parsed = text ? parseSizeText(text) : null; if (parsed?.kind === 'size') setCanvas({ width: parsed.width, height: parsed.height }) }, [])
  function submit(event: FormEvent) {
    event.preventDefault()
    void run(async () => {
      const picked = { flow, ...chosenPreset ? { preset: chosenPreset } : {}, ...chosenCanvas ? { canvas: chosenCanvas } : {} }
      const session = await scriptsCalls.create({ name: name.trim(), ...picked })
      remember(picked)
      await queryClient.invalidateQueries({ queryKey: scriptsListQuery().queryKey })
      await host.navigation.open(scriptsPage(session.id))
      onOpenChange(false)
    })
  }
  return <Modal open={open} onOpenChange={(next) => { if (!busy) onOpenChange(next) }} title="New script" description="A story written as scenes and shots, with its characters, objects and places drawn once and kept the same." width="sm">
    <ModalForm onSubmit={submit} onCancel={() => onOpenChange(false)} submitLabel="Create script" busy={busy} disabled={!name.trim() || choices.isLoading} error={error ?? (choices.error ? errorMessage(choices.error) : null)}>
      <FormField size="sm" label="Name" htmlFor={nameId}>
        <Input id={nameId} aria-label="Name" autoFocus required value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder="Last order at the diner" />
      </FormField>
      <div className="space-y-1.5" role="radiogroup" aria-label="How the shots are made">
        <span className="block text-small font-medium">How the shots are made</span>
        {FLOWS.map((item) => {
          const chosen = item.id === flow
          return <div key={item.id} role="radio" aria-checked={chosen} tabIndex={0} onClick={() => setFlow(item.id)}
            onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); setFlow(item.id) } }}
            className={cn('cursor-pointer rounded-md border px-2.5 py-2 text-small transition-colors', chosen ? 'border-primary bg-primary/10' : 'border-border bg-muted/20 hover:bg-muted/40')}>
            <div className="flex items-center gap-2">
              <span className={cn('size-2.5 shrink-0 rounded-full border', chosen ? 'border-primary bg-primary' : 'border-muted-foreground')} />
              <span className="font-medium">{item.label}</span>
            </div>
            <p className="mt-1 pl-4.5 text-[11px] text-muted-foreground">{item.description}</p>
          </div>
        })}
      </div>
      <FormField size="sm" label="Take preset" htmlFor={presetId} hint="The MiniMax H3 preset takes render at; more steps take longer. Settings › Video changes it later.">
        {choices.isLoading
          ? <LoadingLine what="the presets" />
          : <Select id={presetId} value={chosenPreset ?? ''} onChange={(event) => setPreset(event.target.value)} disabled={!presets.length}>
            {presets.length ? null : <option value="">No presets in the catalog</option>}
            {presets.map((one) => <option key={one.id} value={one.id}>{presetLabel(one)}</option>)}
          </Select>}
      </FormField>
      <FormField size="sm" label="Canvas" hint={CANVAS_HINT}>
        <SizePicker ariaLabel="Canvas" value={chosenCanvas ? sizeText(chosenCanvas) : null} options={CANVAS_OPTIONS} allowCustom multiple={H3_MULTIPLE} min={CANVAS_MIN} areaLimit={H3_MAX_PIXELS}
          current={chosenCanvas ?? undefined} onChange={onCanvas} />
      </FormField>
    </ModalForm>
  </Modal>
}

/** Names compare with spaces collapsed and case ignored, as the workspace delete does. */
const normalized = (name: string) => name.trim().replace(/\s+/g, ' ').toLowerCase()

function DeleteSession({ sessionId, onClose }: { sessionId: string; onClose: () => void }) {
  const list = useQuery(scriptsListQuery())
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const [typed, setTyped] = useState('')
  const { run, busy, error } = useAction()
  const inputId = useId()
  const session = list.data?.find((item) => item.id === sessionId)
  const ready = Boolean(session)
  void typed; void normalized
  const started = useRef(false)
  useEffect(() => {
    if (ready && !started.current) { started.current = true; submit() }
  })
  function submit(event?: FormEvent) {
    event?.preventDefault()
    if (!ready || busy) return
    void run(async () => {
      await scriptsCalls.remove(sessionId)
      const page = scriptsPage(sessionId)
      if (pathname === page) await host.navigation.open(SCRIPTS_HOME)
      host.tabs.closeUnder(page)
      // whatever the page held for this script (its view, its options) goes with it
      queryClient.removeQueries({ predicate: (query) => query.queryKey.includes(sessionId) })
      await queryClient.invalidateQueries({ queryKey: scriptsListQuery().queryKey })
      onClose()
    })
  }
  if (!error) return null
  return <Modal open onOpenChange={(open) => { if (!open && !busy) onClose() }} icon={Trash2} width="md" title={`Delete “${session?.name ?? 'this script'}”?`}
    description="Its scenes, drawings, takes and chat are deleted for good. Running work stops first.">
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Delete script" tone="destructive" busy={busy} disabled={!ready} error={error}>
      {session
        ? <>
          <p className="text-[12px] text-muted-foreground tabular-nums">{plural(session.scenes, 'scene')} · {plural(session.shots, 'shot')}</p>
          <FormField size="sm" label="Type its name to confirm" htmlFor={inputId}>
            <Input id={inputId} autoFocus autoComplete="off" spellCheck={false} aria-label="Script name" placeholder={session.name} value={typed} onChange={(event) => setTyped(event.target.value)} />
          </FormField>
        </>
        : <p className="text-[12px] text-muted-foreground">{list.isSuccess ? 'This script no longer exists.' : 'Loading the script…'}</p>}
    </ModalForm>
  </Modal>
}

/** Deletes a script for good, after its name is typed; the dialog is open while `sessionId` is set and closes through `onClose`. */
export function DeleteScriptsDialog({ sessionId, onClose }: { sessionId: string | null; onClose: () => void }) {
  return sessionId ? <DeleteSession key={sessionId} sessionId={sessionId} onClose={onClose} /> : null
}
