import { LoaderCircle, Play, TriangleAlert } from 'lucide-react'
import { type RefObject, useCallback, useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { SizePicker, type SizeOption } from '~/components/image-inference/size-picker'
import { NumberBox } from '~/components/ui/number-input'
import { Switch } from '~/components/ui/switch'
import { Textarea } from '~/components/ui/textarea'
import { usePolicies } from '~/lib/policies/context'
import { DETAIL_MAX_REFERENCES, type DetailReference, type DetailRequest } from '~/plugins/image-edit/contracts/detail'
import { checkInstruction } from './detail-common'
import { MovesMenu } from './moves-menu'
import type { DetailState } from './session-state'

const SIZE_OPTIONS: readonly SizeOption[] = ['1:1', '4:3', '3:4', '3:2', '2:3', '16:9', '9:16'].map((aspect) => ({ label: aspect, value: aspect }))
const COUNT_MAX = 8

/**
 * The instruction under the viewer: the text (`{{name}}` puts a reference in), the references as chips, how many variations,
 * Keep identity, the shape, Run (Ctrl+Enter) and the Moves menu. It says which references the text uses as image 2, 3…
 * and warns over seven or on a name no reference has, before anything is sent.
 */
export function InstructionBar({ text, onText, area, references, state, canRun, busy, onInsert, onRun }: {
  text: string
  onText: (text: string) => void
  area: RefObject<HTMLTextAreaElement | null>
  references: readonly DetailReference[]
  state: DetailState
  /** a picture to edit exists and is finished */
  canRun: boolean
  busy: boolean
  onInsert: (name: string) => void
  onRun: (request: DetailRequest, count: number, label?: string) => Promise<void>
}) {
  const policies = usePolicies()
  const [count, setCount] = useState(1)
  const check = useMemo(() => checkInstruction(text, references), [text, references])
  const { size, setSize } = state
  // the page keeps "same" for the picture's own shape; the picker keeps that as its Auto (null)
  const changeSize = useCallback((next: string | null) => setSize(next ?? 'same'), [setSize])
  const trimmed = text.trim()
  const blocked = !canRun || busy || !trimmed || check.over || check.unknown.length > 0
  const reason = !canRun ? 'Set a finished main picture first' : !trimmed ? 'Write an instruction' : check.over ? `At most ${DETAIL_MAX_REFERENCES} references a run` : check.unknown.length ? 'A name matches no reference' : ''

  function run() {
    if (blocked) return
    void onRun({ operation: 'edit', instruction: trimmed, ...(state.keep ? { keepIdentity: true } : {}), ...(state.size !== 'same' ? { size: state.size } : {}) }, count)
  }

  return <div className="flex shrink-0 flex-col gap-1.5 border-t border-border px-3 py-2">
    <div className="flex flex-wrap items-center gap-1">
      {references.map((reference) => <button key={reference.id} type="button" title={reference.note || `Put {{${reference.name}}} in the instruction`} onClick={() => onInsert(reference.name)}
        className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[11px] text-primary outline-none hover:bg-primary/20 focus-visible:ring-2 focus-visible:ring-ring">{`{{${reference.name}}}`}</button>)}
      {references.length === 0 ? <span className="text-[11px] text-muted-foreground">References on the shelf appear here as chips.</span> : null}
    </div>
    <Textarea ref={area} aria-label="Instruction" rows={2} value={text} maxLength={policies.validation.instructionChars} onChange={(event) => onText(event.target.value)}
      onKeyDown={(event) => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); run() } }}
      placeholder="Say what to change: put {{hat}} on the man, make it night…" className="min-h-0 resize-none" />
    {check.used.length || check.unknown.length || check.over
      ? <p role={check.over || check.unknown.length ? 'alert' : 'status'} className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px]">
          {check.used.length ? <span className="text-muted-foreground">image 1 is the main picture{check.used.map((item, index) => <span key={item.id}>{' · '}image {index + 2} is <span className="font-mono">{item.name}</span></span>)}</span> : null}
          {check.unknown.length ? <span className="flex items-center gap-1 text-destructive"><TriangleAlert className="size-3" />No reference named {check.unknown.map((name) => `{{${name}}}`).join(', ')}</span> : null}
          {check.over ? <span className="flex items-center gap-1 text-destructive"><TriangleAlert className="size-3" />{check.used.length} references; a run takes at most {DETAIL_MAX_REFERENCES}</span> : null}
        </p>
      : null}
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <label className="flex items-center gap-1.5 text-small">Count
        <NumberBox ariaLabel="Count" value={count} min={1} max={COUNT_MAX} integer onCommit={setCount} className="h-7 w-14 px-2 text-ui" />
      </label>
      <label className="flex items-center gap-1.5 text-small" title="Hold faces and identity (the consistency workflow)">
        <Switch aria-label="Keep identity" checked={state.keep} onCheckedChange={state.setKeep} />Keep identity
      </label>
      <label className="flex items-center gap-1.5 text-small">Size
        <SizePicker ariaLabel="Size" className="w-28" value={size === 'same' ? null : size} onChange={changeSize} options={SIZE_OPTIONS} auto="Same as picture" />
      </label>
      <span className="ml-auto flex items-center gap-2">
        <MovesMenu references={references} disabled={!canRun || busy} onRun={(request, label) => void onRun(request, 1, label)} />
        <Button size="sm" disabled={blocked} title={reason || 'Run (Ctrl+Enter)'} onClick={run}>
          {busy ? <LoaderCircle className="size-3.5 animate-spin" /> : <Play className="size-3.5" />}Run
        </Button>
      </span>
    </div>
  </div>
}
