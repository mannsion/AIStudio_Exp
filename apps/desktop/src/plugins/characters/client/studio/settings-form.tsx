import { RotateCcw } from 'lucide-react'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import type { Json } from '../../contracts/types'
import type { ParamSpec } from '../../domain/params'

/**
 * A typed form over a stage's settings (domain/params `stageParams`): one control per setting by its type. `values` holds only what
 * the user changed; a changed setting has a reset that puts it back to its default (removing it from `values`).
 */
export function SettingsForm({ specs, values, onChange }: { specs: readonly ParamSpec[]; values: Record<string, Json>; onChange: (next: Record<string, Json>) => void }) {
  const set = (name: string, value: Json) => onChange({ ...values, [name]: value })
  const reset = (name: string) => {
    const next = { ...values }
    delete next[name]
    onChange(next)
  }
  return <div className="space-y-3">
    {specs.map((spec) => {
      const changed = Object.hasOwn(values, spec.name)
      const id = `param-${spec.name}`
      const mark = changed
        ? <button type="button" onClick={() => reset(spec.name)} title="Back to the default" aria-label={`Reset ${spec.label}`} className="text-muted-foreground hover:text-foreground"><RotateCcw className="size-3" /></button>
        : null
      return <FormField key={spec.name} size="sm" label={spec.label} htmlFor={id} hint={spec.help} mark={mark}>
        <Control id={id} spec={spec} value={changed ? values[spec.name]! : spec.default} set={(value) => set(spec.name, value)} />
      </FormField>
    })}
  </div>
}

const HEX = /^#[0-9a-f]{6}$/i
/** The colour the picker opens on when an automatic colour is first chosen by hand. */
const FALLBACK_COLOR = '#808080'

/** A colour setting that may be left automatic says so with the words for it ("From the paint"); the empty value means automatic. */
function automaticOf(spec: ParamSpec): string | null {
  return spec.type === 'color' && spec.automatic ? spec.automatic : null
}

function Control({ id, spec, value, set }: { id: string; spec: ParamSpec; value: Json; set: (value: Json) => void }) {
  switch (spec.type) {
    case 'boolean':
      return <Switch id={id} checked={value === true} onCheckedChange={(checked) => set(checked)} />
    case 'number':
      return <NumberBox id={id} value={typeof value === 'number' ? value : spec.default} min={spec.min} max={spec.max} step={spec.step} snap={spec.step} ariaLabel={spec.label} onCommit={set} className="w-28" />
    case 'color': {
      const automatic = automaticOf(spec)
      const chosen = typeof value === 'string' && HEX.test(value) ? value : null
      if (automatic && !chosen) {
        return <span className="flex h-7 items-center gap-2">
          <span id={id} className="text-small">{automatic}</span>
          <button type="button" onClick={() => set(FALLBACK_COLOR)} title="Choose a colour yourself instead" className="text-[11px] text-primary hover:underline">Choose…</button>
        </span>
      }
      return <span className="flex h-7 items-center gap-2">
        <input id={id} type="color" value={chosen ?? FALLBACK_COLOR} onChange={(event) => set(event.target.value)} className="h-7 w-10 cursor-pointer rounded border border-border bg-transparent" />
        <span className="font-mono text-[11px] text-muted-foreground">{chosen}</span>
        {automatic ? <button type="button" onClick={() => set('')} title={`Back to automatic: ${automatic}`} className="text-[11px] text-primary hover:underline">{automatic}</button> : null}
      </span>
    }
    case 'text':
      return <Input id={id} value={typeof value === 'string' ? value : spec.default} maxLength={spec.maxLength} onChange={(event) => set(event.target.value)} className="h-8 text-small" />
    case 'choice':
      return <Select id={id} value={typeof value === 'string' ? value : spec.default} onChange={(event) => set(event.target.value)} className="h-8 text-small">
        {spec.choices.map((choice) => <option key={choice.value} value={choice.value}>{choice.label}</option>)}
      </Select>
  }
}
