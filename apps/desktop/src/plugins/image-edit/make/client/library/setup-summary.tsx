import { useEngines } from '~/lib/catalog/context'
import { treeLabel } from '~/lib/image-inference/loras'
import { refineLabel, resolveRefine } from '~/lib/image-inference/refine'
import { faceLabel, resolveFace } from '~/lib/image-inference/face'
import { setupField } from '~/lib/picture-setup'
import type { ScopeView, SetupField } from '~/plugins/image-edit/make/contracts/types'

const baseName = (name: string) => name.split('/').pop() || name

/** The words an agent field's option is shown with ("Its choice", "Short"). */
const optionLabel = (field: 'modelCard' | 'loraCards' | 'loraPolicy', value: string) => setupField(field).options?.find((option) => option.value === value)?.label ?? value

/** "set here" when the scope sets the field itself, "from <scope>" when it inherits it, nothing for the built-in default. */
function noteFor(view: ScopeView, field: SetupField): string | null {
  if (view.setup.own[field] !== undefined) return 'set here'
  const source = view.setup.sources[field]
  return source ? `from ${source.label}` : null
}

/** A scope's effective image setup as a compact list, each field marked with where it comes from. */
export function SetupSummary({ view }: { view: ScopeView }) {
  const { effective } = view.setup
  const edit = effective.edit
  const engines = useEngines().image
  // the engine in effect may have a second pass (SDXL): its choice, else the engine's default
  const engine = engines.find((item) => item.id === effective.engine)
  const declared = engine?.refine
  const refine = resolveRefine(declared, effective.refine)
  // and a face pass, the same way
  const face = resolveFace(engine?.face, effective.face)
  const editLabel = edit.use === 'generation'
    ? 'same as generation'
    : `${engines.find((item) => item.id === edit.engine)?.label ?? edit.engine}${edit.model ? ` · ${baseName(edit.model)}` : ''}`
  const rows: { label: string; value: string; field: SetupField }[] = [
    { label: 'Engine', value: engine?.label ?? effective.engine, field: 'engine' },
    { label: 'Model', value: effective.model ? baseName(effective.model) : 'Engine default', field: 'model' },
    { label: 'LoRAs', value: treeLabel(effective.loras) || 'none', field: 'loras' },
    { label: 'Steps', value: effective.steps == null ? 'Model default' : `${effective.steps} steps`, field: 'steps' },
    ...(declared ? [{ label: 'Second pass', value: refine ? `${refineLabel(refine)}${effective.refine ? '' : ' (engine default)'}` : 'Off', field: 'refine' as const }] : []),
    ...(engine?.face ? [{ label: 'Face pass', value: face ? `${faceLabel(face)}${effective.face ? '' : ' (engine default)'}` : 'Off', field: 'face' as const }] : []),
    { label: 'Size', value: effective.size ? `${effective.size.width}×${effective.size.height}` : 'Auto', field: 'size' },
    { label: 'Edits', value: editLabel, field: 'edit' },
    { label: 'Model card', value: optionLabel('modelCard', effective.modelCard), field: 'modelCard' },
    { label: 'LoRA cards', value: optionLabel('loraCards', effective.loraCards), field: 'loraCards' },
    { label: 'Agent LoRAs', value: optionLabel('loraPolicy', effective.loraPolicy), field: 'loraPolicy' },
  ]
  return <dl className="divide-y divide-border">
    {rows.map((row) => {
      const note = noteFor(view, row.field)
      return <div key={row.label} className="grid grid-cols-[5.5rem_minmax(0,1fr)] items-baseline gap-3 py-2">
        <dt className="text-small text-muted-foreground">{row.label}</dt>
        <dd className="min-w-0 text-ui">
          <span className="block truncate" title={row.value}>{row.value}</span>
          {note ? <span className="block text-[11px] text-muted-foreground">{note}</span> : null}
        </dd>
      </div>
    })}
  </dl>
}
