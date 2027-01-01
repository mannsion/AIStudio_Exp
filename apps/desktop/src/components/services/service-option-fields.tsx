import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { formatOptions, selectedOptions, type ConfigurationOption } from '../../../../../infrastructure/conductor/contracts/configuration'
import { Switch } from '~/components/ui/switch'

type OptionsField = { id: string; label: string; kind: string; extensions: string[]; options: ConfigurationOption[] }

/** A service's options fields (catalog kind `options`), such as ComfyUI's performance optimizations. */
export function serviceOptionFields(serviceId: string): OptionsField[] {
  const fields = bootstrap.services.find((service) => service.id === serviceId)?.configuration ?? []
  return fields.flatMap((field) => field.kind === 'options' && 'options' in field && field.options ? [field as OptionsField] : [])
}

/** One switch per declared option; `configuration` is the service connection's saved field values. */
export function ServiceOptionFields({ serviceId, configuration, onChange, disabled = false }: { serviceId: string; configuration: Record<string, string>; onChange: (configuration: Record<string, string>) => void; disabled?: boolean }) {
  return <>{serviceOptionFields(serviceId).map((field) => {
    const selected = new Set(selectedOptions(configuration[field.id] ?? ''))
    const toggle = (id: string, on: boolean) => {
      const next = new Set(selected)
      if (on) next.add(id); else next.delete(id)
      onChange({ ...configuration, [field.id]: formatOptions(field, next) })
    }
    return <fieldset key={field.id} className="space-y-3">
      <legend className="text-base font-medium">{field.label}</legend>
      {field.options.map((option) => {
        const id = `${serviceId}-${field.id}-${option.id}`
        return <div key={option.id} className="flex items-start gap-3">
          <Switch id={id} className="mt-0.5" checked={selected.has(option.id)} disabled={disabled} onCheckedChange={(on) => toggle(option.id, on)} />
          <label htmlFor={id} className="min-w-0"><span className="block text-sm font-medium">{option.label}</span><span className="block text-sm leading-relaxed text-muted-foreground">{option.detail}</span></label>
        </div>
      })}
    </fieldset>
  })}</>
}
