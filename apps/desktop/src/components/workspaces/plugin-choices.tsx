import { Switch } from '~/components/ui/switch'
import { accentStyle } from '~/lib/accent'
import { pluginManifests } from '~/plugins/registry/manifests'

/** Which plugins a workspace includes: every installed one by default; required ones always. */
export function WorkspacePluginChoices({ disabled, onChange, busy = false }: { disabled: string[]; onChange: (disabled: string[]) => void; busy?: boolean }) {
  return <fieldset className="space-y-1">
    <legend className="mb-1 text-small text-muted-foreground">Plugins in this workspace</legend>
    {pluginManifests.map((plugin) => {
      const included = plugin.required || !disabled.includes(plugin.id)
      return <label key={plugin.id} className="flex items-center gap-2.5 rounded-md px-1 py-1 text-small" style={accentStyle(plugin.colors)}>
        <Switch checked={included} disabled={plugin.required || busy} aria-label={`Include ${plugin.navigationLabel ?? plugin.label}`}
          onCheckedChange={(checked) => onChange(checked ? disabled.filter((id) => id !== plugin.id) : [...disabled, plugin.id])} />
        <span className="size-2 shrink-0 rounded-full bg-[var(--group)]" />
        <span className="flex-1">{plugin.navigationLabel ?? plugin.label}</span>
        {plugin.required ? <span className="text-[11px] text-muted-foreground">always</span> : null}
      </label>
    })}
  </fieldset>
}
