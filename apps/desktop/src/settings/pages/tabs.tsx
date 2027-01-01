import { SettingsForm, useSettingsForm } from '~/components/settings/settings-form'
import { SettingsGroup, SettingsRow } from '~/components/settings/settings-layout'
import { Switch } from '~/components/ui/switch'
import type { TabSettings } from '~/lib/tabs/settings'
import { usePolicies } from '~/lib/policies/context'
import { NumberBox } from '~/components/ui/number-input'

/** Settings › Tabs: the app's defaults; each workspace can override them in Settings › Workspace. */
export function TabsPage() {
  return (
    <SettingsForm title="Tabs" description="How views open in the center. Each workspace can override these in Settings › Workspace.">
      <Defaults />
    </SettingsForm>
  )
}

export const TAB_SETTING_ROWS: { key: keyof TabSettings; label: string; description: string }[] = [
  { key: 'preview', label: 'Preview tab', description: 'Off: every tab stays until you close it. On: opening something replaces the preview tab (italics) until you double-click it to keep it.' },
  { key: 'limit', label: 'Tab limit', description: 'At most this many tabs; the least recently used close first.' },
]

export const clampTabLimit = (value: number, bounds: { min: number; max: number }) => Math.min(bounds.max, Math.max(bounds.min, Math.round(value) || bounds.min))

function Defaults() {
  const policies = usePolicies()
  const bounds = policies.validation.tabLimit
  const { settings, update } = useSettingsForm()
  const set = <K extends keyof TabSettings>(key: K, value: TabSettings[K]) => update((prev) => ({ ...prev, tabs: { ...prev.tabs, [key]: value } }))
  return (
    <SettingsGroup title="Defaults" description="For every workspace that doesn't override them.">
      {TAB_SETTING_ROWS.map(({ key, label, description }) => (
        <SettingsRow key={key} label={label} description={description} htmlFor={key === 'limit' ? undefined : `tabs-${key}`}>
          {key === 'limit'
            ? <NumberBox ariaLabel={label} min={bounds.min} max={bounds.max} integer value={settings.tabs.limit} onCommit={(next) => set('limit', clampTabLimit(next, bounds))} className="h-9 w-24" />
            : <Switch id={`tabs-${key}`} checked={settings.tabs[key]} onCheckedChange={(checked) => set(key, checked)} />}
        </SettingsRow>
      ))}
    </SettingsGroup>
  )
}
