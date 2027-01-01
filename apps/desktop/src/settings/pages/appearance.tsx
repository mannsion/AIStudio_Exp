import { ThemeOptions } from '~/components/theme/theme-menu'
import {
  SettingsGroup,
  SettingsPage,
  SettingsRow,
} from '~/components/settings/settings-layout'
import type { ThemeMode } from '~/lib/theme'
import { cn } from '~/lib/utils'
import { setTheme, useApp } from '~/store/app-store'

const themeOptions: { value: ThemeMode; label: string }[] = [
  { value: 'light', label: 'Light' },
  { value: 'dark', label: 'Dark' },
  { value: 'system', label: 'System' },
]

export function AppearancePage() {
  const theme = useApp((state) => state.theme)

  return (
    <SettingsPage
      title="Appearance"
      description="How the desktop app looks."
    >
      <SettingsGroup title="Theme">
        <SettingsRow label="Color theme" description="Light, dark, or follow the system.">
          <div className="inline-flex rounded-md border border-border p-0.5">
            {themeOptions.map((option) => (
              <button
                key={option.value}
                type="button"
                onClick={() => setTheme(option.value)}
                className={cn(
                  'rounded px-3 py-1.5 text-ui transition-colors',
                  theme === option.value
                    ? 'bg-accent text-accent-foreground'
                    : 'text-muted-foreground hover:text-foreground',
                )}
              >
                {option.label}
              </button>
            ))}
          </div>
        </SettingsRow>
      </SettingsGroup>
      <SettingsGroup title="Themes">
        <SettingsRow label="Light theme" description="What light mode looks like.">
          <ThemeOptions mode="light" />
        </SettingsRow>
        <SettingsRow label="Dark theme" description="What dark mode looks like.">
          <ThemeOptions mode="dark" />
        </SettingsRow>
      </SettingsGroup>
    </SettingsPage>
  )
}
