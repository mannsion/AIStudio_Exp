import { SettingsPage } from '~/components/settings/settings-layout'

export function EditorPage() {
  return (
    <SettingsPage
      title="Editor"
      description="Center-area behavior."
    >
      <p className="text-ui text-muted-foreground">
        Nothing to configure yet.
      </p>
    </SettingsPage>
  )
}
