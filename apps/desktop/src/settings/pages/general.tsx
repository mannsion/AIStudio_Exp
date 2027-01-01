import { SettingsPage } from '~/components/settings/settings-layout'

export function GeneralPage() {
  return (
    <SettingsPage
      title="General"
      description="Application-level preferences."
    >
      <p className="text-ui text-muted-foreground">
        Nothing to configure yet.
      </p>
    </SettingsPage>
  )
}
