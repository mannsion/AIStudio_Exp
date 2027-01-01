import { SettingsPage } from '~/components/settings/settings-layout'

export function AboutPage() {
  return (
    <SettingsPage title="About" description="AIStudio desktop.">
      <dl className="grid grid-cols-[8rem_1fr] gap-y-2 text-ui">
        <dt className="text-muted-foreground">App</dt>
        <dd className="text-foreground">AIStudio</dd>
        <dt className="text-muted-foreground">Runtime</dt>
        <dd className="text-foreground">Bun</dd>
        <dt className="text-muted-foreground">Workspaces</dt>
        <dd className="text-foreground">
          Folders on disk (Settings › Storage)
        </dd>
      </dl>
    </SettingsPage>
  )
}
