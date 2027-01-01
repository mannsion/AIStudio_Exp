import { createFileRoute, useNavigate } from '@tanstack/react-router'
import { X } from 'lucide-react'
import { getSettingsSection } from '~/settings/registry'
import { isSettingsExportErrorCode, type SettingsExportErrorCode } from '~/lib/settings-engine/export'
import { getPluginManifest } from '~/plugins/registry/manifests'

export const Route = createFileRoute('/settings/$section')({
  validateSearch: (search: Record<string, unknown>): { exportError?: SettingsExportErrorCode; plugin?: string } => ({
    ...(isSettingsExportErrorCode(search.exportError) ? { exportError: search.exportError } : {}),
    ...(typeof search.plugin === 'string' && getPluginManifest(search.plugin) ? { plugin: search.plugin } : {}),
  }),
  component: SettingsRoute,
})

function SettingsRoute() {
  const { section } = Route.useParams()
  const navigate = useNavigate()
  const definition = getSettingsSection(section)
  const Page = definition?.Page

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex h-9 shrink-0 items-center gap-2 border-b border-border px-3">
        <span className="font-serif text-ui font-semibold text-foreground">
          {definition?.label ?? 'Settings'}
        </span>
        <span className="font-mono text-small text-muted-foreground">
          settings / {section}
        </span>
        <button
          type="button"
          aria-label="Close settings"
          title="Close"
          onClick={() => navigate({ to: '/' })}
          className="ml-auto grid size-6 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-accent-foreground"
        >
          <X className="size-3.5" />
        </button>
      </div>

      {Page && definition?.layout === 'fill' ? <div className="min-h-0 flex-1"><Page /></div> : (
        <div className="min-h-0 flex-1 overflow-auto">
          <div className="w-full px-4 py-5 sm:px-6 sm:py-6">
            {Page ? (
              <Page />
            ) : (
              <p className="text-ui text-muted-foreground">
                Unknown settings section.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
