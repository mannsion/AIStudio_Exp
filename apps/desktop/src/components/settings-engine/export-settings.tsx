import { useQuery } from '@tanstack/react-query'
import { useSearch } from '@tanstack/react-router'
import { Download } from 'lucide-react'
import { useEffect, useState } from 'react'
import { SettingsGroup, SettingsRow } from '~/components/settings/settings-layout'
import { Button } from '~/components/ui/button'
import { exportSettings } from '~/lib/settings-engine/api'
import { SETTINGS_EXPORT_ERRORS } from '~/lib/settings-engine/export'
import type { SettingsScope } from '~/lib/settings-engine/types'
import { workspaceSessionQuery } from '~/lib/workspaces/api'
import { ErrorLine } from '~/components/ui/alert'

/** `compact`: just the button (a toolbar), its explanation in the tooltip. */
export function SettingsExport({ scope, saving = false, compact = false }: { scope: SettingsScope; saving?: boolean; compact?: boolean }) {
  const session = useQuery({ ...workspaceSessionQuery, enabled: scope === 'workspace' })
  const workspaceId = session.data?.active?.storeId
  const { exportError } = useSearch({ from: '/settings/$section' })
  const [submitted, setSubmitted] = useState(false)

  useEffect(() => {
    setSubmitted(false)
  }, [workspaceId, exportError])

  if (compact) return <form method="post" action={exportSettings.url} onSubmit={() => setSubmitted(true)} className="flex items-center gap-1.5">
    <input type="hidden" name="scope" value={scope} />
    {scope === 'workspace' ? <input type="hidden" name="storeId" value={workspaceId ?? ''} /> : null}
    <Button type="submit" size="xs" variant="ghost" disabled={(scope === 'workspace' && !workspaceId) || saving}
      title="Unencrypted ZIP of every effective settings document, with the same paths and version headers as defaultSettings. API keys, signed-in tokens, runtime state, assets, conversations and unsaved edits are excluded."><Download className="size-3" />Export ZIP</Button>
    <ErrorLine variant="inline" message={exportError && !submitted ? SETTINGS_EXPORT_ERRORS[exportError] : null} />
  </form>
  return (
    <SettingsGroup title="Export settings" description="Exports every effective settings document with the same paths and version headers as defaultSettings, including inherited instructions and preferences.">
      <SettingsRow label="Settings ZIP" description="The ZIP is unencrypted. API keys, signed-in tokens, runtime state, assets and conversations are excluded. Unsaved edits are excluded.">
        <form method="post" action={exportSettings.url} onSubmit={() => setSubmitted(true)}>
          <input type="hidden" name="scope" value={scope} />
          {scope === 'workspace' ? <input type="hidden" name="storeId" value={workspaceId ?? ''} /> : null}
          <Button type="submit" variant="outline" disabled={(scope === 'workspace' && !workspaceId) || saving}>
            <Download size={14} />Export settings
          </Button>
        </form>
        <ErrorLine variant="inline" message={exportError && !submitted ? SETTINGS_EXPORT_ERRORS[exportError] : null} className="mt-2" />
      </SettingsRow>
    </SettingsGroup>
  )
}
