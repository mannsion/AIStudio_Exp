import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'
import { appSettingsQuery } from '~/lib/app-settings'
import { resolveTabSettings, type TabSettings } from '~/lib/tabs/settings'
import { workspaceQuery } from '~/lib/workspace'

/** The effective tab settings: the open workspace's overrides over the app's defaults (stable until one changes). */
export function useTabSettings(): TabSettings | null {
  const app = useQuery(appSettingsQuery).data?.tabs
  const workspace = useQuery(workspaceQuery).data?.settings.tabs
  return useMemo(() => app ? resolveTabSettings(app, workspace) : null, [app, workspace])
}
