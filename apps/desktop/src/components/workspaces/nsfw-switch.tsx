import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Switch } from '~/components/ui/switch'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import { workspaceQuery } from '~/lib/workspace'
import { saveWorkspaceSettings } from '~/lib/workspace-settings/api'
import { workspaceSessionQuery } from '~/lib/workspaces/api'

/**
 * The open workspace's NSFW setting (`workspace/settings` `nsfw`) and the one way every quick toggle switches it: the workspace menu
 * and Video › Scripts' Settings (Settings › Workspace settings › Workspace options holds the same switch). On, adult models, LoRAs
 * and VAEs are listed and used and characters may be drawn bare; off, none of that anywhere in the workspace.
 */
export function useWorkspaceNsfw() {
  const queryClient = useQueryClient()
  const workspace = useQuery(workspaceQuery)
  const session = useQuery(workspaceSessionQuery)
  const storeId = session.data?.active?.storeId ?? null
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const set = async (next: boolean) => {
    if (!storeId) return
    setSaving(true)
    setError(null)
    // shown at once; the saved document replaces it after the save
    queryClient.setQueryData(workspaceQuery.queryKey, (current) => current ? { ...current, settings: { ...current.settings, nsfw: next } as typeof current.settings } : current)
    try {
      await saveWorkspaceSettings({ data: { storeId, patch: { nsfw: next } } })
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setSaving(false)
      await queryClient.invalidateQueries(workspaceQuery)
    }
  }
  return { on: Boolean(workspace.data?.settings.nsfw), ready: Boolean(storeId && workspace.data), saving, error, set }
}

/** The NSFW switch with its state in a word, for a settings row or a dialog; a failed save says why under it. */
export function NsfwSwitch({ id = 'workspace-nsfw-quick', className }: { id?: string; className?: string }) {
  const nsfw = useWorkspaceNsfw()
  return <span className={cn('inline-flex flex-col gap-1', className)}>
    <span className="inline-flex items-center gap-2">
      <Switch id={id} checked={nsfw.on} disabled={!nsfw.ready || nsfw.saving} onCheckedChange={(checked) => void nsfw.set(checked)} />
      <label htmlFor={id} className="text-ui">{nsfw.on ? 'On' : 'Off'}</label>
    </span>
    {nsfw.error ? <span role="alert" className="text-small text-destructive">{nsfw.error}</span> : null}
  </span>
}
