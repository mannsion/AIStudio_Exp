import { useQuery, useQueryClient } from '@tanstack/react-query'
import { LoaderCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import { CopyPathButton, PathInput } from '~/components/storage/path-field'
import { SettingsGroup, SettingsPage, SettingsRow } from '~/components/settings/settings-layout'
import { Button } from '~/components/ui/button'
import { setStorageRoot, storagePathsQuery, storageSettingsQuery, updateStorageSettings } from '~/lib/storage/api'
import type { StorageRootSource, StorageSettings } from '~/lib/storage/types'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'

const sourceLabel: Record<StorageRootSource, string> = {
  env: 'the AISTUDIO_STORAGE_ROOT environment variable (it overrides Settings)',
  pointer: 'the pointer file saved by Settings',
  default: 'the OS default',
}

type PathSettingProps = {
  label: string
  description: string
  /** The saved value; null means the default. */
  saved: string | null
  placeholder: string
  onSave: (value: string | null) => Promise<unknown>
  disabled?: boolean
  note?: string
}

/** One path setting: a text field with Save and Reset-to-default; the server's validation shows inline. */
function PathSetting({ label, description, saved, placeholder, onSave, disabled, note }: PathSettingProps) {
  const [value, setValue] = useState(saved ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { setValue(saved ?? '') }, [saved])
  const next = value.trim() || null
  async function run(target: string | null) {
    setBusy(true); setError(null)
    try { await onSave(target) } catch (cause) { setError(cause instanceof Error ? cause.message : 'The folder could not be saved.') } finally { setBusy(false) }
  }
  return <SettingsRow label={label} description={description}>
    <form className="space-y-1.5" onSubmit={(event) => { event.preventDefault(); void run(next) }}>
      <div className="flex items-center gap-1">
        <PathInput label={label} value={value} onChange={setValue} placeholder={placeholder} invalid={Boolean(error)} />
        <CopyPathButton path={saved ?? placeholder} label={`Copy ${label.toLowerCase()} path`} />
      </div>
      <ErrorLine variant="inline" message={error} />
      {note ? <p className="text-small text-muted-foreground">{note}</p> : null}
      <div className="flex gap-2">
        <Button type="submit" size="sm" disabled={disabled || busy || next === saved}>{busy ? <LoaderCircle className="size-3.5 animate-spin" /> : null}Save</Button>
        <Button type="button" size="sm" variant="ghost" disabled={disabled || busy || saved === null} onClick={() => { setValue(''); void run(null) }}>Reset to default</Button>
      </div>
    </form>
  </SettingsRow>
}

export function StoragePage() {
  const queryClient = useQueryClient()
  const paths = useQuery(storagePathsQuery)
  const settings = useQuery(storageSettingsQuery)
  const refresh = () => Promise.all([queryClient.invalidateQueries(storagePathsQuery), queryClient.invalidateQueries(storageSettingsQuery)])
  const p = paths.data
  const s = settings.data
  const saveFolder = (key: keyof StorageSettings) => async (value: string | null) => {
    await updateStorageSettings({ data: { [key]: value } })
    await refresh()
  }
  const loadError = paths.error ?? settings.error

  return <SettingsPage title="Storage" description="AIStudio keeps everything as plain folders on disk: no encryption, no passwords. Every folder here is configurable.">
    <ErrorLine variant="inline" message={loadError?.message} />
    {!p || !s ? (loadError ? null : <LoadingLine what="storage" />) : <>
      <SettingsGroup title="Root" description="The folder that holds everything AIStudio stores. A change takes effect after AIStudio restarts, and moves nothing: move the files yourself.">
        <SettingsRow label="Current root" description={`From ${sourceLabel[p.rootSource]}.`}>
          <div className="flex items-center gap-1"><code className="min-w-0 flex-1 truncate font-mono text-small" title={p.root}>{p.root}</code><CopyPathButton path={p.root} label="Copy root path" /></div>
          {p.pendingRoot ? <p role="status" className="mt-1.5 rounded-md bg-amber-500/10 p-2 text-small text-amber-700 dark:text-amber-300">Saved for the next start: <code className="font-mono">{p.pendingRoot}</code>. Restart AIStudio to use it.</p> : null}
        </SettingsRow>
        <PathSetting label="Change root" description={`Absolute path. The OS default is ${p.defaultRoot}.`} saved={p.pendingRoot ?? (p.rootSource === 'pointer' ? p.root : null)} placeholder={p.defaultRoot}
          disabled={p.rootSource === 'env'} note={p.rootSource === 'env' ? 'The environment variable overrides this setting; unset it to choose a root here.' : `Pointer file: ${p.pointerFile}`}
          onSave={async (root) => { await setStorageRoot({ data: { root } }); await refresh() }} />
      </SettingsGroup>
      <SettingsGroup title="Folders" description="Where new items go. Existing workspaces keep the folders they were made with (change those from the workspace list).">
        <PathSetting label="Workspaces folder" description="New workspaces are made inside it, one folder each." saved={s.workspaces} placeholder={p.workspaces} onSave={saveFolder('workspaces')} />
        <PathSetting label="Default images folder" description="Images of new workspaces. Empty: inside each workspace." saved={s.images} placeholder={p.images ?? 'Inside each workspace'} onSave={saveFolder('images')} />
        <PathSetting label="Default videos folder" description="Videos of new workspaces. Empty: inside each workspace." saved={s.videos} placeholder={p.videos ?? 'Inside each workspace'} onSave={saveFolder('videos')} />
      </SettingsGroup>
      <SettingsGroup title="Effective folders" description="What AIStudio uses right now.">
        {([['Global store (settings and secrets)', p.global], ['Workspaces', p.workspaces], ['Images', p.images ?? 'Inside each workspace'], ['Videos', p.videos ?? 'Inside each workspace']] as const).map(([label, path]) =>
          <SettingsRow key={label} label={label}><div className="flex items-center gap-1"><code className="min-w-0 flex-1 truncate font-mono text-small" title={path}>{path}</code>{path.startsWith('/') || /^[A-Za-z]:[\\/]/.test(path) ? <CopyPathButton path={path} label={`Copy ${label.toLowerCase()} path`} /> : null}</div></SettingsRow>)}
        <div className="px-4 py-3 text-small text-muted-foreground">Models live in Weightroom's library, not here: see Settings › Setup and services.</div>
      </SettingsGroup>
    </>}
  </SettingsPage>
}
