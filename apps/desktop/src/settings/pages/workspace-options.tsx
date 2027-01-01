import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { SettingsGroup, SettingsRow } from '~/components/settings/settings-layout'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import type { TabSettings, TabSettingsOverride } from '~/lib/tabs/settings'
import { usePolicies } from '~/lib/policies/context'
import { appSettingsQuery } from '~/lib/app-settings'
import { setWorkspacePlugins, type WorkspaceFile, workspaceQuery, type WorkspaceTreeSettings } from '~/lib/workspace'
import { WorkspacePluginChoices } from '~/components/workspaces/workspace-gate'
import { saveWorkspaceSettings, type WorkspaceSettingsPatch } from '~/lib/workspace-settings/api'
import { clampTabLimit, TAB_SETTING_ROWS } from './tabs'
import { removeWorkspacePassword, setWorkspacePassword, workspaceSessionQuery } from '~/lib/workspaces/api'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'
import { NumberBox } from '~/components/ui/number-input'
import { useEngines } from '~/lib/catalog/context'
import { PictureSetupEditor } from '~/components/picture-setup'
import { useSaveWorkspacePicture, useWorkspacePictureLevels } from '~/lib/picture-setup/use-workspace'
import type { PictureSetup, SetupFieldId } from '~/lib/picture-setup/types'
import { LoadingLine } from '~/components/ui/empty-state'
import { useRememberedJson } from '~/store/app-store'

/**
 * Workspace settings › Workspace options: which plugins the workspace includes, content (NSFW), picture defaults, tree spacing
 * and per-workspace tab overrides. Saved through the settings engine as you change them; the open workspace is the only
 * target (Settings › Workspace settings holds the scope switch and the restore/promote/export actions).
 */
export function WorkspaceOptions() {
  const queryClient = useQueryClient()
  const workspace = useQuery(workspaceQuery)
  const session = useQuery(workspaceSessionQuery)
  const storeId = session.data?.active?.storeId
  const [error, setError] = useState<string | null>(null)

  async function save(patch: WorkspaceSettingsPatch) {
    setError(null)
    try {
      if (!storeId) throw new Error('Open a workspace before saving its settings.')
      // Shown at once (a reset shows as unset); the saved document, with any inherited value, replaces it after the save.
      queryClient.setQueryData(workspaceQuery.queryKey, (current) => {
        if (!current) return current
        const settings: Record<string, unknown> = { ...current.settings }
        for (const [key, value] of Object.entries(patch)) if (value === null) delete settings[key]; else if (value !== undefined) settings[key] = value
        return { ...current, settings: settings as typeof current.settings }
      })
      await saveWorkspaceSettings({ data: { storeId, patch } })
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      await queryClient.invalidateQueries(workspaceQuery)
    }
  }

  if (!workspace.data) return <p className="p-5 text-small text-muted-foreground">Open a workspace to change its options.</p>
  return (
    <div className="h-full min-h-0 overflow-auto px-4 py-4">
      <div className="flex w-full flex-col gap-5">
        <PluginsGroup workspace={workspace.data} />
        <ContentGroup workspace={workspace.data} save={save} />
        <PicturesGroup />
        <TreeGroup workspace={workspace.data} save={save} />
        <TabsGroup workspace={workspace.data} save={save} />
        {storeId ? <PasswordGroup hasPassword={Boolean(session.data?.locks[storeId])} /> : null}
        <ErrorLine variant="inline" message={error} />
      </div>
    </div>
  )
}

type GroupProps = { workspace: WorkspaceFile; save: (patch: WorkspaceSettingsPatch) => Promise<void> }

/** Which plugins this workspace includes; leaving one out hides it here and deletes nothing. */
function PluginsGroup({ workspace }: { workspace: WorkspaceFile }) {
  const queryClient = useQueryClient()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function change(disabledPlugins: string[]) {
    setBusy(true); setError(null)
    queryClient.setQueryData(workspaceQuery.queryKey, (current) => current && { ...current, disabledPlugins })
    try { await setWorkspacePlugins({ data: { disabledPlugins } }) }
    catch (cause) { setError(errorMessage(cause)) }
    finally { await queryClient.invalidateQueries(workspaceQuery); setBusy(false) }
  }
  return (
    <SettingsGroup title="Plugins" description="The features in this workspace's tree and tabs. Leaving one out hides it here; nothing it made is deleted.">
      <div className="max-w-sm"><WorkspacePluginChoices disabled={workspace.disabledPlugins ?? []} onChange={(next) => void change(next)} busy={busy} /></div>
      <ErrorLine variant="inline" message={error} />
    </SettingsGroup>
  )
}

function ContentGroup({ workspace, save }: GroupProps) {
  return (
    <SettingsGroup title="Content">
      <SettingsRow label="Allow NSFW" description="Shows NSFW controls (weightroom's “Show NSFW” included) and NSFW search results. Off: they're hidden." htmlFor="workspace-nsfw">
        <Switch id="workspace-nsfw" checked={Boolean(workspace.settings.nsfw)} onCheckedChange={(checked) => void save({ nsfw: checked })} />
      </SettingsRow>
    </SettingsGroup>
  )
}

const NO_PICTURE: PictureSetup = {}
/** An engine's own defaults are for that engine: its picker is the scope, so the editor does not offer another engine. */
const ENGINE_SCOPE_HIDES: SetupFieldId[] = ['engine']

/**
 * The workspace's picture defaults: every engine, or one image engine's own on top of them (workspace/settings `pictures`).
 * Saved as you change them; the engine picked is remembered.
 */
function PicturesGroup() {
  const engines = useEngines().image
  const [remembered, setScope] = useRememberedJson<string>('settings.workspace.pictures.scope', 'all')
  const scope = remembered === 'all' || engines.some((engine) => engine.id === remembered) ? remembered : 'all'
  const levels = useWorkspacePictureLevels(scope === 'all' ? null : scope)
  const save = useSaveWorkspacePicture()
  const level = levels.find((item) => item.ref.id === scope)
  return (
    <SettingsGroup title="Pictures" description="Every place that makes pictures starts from these: Image › Make lines and Detail sessions.">
      <SettingsRow label="Engine" description="All engines, or one engine's own defaults (they apply over the ones for all engines)." htmlFor="workspace-pictures-engine">
        <Select id="workspace-pictures-engine" value={scope} onChange={(event) => setScope(event.target.value)}>
          <option value="all">All engines</option>
          {engines.map((engine) => <option key={engine.id} value={engine.id}>{engine.label}</option>)}
        </Select>
      </SettingsRow>
      {level
        ? <PictureSetupEditor levels={levels} here={level.ref} value={level.set ?? NO_PICTURE} onChange={(next) => save.mutate({ scope, set: next ?? {} })} hide={scope === 'all' ? undefined : ENGINE_SCOPE_HIDES} />
        : <LoadingLine what="picture defaults" />}
      <ErrorLine variant="inline" message={save.error ? errorMessage(save.error) : null} />
    </SettingsGroup>
  )
}

const TREE_ROWS: { key: keyof WorkspaceTreeSettings; label: string; description: string }[] = [
  { key: 'indent', label: 'Indent', description: 'Per level, in px (the control size lines children up under their parent\'s icon).' },
  { key: 'gap', label: 'Gap', description: 'Between the expand control and the label, in px.' },
  { key: 'control', label: 'Control size', description: 'The expand control, in px.' },
]

function TreeGroup({ workspace, save }: GroupProps) {
  const policies = usePolicies()
  const tree = workspace.settings.tree
  if (!tree) return <ErrorLine variant="inline" message="The effective workspace tree settings are unavailable." />
  function set(key: keyof WorkspaceTreeSettings, value: number) {
    void save({ tree: { ...tree, [key]: value } })
  }
  return (
    <SettingsGroup title="Trees" description="Spacing of the side panels' trees.">
      {TREE_ROWS.map(({ key, label, description }) => {
        const { min, max } = policies.ui.tree[key]
        return (
        <SettingsRow key={key} label={label} description={description}>
          <NumberBox ariaLabel={label} min={min} max={max} integer value={tree[key] ?? null} onCommit={(next) => set(key, next)} className="h-9 w-24" />
        </SettingsRow>
      )})}
    </SettingsGroup>
  )
}

function TabsGroup({ workspace, save }: GroupProps) {
  const bounds = usePolicies().validation.tabLimit
  const appSettings = useQuery(appSettingsQuery)
  const defaultLimit = appSettings.data?.tabs.limit
  const overrides: TabSettingsOverride = workspace.settings.tabs ?? {}
  function choose<K extends keyof TabSettings>(key: K, value: TabSettings[K] | undefined) {
    const next = { ...overrides }
    if (value === undefined) delete next[key]
    else next[key] = value
    void save({ tabs: Object.keys(next).length ? next : null })
  }
  return (
    <SettingsGroup title="Tabs" description="“Default” follows Settings › Tabs.">
      {TAB_SETTING_ROWS.map(({ key, label }) => (
        <SettingsRow key={key} label={label} htmlFor={`workspace-tabs-${key}`}>
          {key === 'limit'
            ? <div className="flex items-center gap-2">
                <Select id="workspace-tabs-limit" value={overrides.limit === undefined ? 'default' : 'custom'} disabled={defaultLimit === undefined} onChange={(event) => { if (event.target.value === 'default') choose('limit', undefined); else if (defaultLimit !== undefined) choose('limit', overrides.limit ?? defaultLimit) }}>
                  <option value="default">Default</option>
                  <option value="custom">Custom</option>
                </Select>
                {overrides.limit !== undefined
                  ? <NumberBox ariaLabel="Tab limit for this workspace" min={bounds.min} max={bounds.max} integer value={overrides.limit} onCommit={(next) => choose('limit', clampTabLimit(next, bounds))} className="h-9 w-24" />
                  : null}
              </div>
            : <Select id={`workspace-tabs-${key}`} value={overrides[key] === undefined ? 'default' : overrides[key] ? 'on' : 'off'} onChange={(event) => choose(key, event.target.value === 'default' ? undefined : event.target.value === 'on')}>
                <option value="default">Default</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </Select>}
        </SettingsRow>
      ))}
      {appSettings.isError ? <ErrorLine variant="inline" message={errorMessage(appSettings.error)} className="px-4 py-2" /> : null}
    </SettingsGroup>
  )
}

/** The open workspace's optional password: a salted hash in `aistudio.password` in its folder. */
function PasswordGroup({ hasPassword }: { hasPassword: boolean }) {
  const queryClient = useQueryClient()
  const [password, setPassword] = useState('')
  const [repeat, setRepeat] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [confirmRemove, setConfirmRemove] = useState(false)
  const mismatch = repeat !== '' && repeat !== password
  async function run(action: () => Promise<unknown>) {
    setBusy(true); setError(null)
    try { await action(); setPassword(''); setRepeat(''); setConfirmRemove(false) }
    catch (cause) { setError(errorMessage(cause)) }
    finally { await queryClient.invalidateQueries(workspaceSessionQuery); setBusy(false) }
  }
  return (
    <SettingsGroup title="Password" description={hasPassword
      ? 'This workspace has a password. Each browser needs it once; it stays unlocked there until you lock it, close it or switch workspaces.'
      : 'No password: anyone who can reach AIStudio can open this workspace.'}>
      <form className="flex max-w-sm flex-col gap-2" onSubmit={(event) => { event.preventDefault(); if (password && !mismatch && repeat) void run(() => setWorkspacePassword({ data: { password } })) }}>
        <Input type="password" autoComplete="new-password" aria-label="New password" placeholder="New password" value={password} disabled={busy} onChange={(event) => setPassword(event.target.value)} />
        <Input type="password" autoComplete="new-password" aria-label="Repeat new password" placeholder="Repeat" value={repeat} disabled={busy} onChange={(event) => setRepeat(event.target.value)} />
        <ErrorLine variant="inline" message={mismatch ? 'The passwords do not match.' : null} />
        <div className="flex flex-wrap items-center gap-2">
          <Button type="submit" size="sm" disabled={busy || !password || !repeat || mismatch}>{hasPassword ? 'Change password' : 'Set password'}</Button>
          {hasPassword && !confirmRemove ? <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => setConfirmRemove(true)}>Remove password</Button> : null}
          {hasPassword && confirmRemove ? <span className="flex items-center gap-2 text-small">Remove the password?
            <Button type="button" size="sm" variant="destructive" disabled={busy} onClick={() => void run(() => removeWorkspacePassword())}>Yes</Button>
            <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => setConfirmRemove(false)}>No</Button>
          </span> : null}
        </div>
      </form>
      <ErrorLine variant="inline" message={error} />
      <p className="text-small text-muted-foreground">Saved as a hash in aistudio.password in the workspace folder; delete that file to remove the password.</p>
    </SettingsGroup>
  )
}
