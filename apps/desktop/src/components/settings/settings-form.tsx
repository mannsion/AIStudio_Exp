import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useServerFn } from '@tanstack/react-start'
import {
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import { SettingsShell } from '~/components/settings/settings-layout'
import { Button } from '~/components/ui/button'
import {
  appSettingsQuery,
  saveAppSettings,
  type AppSettings,
} from '~/lib/app-settings'
import { clearSecret, setSecret } from '~/lib/secrets'
import { stableContext } from '~/lib/stable-context'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'

export type SaveStatus = 'idle' | 'saving' | 'saved'

type SettingsFormValue = {
  settings: AppSettings
  /** The settings as last saved (what the server uses until Save). */
  saved: AppSettings
  dirty: boolean
  status: SaveStatus
  update: (updater: (prev: AppSettings) => AppSettings) => void
  /** Persist current draft (or `override`) plus any secret edits immediately. */
  save: (override?: AppSettings) => Promise<AppSettings | null>
  secretDrafts: Record<string, string>
  setSecretDraft: (id: string, value: string) => void
  clearedSecrets: Record<string, boolean>
  setSecretCleared: (id: string, cleared: boolean) => void
}

const SettingsFormContext = stableContext<SettingsFormValue | null>('settings-form', null)

export function useSettingsForm() {
  const context = useContext(SettingsFormContext)
  if (!context) {
    throw new Error('useSettingsForm must be used within <SettingsForm>')
  }
  return context
}

type SettingsFormProps = { title: string; description?: string; children: ReactNode }

export function SettingsForm(props: SettingsFormProps) {
  const { data, error } = useQuery(appSettingsQuery)
  if (!data) return <SettingsShell title={props.title} description={props.description}>{error ? <ErrorLine variant="inline" message={errorMessage(error)} /> : <LoadingLine what="settings" className="text-small" />}</SettingsShell>
  return <LoadedSettingsForm {...props} data={data} loadError={error} />
}

function LoadedSettingsForm({
  title,
  description,
  children,
  data,
  loadError,
}: SettingsFormProps & { data: AppSettings; loadError: Error | null }) {
  const queryClient = useQueryClient()
  const saveSettingsFn = useServerFn(saveAppSettings)
  const setSecretFn = useServerFn(setSecret)
  const clearSecretFn = useServerFn(clearSecret)

  const [baseline, setBaseline] = useState<AppSettings>(data)
  const [draft, setDraft] = useState<AppSettings>(data)
  const [secretDrafts, setSecretDrafts] = useState<Record<string, string>>({})
  const [clearedSecrets, setClearedSecrets] = useState<Record<string, boolean>>(
    {},
  )
  const [status, setStatus] = useState<SaveStatus>('idle')
  const [saveError, setSaveError] = useState<string | null>(null)

  const dirty = useMemo(() => {
    const settingsDirty = JSON.stringify(draft) !== JSON.stringify(baseline)
    const secretDirty = Object.values(secretDrafts).some(
      (value) => value.trim().length > 0,
    )
    const clearedDirty = Object.values(clearedSecrets).some(Boolean)
    return settingsDirty || secretDirty || clearedDirty
  }, [draft, baseline, secretDrafts, clearedSecrets])

  useEffect(() => {
    if (!dirty && JSON.stringify(data) !== JSON.stringify(baseline)) {
      setDraft(data)
      setBaseline(data)
    }
  }, [data, dirty, baseline])

  const update = useCallback(
    (updater: (prev: AppSettings) => AppSettings) => {
      setDraft(updater)
      setStatus('idle')
      setSaveError(null)
    },
    [],
  )

  const save = useCallback(async (override?: AppSettings): Promise<AppSettings | null> => {
    const target = override ?? draft
    if (override) setDraft(override)
    setStatus('saving')
    setSaveError(null)
    try {
      let persisted = target
      if (JSON.stringify(target) !== JSON.stringify(baseline)) {
        const result = await saveSettingsFn({ data: { settings: target, baseline } })
        persisted = result.settings
      }
      for (const [id, value] of Object.entries(secretDrafts)) {
        if (value.trim()) await setSecretFn({ data: { id, value } })
      }
      for (const [id, cleared] of Object.entries(clearedSecrets)) {
        if (cleared) await clearSecretFn({ data: { id } })
      }
      queryClient.setQueryData(appSettingsQuery.queryKey, persisted)
      setDraft(persisted)
      setBaseline(persisted)
      await queryClient.invalidateQueries({ queryKey: ['secret-status'] })
      // Model pickers and tuning facts cache list results (including "no key" errors) —
      // refresh them so a new/changed key or enabled provider takes effect immediately.
      await queryClient.invalidateQueries({ queryKey: ['provider-models'] })
      await queryClient.invalidateQueries({ queryKey: ['model-tuning'] })
      await queryClient.invalidateQueries({ queryKey: ['agent-model'] })
      await queryClient.invalidateQueries({ queryKey: ['judge-model'] })
      await queryClient.invalidateQueries({ queryKey: ['setup'] })
      setSecretDrafts({})
      setClearedSecrets({})
      setStatus('saved')
      return persisted
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : 'Settings could not be saved.')
      setStatus('idle')
      return null
    }
  }, [
    draft,
    baseline,
    secretDrafts,
    clearedSecrets,
    saveSettingsFn,
    setSecretFn,
    clearSecretFn,
    queryClient,
  ])

  const cancel = useCallback(() => {
    setDraft(data ?? baseline)
    setBaseline(data ?? baseline)
    setSecretDrafts({})
    setClearedSecrets({})
    setStatus('idle')
    setSaveError(null)
  }, [baseline, data])

  const value = useMemo<SettingsFormValue>(
    () => ({
      settings: draft,
      saved: baseline,
      dirty,
      status,
      update,
      save,
      secretDrafts,
      setSecretDraft: (id, secretValue) =>
        setSecretDrafts((prev) => ({ ...prev, [id]: secretValue })),
      clearedSecrets,
      setSecretCleared: (id, cleared) =>
        setClearedSecrets((prev) => ({ ...prev, [id]: cleared })),
    }),
    [draft, baseline, dirty, status, update, save, secretDrafts, clearedSecrets],
  )

  return (
    <SettingsFormContext.Provider value={value}>
      <SettingsShell
        title={title}
        description={description}
        aside={
          <span className="font-mono text-small text-muted-foreground">
            {status === 'saving'
              ? 'Saving…'
              : status === 'saved'
                ? 'Saved'
                : dirty
                  ? 'Unsaved changes'
                  : ''}
          </span>
        }
      >
        <ErrorLine variant="inline" message={saveError || loadError?.message} className="mb-4" />
        {children}
      </SettingsShell>
      <footer className="sticky bottom-0 z-10 mt-6 flex items-center justify-end gap-2 border-t border-border bg-background/95 py-3 backdrop-blur">
        <Button
          variant="outline"
          size="sm"
          disabled={!dirty || status === 'saving'}
          onClick={cancel}
        >
          Cancel
        </Button>
        <Button
          size="sm"
          disabled={!dirty || status === 'saving'}
          onClick={() => void save()}
        >
          Save
        </Button>
      </footer>
    </SettingsFormContext.Provider>
  )
}
