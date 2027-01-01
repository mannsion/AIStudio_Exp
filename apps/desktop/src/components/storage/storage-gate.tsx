import { useQuery, useQueryClient } from '@tanstack/react-query'
import { HardDrive, LoaderCircle } from 'lucide-react'
import { type FormEvent, type ReactNode, useEffect, useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { prepareGlobalSettings, restoreGlobalSettingsDefaults, type GlobalSettingsBootstrap } from '~/lib/global-settings/api'
import { setStorageRoot, storageCheckQuery, storagePathsQuery } from '~/lib/storage/api'
import { appStore, applyUiState, resetAppState } from '~/store/app-store'
import { clearSettingsDrafts } from '~/store/settings-drafts'
import { uiStateQuery } from '~/lib/ui-state'
import { applyTheme } from '~/lib/theme'
import { applyTypography } from '~/lib/typography'
import { MonacoAccessibilityBoundary } from '~/components/code/monaco-accessibility'
import { catalogQuery } from '~/lib/catalog/api'
import { CatalogProvider } from '~/lib/catalog/context'
import { policiesQuery } from '~/lib/policies/api'
import { PoliciesProvider } from '~/lib/policies/context'
import { resetTabs } from '~/store/tab-store'
import { closeFloatingWindows } from '~/components/floating'
import { APP_SCOPE } from '~/lib/query-scope'
import { GateHold } from '~/components/startup/boot-cover'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'

/** React effects may repeat; cleanup and hydration belong to actual storage-availability transitions. */
function createStorageLifecycle(deps: { clear: (ready: boolean) => void; apply: (bootstrap: GlobalSettingsBootstrap) => void }) {
  let current: boolean | undefined
  let applied: GlobalSettingsBootstrap | undefined
  return {
    update(ready: boolean, bootstrap?: GlobalSettingsBootstrap): boolean {
      if (current !== ready) {
        current = ready
        applied = undefined
        deps.clear(ready)
      }
      if (!ready) return false
      if (bootstrap && applied !== bootstrap) {
        deps.apply(bootstrap)
        applied = bootstrap
      }
      return Boolean(applied)
    },
  }
}

/** Chooses another storage root when the current one cannot be used; the choice applies after a restart. */
function UseAnotherFolder({ current }: { current: string | undefined }) {
  const [open, setOpen] = useState(false)
  const [root, setRoot] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState(false)
  async function save(event: FormEvent) {
    event.preventDefault()
    setBusy(true); setError(null)
    try { await setStorageRoot({ data: { root: root.trim() || null } }); setSaved(true) } catch (cause) { setError(errorMessage(cause)) } finally { setBusy(false) }
  }
  if (!open) return <Button variant="outline" onClick={() => setOpen(true)}>Use another folder…</Button>
  if (saved) return <p role="status" className="text-small text-muted-foreground">Saved. Restart AIStudio to use it.</p>
  return <form onSubmit={(event) => void save(event)} className="space-y-2">
    <Input autoFocus aria-label="Storage folder" value={root} onChange={(event) => setRoot(event.target.value)} placeholder={current ?? 'Absolute path, e.g. /data/aistudio'} />
    <ErrorLine variant="inline" message={error} />
    <div className="flex gap-2"><Button type="submit" disabled={busy || !root.trim()}>{busy ? <LoaderCircle className="size-4 animate-spin" /> : null}Save folder</Button><Button type="button" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button></div>
    <p className="text-[11px] text-muted-foreground">Nothing is moved. The new folder takes effect when AIStudio restarts.</p>
  </form>
}

/** No settings, provider credentials, model requests or workspace UI mounts before the storage root is usable. */
export function StorageGate({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient()
  const check = useQuery(storageCheckQuery)
  const paths = useQuery({ ...storagePathsQuery, enabled: check.isError })
  const [ready, setReady] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [restoreOpen, setRestoreOpen] = useState(false)
  // A usable root stays usable through a failed refresh; only a fresh failure before any success shows the error.
  const [kept, setKept] = useState(false)
  if (check.isSuccess && !kept) setKept(true)
  const open = check.isSuccess || kept
  const prepared = useQuery({ queryKey: ['global-settings-bootstrap'], meta: APP_SCOPE, queryFn: ({ signal }) => prepareGlobalSettings({ signal }), enabled: open, staleTime: Infinity, retry: false })
  const catalog = useQuery({ ...catalogQuery, enabled: Boolean(open && prepared.data), retry: false })
  const policies = useQuery({ ...policiesQuery, enabled: Boolean(open && prepared.data), retry: false })

  const lifecycle = useMemo(() => createStorageLifecycle({
    clear: () => {
      clearSettingsDrafts()
      resetTabs()
      closeFloatingWindows(() => true)
      resetAppState()
      applyTheme('system')
      applyTypography(undefined)
      // Reset, not remove: observers mounted above this gate (the event hub) keep their query and see it refetch.
      void queryClient.resetQueries({ predicate: (query) => !['storage-check', 'startup-status', 'global-settings-bootstrap'].includes(String(query.queryKey[0])) })
    },
    apply: (bootstrap) => {
      applyUiState(bootstrap.ui)
      applyTheme(appStore.state.theme)
      queryClient.setQueryData(uiStateQuery.queryKey, bootstrap.ui)
      queryClient.setQueryData(catalogQuery.queryKey, bootstrap.catalog)
      queryClient.setQueryData(policiesQuery.queryKey, bootstrap.policies)
      setError(null)
    },
  }), [queryClient])
  useEffect(() => {
    setReady(lifecycle.update(open, open ? prepared.data : undefined))
  }, [lifecycle, open, prepared.data])

  if (open && ready && catalog.data && policies.data && !catalog.isError && !policies.isError) return <CatalogProvider catalog={catalog.data}><PoliciesProvider policies={policies.data}><MonacoAccessibilityBoundary>{children}</MonacoAccessibilityBoundary></PoliciesProvider></CatalogProvider>
  if (check.isPending || (open && !prepared.isError && !catalog.isError && !policies.isError && !error)) return <GateHold />
  return <div className="grid min-h-dvh place-items-center bg-background p-6 text-foreground">
    <div className="w-full max-w-md space-y-4 rounded-xl border border-border bg-card p-6">
      <HardDrive className="size-8 text-primary" />
      {open
        ? <>
          <h1 className="font-serif text-heading">Settings could not load</h1>
          <ErrorLine variant="inline" message={prepared.error?.message ?? catalog.error?.message ?? policies.error?.message ?? error} />
          <div className="flex flex-wrap gap-2"><Button variant="outline" onClick={() => void Promise.all([prepared.refetch(), catalog.refetch(), policies.refetch()])}>Retry settings initialization</Button><Button variant="outline" onClick={() => setRestoreOpen(true)}>Restore shipped defaults</Button></div>
        </>
        : <>
          <h1 className="font-serif text-heading">Storage unavailable{paths.data ? `: ${paths.data.root}` : ''}</h1>
          <ErrorLine variant="inline" message={check.error?.message ?? 'The storage folder cannot be read or written.'} />
          <p className="text-small text-muted-foreground">If it lives on a drive, mount the drive and retry.</p>
          <div className="flex flex-wrap gap-2"><Button variant="outline" disabled={check.isFetching} onClick={() => void check.refetch()}>{check.isFetching ? <LoaderCircle className="size-4 animate-spin" /> : null}Retry</Button></div>
          <UseAnotherFolder current={paths.data?.defaultRoot} />
        </>}
      <ConfirmDialog open={restoreOpen && open} onOpenChange={setRestoreOpen} title="Restore all shipped settings?" description="Replace global settings and their conflict history with the current defaults on disk. Provider credentials, runtime state, workspace content and workspace overrides are preserved." confirmLabel="Restore settings" onConfirm={async () => {
        await restoreGlobalSettingsDefaults()
        const result = await prepared.refetch()
        if (result.isError) throw result.error
      }} />
    </div>
  </div>
}
