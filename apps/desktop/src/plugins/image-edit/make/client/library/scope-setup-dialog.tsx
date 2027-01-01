import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo } from 'react'
import { PictureSetupDialog } from '~/components/picture-setup'
import type { PictureSetup, SetupFieldGroup, SetupFieldId, SetupLevelRef } from '~/lib/picture-setup'
import { useWorkspacePictureLevels } from '~/lib/picture-setup/use-workspace'
import { getScopeView, saveScopeConfig, scopeViewQuery } from '~/plugins/image-edit/make/client/api'
import { SCOPE_DESCRIPTIONS, scopeDraftOf } from '~/plugins/image-edit/make/client/library/config-source'
import type { ScopeKey } from '~/plugins/image-edit/make/contracts/types'

/** Every group of the picture setup, the agent's included: a Make scope shows all of them. */
const GROUPS: readonly SetupFieldGroup[] = ['generate', 'sampling', 'passes', 'edit', 'agent', 'advanced']

/** The prompting preset follows the model, so a scope never sets it. */
const HIDDEN: readonly SetupFieldId[] = ['preset']

/**
 * /config of one scope (a folder or a session) on the shared picture-setup editor. The chain above the scope is the
 * workspace's picture levels for the scope's engine, then the folders above it. The editor's own engine field switches the
 * engine (a level that picks another engine starts the engine-bound fields over). Saving keeps only what differs from what the scope inherits
 * (`saveScopeConfig`), so later changes above it still reach the fields it left alone.
 */
export function ScopeSetupDialog({ scope, label, open, onOpenChange }: {
  scope: ScopeKey
  label: string
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const queryClient = useQueryClient()
  const view = useQuery(scopeViewQuery(scope))
  const workspace = useWorkspacePictureLevels(view.data?.setup.engine ?? null)
  const levels = useMemo(() => [...workspace, ...view.data?.levels ?? []], [workspace, view.data?.levels])
  if (!view.data) return null
  const here: SetupLevelRef = { kind: scope.kind, id: scope.id, label }

  const save = async (setup: PictureSetup | null) => {
    // read again so the draft inherits what the levels above are now, not what they were when the dialog opened
    const current = await getScopeView({ data: { scope } })
    const saved = await saveScopeConfig({ data: { scope, draft: scopeDraftOf(current.setup, setup) } })
    queryClient.setQueryData(scopeViewQuery(scope).queryKey, saved)
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ['image-scope'] }),
      queryClient.invalidateQueries({ queryKey: ['picture-setup'] }),
      ...(scope.kind === 'session' ? [queryClient.invalidateQueries({ queryKey: ['image-session', scope.id, 'effective-size'] })] : []),
    ])
  }

  return <PictureSetupDialog
    open={open}
    onOpenChange={onOpenChange}
    title={`Image setup · ${label}`}
    description={SCOPE_DESCRIPTIONS[scope.kind]}
    levels={levels}
    here={here}
    value={view.data.setup.own}
    groups={GROUPS}
    hide={HIDDEN}
    onSave={save}
  />
}
