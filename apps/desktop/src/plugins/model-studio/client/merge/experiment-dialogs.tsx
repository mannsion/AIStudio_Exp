import { useQueryClient } from '@tanstack/react-query'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { plural } from '~/lib/format'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { MERGE_HREF, mergeHref } from '../library/tree'
import { deleteMergeExperiment } from './api'
import { refreshMerge, useMergeLibrary } from './hooks'

/**
 * Confirms and deletes an experiment (the experiment page's menu and the workspace tree use this one): its agent stops, then its
 * work, its candidates leave the engine's RAM and its files go (api.ts `deleteMergeExperiment`). Its page moves to another
 * experiment, else Merge Exp's home, and its tabs close. Models already saved to Weightroom stay.
 */
export function DeleteExperimentDialog({ experimentId, onClose }: { experimentId: string | null; onClose: () => void }) {
  const library = useMergeLibrary()
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const experiment = library.data?.experiments.find((item) => item.id === experimentId)

  async function remove(id: string) {
    await deleteMergeExperiment({ data: { id } })
    refreshMerge(queryClient)
    const page = mergeHref(id)
    if (pathname === page) {
      const next = library.data?.experiments.find((item) => item.id !== id)
      await host.navigation.open(next ? mergeHref(next.id) : MERGE_HREF)
    }
    host.tabs.closeUnder(page)
  }

  return <ConfirmDialog
    open={Boolean(experimentId)}
    onOpenChange={(open) => { if (!open) onClose() }}
    destructive
    title={`Delete ${experiment ? `“${experiment.name}”` : 'this experiment'}?`}
    description={`It and its ${plural(experiment?.candidates ?? 0, 'candidate')} and test renders are removed. Models already saved to Weightroom stay.`}
    confirmLabel="Delete"
    onConfirm={() => experimentId ? remove(experimentId) : undefined}
  />
}
