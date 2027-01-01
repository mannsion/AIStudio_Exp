import type { ReactNode } from 'react'
import { Resizer } from '~/components/dock/resizer'
import { usePolicies } from '~/lib/policies/context'
import { resizeViewPanel, useApp, viewPanel } from '~/store/app-store'

/**
 * The side panel of the view in front (an agent, a view's tools), beside the view under its tab. Each view keeps its
 * own shown/hidden state and width; the toggle sits at the end of the tab strip and in the panel's own header.
 */
export function ViewPanel({ owner, children }: { owner: string; children: ReactNode }) {
  const policy = usePolicies().ui.dock
  const open = useApp((state) => viewPanel(state, owner).open)
  const width = useApp((state) => viewPanel(state, owner).width)
  if (!open) return null
  return <>
    <Resizer orientation="x" onDelta={(delta) => resizeViewPanel(owner, -delta, policy)} className="-mx-0.5" />
    <div className="flex min-h-0 shrink-0 flex-col overflow-hidden" style={{ width }}>{children}</div>
  </>
}
