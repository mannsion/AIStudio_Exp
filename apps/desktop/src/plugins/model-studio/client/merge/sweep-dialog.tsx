import { Modal } from '~/components/ui/modal'
import type { MergePlot } from '../../contracts/merge'
import type { MergeExperimentView } from './api'
import { PlotBuilder } from './plot-builder'

/**
 * A sweep is a one-axis XY plot: this dialog is the plot builder in a window, for callers that want it over another page (the
 * XY tab has the same builder inline). Without a `view` there is nothing to plot and it stays closed.
 */
export function SweepDialog({ open, onOpenChange, view, onStarted }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  view?: MergeExperimentView
  onStarted?: (plot: MergePlot) => void
}) {
  return <Modal open={open && Boolean(view)} onOpenChange={onOpenChange} title="XY plot" width="2xl" bodyClassName="p-4"
    description="Change one or two things across a grid of candidates. Give only an X axis for a sweep.">
    {view ? <PlotBuilder view={view} onStarted={(plot) => { onOpenChange(false); onStarted?.(plot) }} onCancel={() => onOpenChange(false)} /> : null}
  </Modal>
}
