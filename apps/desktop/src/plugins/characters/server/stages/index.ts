import type { StageExecutor } from '../../contracts/runner'
import type { StageId } from '../../contracts/types'

/** Each stage's executor, loaded on first use (each pulls in its engine's client). */
export async function stageExecutor(stage: StageId): Promise<StageExecutor> {
  switch (stage) {
    case 'design': return (await import('./design')).design
    case 'views': return (await import('./views')).views
    case 'sculpt': return (await import('./sculpt')).sculpt
    case 'skeleton': return (await import('./skeleton')).skeleton
    case 'flesh': return (await import('./flesh')).flesh
    case 'skin': return (await import('./skin')).skin
    case 'paint': return (await import('./paint')).paint
    case 'hair': return (await import('./hair')).hair
    case 'rig': return (await import('./rig')).rig
    case 'motion': return (await import('./motion')).motion
  }
}
