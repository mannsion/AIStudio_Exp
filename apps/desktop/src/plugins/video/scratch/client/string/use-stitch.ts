import type { MediaItem, ScratchSession, ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { stitchPlan } from '../../domain/rows'
import { type ScratchData, useScratchSelect } from '../state/scratch-context'

/** Where the stitch stands: what keeps the string from stitching, the newest stitched video, one being made, a failure. */
export type StitchState = {
  /** How many clips a stitch joins: every row of a string, every video with an active output in an H3Test. */
  rows: number
  /** What keeps the string from stitching (`stitchPlan`'s words); none when it can. */
  problems: readonly string[]
  /** The newest finished stitched video, and whether it is made of the very takes the rows use now. */
  ready: { id: string; fresh: boolean } | null
  /** A stitch being made now: its media id (its live run, and what stopping it names). */
  running: string | null
  /** Why the newest stitch failed, when it did. */
  failed: string | null
}

type Plan = ReturnType<typeof stitchPlan>
let planned: { session: ScratchSession; takes: readonly ScratchTake[]; plan: Plan } | null = null

/** The stitch plan, made again only when the session or its takes change (a run's progress changes neither). */
function planOf(data: ScratchData): Plan {
  if (planned && planned.session === data.session && planned.takes === data.takes) return planned.plan
  const plan = stitchPlan(data.session, data.takes as ScratchTake[])
  planned = { session: data.session, takes: data.takes, plan }
  return plan
}

/** The stitch's state from the session data (the bin's media with origin `stitch` against the rows' chosen takes). */
export function stitchStateOf(data: ScratchData): StitchState {
  const plan = planOf(data)
  let newest: MediaItem | null = null
  let ready: MediaItem | null = null
  let running: MediaItem | null = null
  for (const item of data.mediaList) {
    if (item.origin.by !== 'stitch') continue
    if (!newest || item.createdAt >= newest.createdAt) newest = item
    if (item.state === 'ready' && (!ready || item.createdAt >= ready.createdAt)) ready = item
    if (item.state === 'running' && (!running || item.createdAt >= running.createdAt)) running = item
  }
  const made = ready?.origin.by === 'stitch' ? ready.origin.takes : []
  const fresh = !plan.problems.length && made.length === plan.clips.length && made.every((takeId, index) => takeId === plan.clips[index]!.takeId)
  return {
    rows: data.session.kind === 'test' ? plan.clips.length : data.session.rows.length,
    problems: plan.problems,
    ready: ready ? { id: ready.id, fresh } : null,
    running: running?.id ?? null,
    failed: newest?.state === 'failed' ? newest.error ?? 'The stitch failed.' : null,
  }
}

const sameStitch = (a: StitchState, b: StitchState) =>
  a.rows === b.rows && a.running === b.running && a.failed === b.failed && (a.problems === b.problems || a.problems.join('\n') === b.problems.join('\n')) &&
  (a.ready === b.ready || (a.ready !== null && b.ready !== null && a.ready.id === b.ready.id && a.ready.fresh === b.ready.fresh))

/** The stitch's state (re-renders only when it changes). */
export const useStitch = (): StitchState => useScratchSelect(stitchStateOf, sameStitch)
