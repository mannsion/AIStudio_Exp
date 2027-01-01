import { memo } from 'react'
import { T } from '~/plugins/video/scratch/contracts/targets'
import type { MediaItem, ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { takeName } from '../../domain/view'
import { useScratchData, useScratchJob } from '../state/scratch-context'
import { RunRing, runWords, useTakeEta } from './run-ring'

/** A take's live run: its ring with the stage in words, time elapsed and left, and the heartbeat. */
export const TakeRun = memo(function TakeRun({ take, size = 'md', className }: { take: ScratchTake; size?: 'lg' | 'md' | 'sm'; className?: string }) {
  const job = useScratchJob(take.id)
  const { takes } = useScratchData('takes')
  const eta = useTakeEta(take, takes)
  return <RunRing scratch={T.run(take.id)} job={job} startedAt={take.timings.startedAt ?? take.timings.queuedAt} etaSeconds={eta} size={size} className={className}
    label={size === 'sm' ? undefined : takeName(take)} words={runWords(job, take.state)} />
})

/** A picture, frame or clip being made: the same ring on its bin tile. */
export const MediaRun = memo(function MediaRun({ media, size = 'sm', className }: { media: MediaItem; size?: 'lg' | 'md' | 'sm'; className?: string }) {
  const job = useScratchJob(media.id)
  return <RunRing job={job} startedAt={media.createdAt} size={size} className={className} words={runWords(job, 'media')} label={size === 'sm' ? undefined : media.label} />
})
