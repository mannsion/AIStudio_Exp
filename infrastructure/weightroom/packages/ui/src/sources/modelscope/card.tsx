import { Download, Lock, Star } from 'lucide-react'
import type { ModelStatus } from '../../../../core/src/status.ts'
import type { Family, KindInfo, ModelScopeModelInfo, ModelScopeSearchHit } from '../../../../core/src/types.ts'
import { buildFamilyLineage } from '../../lib/family-lineage.ts'
import { formatCompactNumber, formatRelativeTime } from '../../lib/format.ts'
import { jobPercent } from '../../lib/status.ts'
import { cn } from '../../lib/utils.ts'
import { Badge } from '../../primitives/badge.tsx'
import { Progress } from '../../primitives/progress.tsx'
import { Skeleton } from '../../primitives/skeleton.tsx'
import { SimpleTooltip } from '../../primitives/tooltip.tsx'
import { FamilyBadge } from '../../components/family-badge.tsx'
import { KindBadge } from '../../components/kind-badge.tsx'
import { NsfwImage } from '../../components/nsfw-image.tsx'
import { ModelStatusBadge } from '../../components/status-badge.tsx'

export function ModelScopeFactBadges({ info, max = 4 }: { info: ModelScopeModelInfo; max?: number }) {
  const libs = info.libraries.slice(0, max)
  return (
    <>
      {info.task && <Badge variant="secondary" className="font-normal">{info.task}</Badge>}
      {libs.map((library) => <Badge key={library} variant="outline" className="font-normal">{library}</Badge>)}
      {info.gated && (
        <SimpleTooltip label="Accept terms on modelscope.cn (and set MODELSCOPE_API_TOKEN) if required">
          <Badge variant="outline" className="font-normal"><Lock />Restricted</Badge>
        </SimpleTooltip>
      )}
    </>
  )
}

export type ModelScopeModelCardProps = {
  hit: ModelScopeSearchHit
  families: Family[]
  kinds: KindInfo[]
  thumbnail?: string
  nsfwThreshold: number
  status?: ModelStatus
  selected?: boolean
  onOpen: () => void
}

export function ModelScopeModelCard({ hit, families, kinds, thumbnail, nsfwThreshold, status, selected, onOpen }: ModelScopeModelCardProps) {
  const [author, ...rest] = hit.id.split('/')
  const name = rest.join('/') || author
  const working = status?.state === 'downloading' || status?.state === 'paused' || status?.state === 'queued' ? status : null
  return (
    <button
      type="button"
      onClick={onOpen}
      className={cn(
        'relative flex min-w-0 flex-col gap-2 overflow-hidden rounded-lg border border-border bg-card p-3 text-left text-card-foreground shadow-xs transition-colors hover:border-ring/60',
        selected && 'ring-2 ring-ring',
      )}
    >
      <div className="flex min-w-0 items-start gap-3">
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          {rest.length > 0 && <p className="truncate text-small text-muted-foreground">{author}/</p>}
          <p className="truncate text-ui font-semibold leading-tight" title={hit.id}>{name}</p>
        </div>
        {thumbnail && (
          <NsfwImage
            src={thumbnail}
            alt=""
            nsfwLevel={hit.nsfw ? nsfwThreshold : 0}
            threshold={nsfwThreshold}
            className="size-14 shrink-0 rounded-md bg-muted"
            fallback={<div className="size-full bg-muted" />}
          />
        )}
      </div>
      <div className="flex flex-wrap items-center gap-1">
        {status && <ModelStatusBadge status={status} />}
        {hit.kind && <KindBadge kind={hit.kind} label={kinds.find((kind) => kind.id === hit.kind)?.label} />}
        {hit.family && <FamilyBadge family={hit.family} label={families.find((family) => family.id === hit.family)?.label} lineage={buildFamilyLineage(hit.family, families)} />}
        <ModelScopeFactBadges info={hit.modelscope} />
      </div>
      <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-1 text-small text-muted-foreground">
        {hit.stats?.downloads !== undefined && <span className="inline-flex items-center gap-1"><Download className="size-3" />{formatCompactNumber(hit.stats.downloads)}</span>}
        {hit.stats?.likes !== undefined && <span className="inline-flex items-center gap-1"><Star className="size-3" />{formatCompactNumber(hit.stats.likes)}</span>}
        {hit.updatedAt && <span className="ml-auto">updated {formatRelativeTime(hit.updatedAt)}</span>}
      </div>
      {working && <Progress value={working.state === 'queued' ? 0 : jobPercent(working.job)} className="absolute inset-x-0 bottom-0 h-1 rounded-none bg-background/60" />}
    </button>
  )
}

export function ModelScopeCardSkeleton() {
  return <Skeleton className="h-32 w-full" />
}
