import { Download, Flame, GitBranch, Heart, Lock } from 'lucide-react'
import type { ModelStatus } from '../../../../core/src/status.ts'
import { HF_RELATIONS } from '../../../../core/src/search.ts'
import type { Family, HfModelInfo, HfSearchHit, KindInfo } from '../../../../core/src/types.ts'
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

/** 176943899520 → '177B', 751632384 → '752M'. */
export function formatParameters(count: number | undefined): string | undefined {
  if (!count) return undefined
  const [value, unit] = count >= 1e12 ? [count / 1e12, 'T'] : count >= 1e9 ? [count / 1e9, 'B'] : count >= 1e6 ? [count / 1e6, 'M'] : [count / 1e3, 'K']
  return `${value >= 100 ? Math.round(value) : Number(value.toFixed(1))}${unit}`
}

/** The Hub's facts as badges: task, library, size, and the quants (or dtypes) on offer. */
export function HfFactBadges({ info, max = 4 }: { info: HfModelInfo; max?: number }) {
  const parameters = formatParameters(info.parameters)
  const precisions = info.quantizations.length ? info.quantizations : info.dtypes
  return (
    <>
      {info.task && <Badge variant="secondary" className="font-normal">{info.task}</Badge>}
      {info.library && <Badge variant="outline" className="font-normal">{info.library}</Badge>}
      {parameters && <Badge variant="outline" className="font-normal">{parameters} params</Badge>}
      {info.gated && (
        <SimpleTooltip label="Accept the repo's terms on huggingface.co (and set HF_TOKEN) to download">
          <Badge variant="outline" className="font-normal"><Lock />Gated</Badge>
        </SimpleTooltip>
      )}
      {precisions.length > 0 && (
        <SimpleTooltip label={precisions.length > max ? precisions.join(', ') : undefined}>
          <span className="inline-flex flex-wrap gap-1">
            {precisions.slice(0, max).map((label) => <Badge key={label} variant="muted" className="font-mono font-normal">{label}</Badge>)}
            {precisions.length > max && <Badge variant="muted" className="font-normal">+{precisions.length - max}</Badge>}
          </span>
        </SimpleTooltip>
      )}
    </>
  )
}

/** "Quantization of Qwen/Qwen3.8-Flash-Next" — what a repo derives from, in the Hub's words. */
export function relationText(info: HfModelInfo): string | undefined {
  const [base] = info.baseModels
  if (!base) return undefined
  const relation = HF_RELATIONS.find((item) => item.id === base.relation)
  return `${relation ? relation.label : 'Based on'}${relation ? ' of' : ''} ${base.repo}`
}

export type HfModelCardProps = {
  hit: HfSearchHit
  families: Family[]
  kinds: KindInfo[]
  thumbnail?: string
  nsfwThreshold: number
  status?: ModelStatus
  selected?: boolean
  onOpen: () => void
}

/**
 * Text first — most Hub repos have no picture: the repo id, what it is (task, library, size,
 * quants), what it derives from, its numbers and age; a small thumbnail only when the card has an
 * example image.
 */
export function HfModelCard({ hit, families, kinds, thumbnail, nsfwThreshold, status, selected, onOpen }: HfModelCardProps) {
  const [author, ...rest] = hit.id.split('/')
  const name = rest.join('/') || author
  const working = status?.state === 'downloading' || status?.state === 'paused' || status?.state === 'queued' ? status : null
  const derived = relationText(hit.hf)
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
          {derived && (
            <p className="flex min-w-0 items-center gap-1 text-small text-muted-foreground" title={derived}>
              <GitBranch className="size-3 shrink-0" />
              <span className="truncate">{derived}</span>
            </p>
          )}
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
        <HfFactBadges info={hit.hf} />
      </div>
      <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-1 text-small text-muted-foreground">
        {hit.stats?.downloads !== undefined && <span className="inline-flex items-center gap-1"><Download className="size-3" />{formatCompactNumber(hit.stats.downloads)}</span>}
        {hit.stats?.likes !== undefined && <span className="inline-flex items-center gap-1"><Heart className="size-3" />{formatCompactNumber(hit.stats.likes)}</span>}
        {hit.hf.trending ? <span className="inline-flex items-center gap-1"><Flame className="size-3" />{formatCompactNumber(hit.hf.trending)}</span> : null}
        {hit.updatedAt && <span className="ml-auto">updated {formatRelativeTime(hit.updatedAt)}</span>}
      </div>
      {working && <Progress value={working.state === 'queued' ? 0 : jobPercent(working.job)} className="absolute inset-x-0 bottom-0 h-1 rounded-none bg-background/60" />}
    </button>
  )
}

/** What a page of text cards looks like while it loads. */
export function HfCardSkeleton() {
  return <Skeleton className="h-32 w-full" />
}
