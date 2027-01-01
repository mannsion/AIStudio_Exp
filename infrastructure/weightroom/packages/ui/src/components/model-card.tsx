import { Download, Heart, Star } from 'lucide-react'
import type { ReactNode } from 'react'
import type { ModelStatus } from '../../../core/src/status.ts'
import type { Kind, SourceId } from '../../../core/src/types.ts'
import { formatBytes, formatCompactNumber } from '../lib/format.ts'
import { jobPercent } from '../lib/status.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { Progress } from '../primitives/progress.tsx'
import type { FamilyLineageEntry } from './family-badge.tsx'
import { FamilyBadge } from './family-badge.tsx'
import { ModelPlaceholder } from './kind-icon.tsx'
import { KindBadge } from './kind-badge.tsx'
import { NsfwImage } from './nsfw-image.tsx'
import { SourceBadge } from './source-badge.tsx'
import { ModelStatusBadge } from './status-badge.tsx'

export type ModelCardProps = {
  name: string
  version?: string
  /** null: not known yet (a Hugging Face search hit; the file preflight tells) */
  kind: Kind | null
  kindLabel?: string
  family: string | null
  familyLabel?: string
  familyLineage?: FamilyLineageEntry[]
  source?: SourceId
  thumbnail?: string
  nsfw?: boolean
  nsfwLevel?: number
  /** default 4 ("mature"+) when omitted — the host should pass its own setting */
  nsfwThreshold?: number
  stats?: { downloads?: number; likes?: number; rating?: number }
  triggerWords?: string[]
  size?: number
  precision?: string | null
  /** where it stands in this library (installed, downloading, …), shown on the image */
  status?: ModelStatus
  /** who made it */
  creator?: string
  /** a mark on the image's other corner (e.g. Early Access) */
  flag?: ReactNode
  /** more badges after kind and family (e.g. a base model weightroom has no family for) */
  badges?: ReactNode
  selected?: boolean
  onClick?: () => void
  className?: string
}

export function ModelCard({
  name, version, kind, kindLabel, family, familyLabel, familyLineage, source, thumbnail, nsfw, nsfwLevel = 0,
  nsfwThreshold = 4, stats, triggerWords, size, precision, status, creator, flag, badges, selected, onClick, className,
}: ModelCardProps) {
  const working = status?.state === 'downloading' || status?.state === 'paused' || status?.state === 'queued' ? status : null
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        'group flex flex-col overflow-hidden rounded-lg border border-border bg-card text-left text-card-foreground shadow-xs transition-colors hover:border-ring/60',
        selected && 'ring-2 ring-ring',
        className,
      )}
    >
      <div className="relative aspect-[3/4] w-full bg-muted">
        {thumbnail
          ? (
            <NsfwImage
              src={thumbnail}
              alt={name}
              nsfwLevel={nsfw ? Math.max(nsfwLevel, nsfwThreshold) : nsfwLevel}
              threshold={nsfwThreshold}
              className="size-full"
              fallback={<ModelPlaceholder kind={kind} family={family} />}
            />
          )
          : <ModelPlaceholder kind={kind} family={family} />}
        {status && <ModelStatusBadge status={status} className="pointer-events-none absolute top-2 left-2 shadow-xs" />}
        {flag && <div className="pointer-events-none absolute top-2 right-2">{flag}</div>}
        {working && <Progress value={working.state === 'queued' ? 0 : jobPercent(working.job)} className="absolute inset-x-0 bottom-0 h-1 rounded-none bg-background/60" />}
      </div>
      <div className="flex flex-1 flex-col gap-1.5 p-2.5">
        <p className="truncate text-ui font-medium leading-tight" title={name}>{name}</p>
        {version && <p className="truncate text-small text-muted-foreground" title={version}>{version}</p>}
        {creator && <p className="truncate text-small text-muted-foreground" title={creator}>by {creator}</p>}
        <div className="flex flex-wrap gap-1">
          {kind && <KindBadge kind={kind} label={kindLabel} />}
          {family && <FamilyBadge family={family} label={familyLabel} lineage={familyLineage} />}
          {badges}
          {source && <SourceBadge source={source} />}
        </div>
        {triggerWords && triggerWords.length > 0 && (
          <div className="flex min-w-0 items-center gap-1" title={triggerWords.join(', ')}>
            <Badge variant="outline" className="min-w-0 shrink truncate font-mono font-normal">{triggerWords[0]}</Badge>
            {triggerWords.length > 1 && <Badge variant="outline" className="font-normal">+{triggerWords.length - 1}</Badge>}
          </div>
        )}
        <div className="mt-auto flex items-center gap-3 pt-1 text-small text-muted-foreground">
          {stats?.downloads !== undefined && (
            <span className="inline-flex items-center gap-1"><Download className="size-3" />{formatCompactNumber(stats.downloads)}</span>
          )}
          {stats?.likes !== undefined && (
            <span className="inline-flex items-center gap-1"><Heart className="size-3" />{formatCompactNumber(stats.likes)}</span>
          )}
          {stats?.rating !== undefined && (
            <span className="inline-flex items-center gap-1"><Star className="size-3" />{stats.rating.toFixed(1)}</span>
          )}
          {size !== undefined && <span className="ml-auto">{formatBytes(size)}</span>}
          {precision && <span className={cn(size === undefined && 'ml-auto')}>{precision}</span>}
        </div>
      </div>
    </button>
  )
}
