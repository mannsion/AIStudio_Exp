import { Check, ChevronLeft, ChevronRight, Copy } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import { civitaiPageUrl } from '../../../core/src/references.ts'
import type { ModelDetail as ModelDetailData, ModelVersion } from '../../../core/src/types.ts'
import { formatCompactNumber, formatRelativeTime } from '../lib/format.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { IconButton } from '../primitives/icon-button.tsx'
import { Tabs, TabsList, TabsTrigger } from '../primitives/tabs.tsx'
import { DetailHeader } from './detail-header.tsx'
import { FileTable } from './file-table.tsx'
import { KindBadge } from './kind-badge.tsx'
import { ModelCardMarkdown } from './model-card-markdown.tsx'
import { NsfwImage } from './nsfw-image.tsx'
import { SourceBadge } from './source-badge.tsx'

/** Civitai's commercial-use permission codes, in words */
const COMMERCIAL_USE: Record<string, string> = {
  None: 'no commercial use', Image: 'sell generated images', RentCivit: 'run on Civitai', Rent: 'run as a paid service', Sell: 'sell the model',
}

function CopyableWord({ word }: { word: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <button
      type="button"
      onClick={() => {
        navigator.clipboard?.writeText(word).then(() => {
          setCopied(true)
          setTimeout(() => setCopied(false), 1200)
        })
      }}
      className="inline-flex items-center gap-1 rounded-md border border-border bg-muted px-1.5 py-0.5 font-mono text-small hover:bg-accent"
    >
      {word}
      {copied ? <Check className="size-3" /> : <Copy className="size-3 opacity-60" />}
    </button>
  )
}

function Gallery({ version, nsfw, nsfwThreshold, imageUrl, index, onIndexChange }: {
  version: ModelVersion
  nsfw: boolean
  nsfwThreshold: number
  imageUrl: (url: string) => string
  index: number
  onIndexChange: (index: number) => void
}) {
  const images = version.images
  if (images.length === 0) return null
  index = Math.min(Math.max(0, index), images.length - 1)
  const current = images[index]
  const setIndex = (next: (index: number) => number) => onIndexChange(next(index))
  const meta = current?.meta ? Object.entries(current.meta).filter(([, value]) => value !== undefined && value !== null) : []
  return (
    <div className="flex flex-col gap-2">
      {/* the whole image as a viewer shows it: never cropped or enlarged, scaled down to fit the width and 70% of the
          viewport's height, centred on a dark backdrop */}
      <div className="relative flex min-h-40 items-center justify-center overflow-hidden rounded-md bg-black/85">
        <NsfwImage
          src={imageUrl(current.url)} alt={`${version.name} sample ${index + 1}`}
          nsfwLevel={nsfw ? Math.max(current.nsfwLevel, nsfwThreshold) : current.nsfwLevel} threshold={nsfwThreshold}
          fit="contain" className="max-w-full" imageClassName="max-h-[70vh] max-w-full" loading="eager"
        />
        {images.length > 1 && (
          <>
            <IconButton label="Previous image" icon={<ChevronLeft />} className="absolute top-1/2 left-2 -translate-y-1/2 bg-background/80" onClick={() => setIndex((i) => (i - 1 + images.length) % images.length)} />
            <IconButton label="Next image" icon={<ChevronRight />} className="absolute top-1/2 right-2 -translate-y-1/2 bg-background/80" onClick={() => setIndex((i) => (i + 1) % images.length)} />
          </>
        )}
      </div>
      <div className="flex gap-1.5 overflow-x-auto">
        {images.map((image, i) => (
          <button
            key={image.url + i}
            type="button"
            onClick={() => onIndexChange(i)}
            aria-label={`Sample ${i + 1}`}
            className={cn('h-12 w-12 shrink-0 overflow-hidden rounded border', i === index ? 'border-ring' : 'border-border opacity-70')}
          >
            {/* a thumbnail blurs like its image; it is revealed in the main view */}
            <NsfwImage src={imageUrl(image.url)} alt="" nsfwLevel={nsfw ? Math.max(image.nsfwLevel, nsfwThreshold) : image.nsfwLevel} threshold={nsfwThreshold} revealable={false} className="size-full" />
          </button>
        ))}
      </div>
      {meta.length > 0 && (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 rounded-md border border-border bg-muted/40 p-2.5 text-small sm:grid-cols-3">
          {meta.map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="truncate text-muted-foreground capitalize">{key}</dt>
              <dd className="truncate" title={String(value)}>{String(value)}</dd>
            </div>
          ))}
        </dl>
      )}
    </div>
  )
}

export type ModelDetailProps = {
  detail: ModelDetailData
  selectedVersionId?: string
  onSelectVersion?: (versionId: string) => void
  selectedFiles?: Set<string>
  onToggleFile?: (path: string, selected: boolean) => void
  nsfwThreshold?: number
  /** maps a remote image URL to what the page loads (the server thumbnail cache); default: as given */
  imageUrl?: (url: string) => string
  /** the viewer is browsing NSFW: Civitai links open on civitai.red (an NSFW model always does) */
  browsingNsfw?: boolean
  /** the primary action for the selected version (e.g. `DownloadAction`), shown top right */
  action?: ReactNode
  /** badges in place of the source and kind (a source's own words: its type, base model, …) */
  badges?: ReactNode
  /** more facts after the stats (dates, Early Access, …) */
  facts?: ReactNode
  /** under the trigger words: what else to do with this model (more from its creator, its tags) */
  related?: ReactNode
  /** the gallery image shown (controlled, so a host can remember it); uncontrolled when omitted */
  imageIndex?: number
  onImageIndexChange?: (index: number) => void
  className?: string
}

export function ModelDetail({
  detail, selectedVersionId, onSelectVersion, selectedFiles, onToggleFile, nsfwThreshold = 4, imageUrl = (url) => url, browsingNsfw = false, action,
  badges, facts, related, imageIndex, onImageIndexChange, className,
}: ModelDetailProps) {
  const version = detail.versions.find((v) => v.id === selectedVersionId) ?? detail.versions[0]
  const license = detail.license
  const [ownImageIndex, setOwnImageIndex] = useState(0)

  return (
    <div className={cn('flex flex-col gap-4', className)}>
      <DetailHeader
        title={detail.name}
        href={civitaiPageUrl(detail.url, detail.nsfw || browsingNsfw)}
        badges={badges ?? (
          <>
            <SourceBadge source={detail.source} />
            {detail.kind && <KindBadge kind={detail.kind} />}
            {detail.creator && <span className="text-small text-muted-foreground">by {detail.creator.name}</span>}
          </>
        )}
        facts={(detail.stats || facts) && (
          <>
            {detail.stats?.downloads !== undefined && <span>{formatCompactNumber(detail.stats.downloads)} downloads</span>}
            {detail.stats?.likes !== undefined && <span>{formatCompactNumber(detail.stats.likes)} likes</span>}
            {detail.stats?.rating !== undefined && <span>{detail.stats.rating.toFixed(1)} ★ ({detail.stats.ratingCount ?? 0})</span>}
            {facts}
          </>
        )}
        action={version && action}
      />

      {detail.versions.length > 1 && (
        <Tabs value={version?.id} onValueChange={onSelectVersion} className="min-w-0">
          <TabsList className="w-full max-w-full justify-start overflow-x-auto [&>*]:shrink-0">
            {detail.versions.map((v) => <TabsTrigger key={v.id} value={v.id}>{v.name}</TabsTrigger>)}
          </TabsList>
        </Tabs>
      )}

      {version && (
        <div className="flex flex-col gap-4">
          <Gallery
            version={version}
            nsfw={detail.nsfw}
            nsfwThreshold={nsfwThreshold}
            imageUrl={imageUrl}
            index={imageIndex ?? ownImageIndex}
            onIndexChange={onImageIndexChange ?? setOwnImageIndex}
          />

          {version.triggerWords.length > 0 && (
            <div className="flex flex-col gap-1.5">
              <p className="text-small font-medium text-muted-foreground">Trigger words</p>
              <div className="flex flex-wrap gap-1.5">
                {version.triggerWords.map((word) => <CopyableWord key={word} word={word} />)}
              </div>
            </div>
          )}

          {related}

          <div className="flex flex-col gap-1.5">
            <p className="text-small font-medium text-muted-foreground">Files — published {formatRelativeTime(version.publishedAt)}</p>
            <FileTable files={version.files} selected={selectedFiles} onToggle={onToggleFile} />
          </div>
        </div>
      )}

      {detail.description && <ModelCardMarkdown markdown={detail.description} imageUrl={imageUrl} />}
      {detail.card && <ModelCardMarkdown markdown={detail.card} imageUrl={imageUrl} />}

      {license && (
        <div className="flex flex-col gap-1.5 rounded-md border border-border p-2.5 text-small">
          <p className="font-medium text-muted-foreground">License</p>
          <div className="flex flex-wrap items-center gap-1.5">
            {(license.name ?? license.id) && <span>{license.name ?? license.id}</span>}
            {license.url && <a href={license.url} target="_blank" rel="noreferrer" className="text-primary underline">terms</a>}
            {license.commercialUse && license.commercialUse.map((use) => <Badge key={use} variant="outline">{COMMERCIAL_USE[use] ?? use}</Badge>)}
            {license.derivatives !== undefined && <Badge variant={license.derivatives ? 'muted' : 'outline'}>{license.derivatives ? 'derivatives allowed' : 'no derivatives'}</Badge>}
            {license.credit !== undefined && <Badge variant={license.credit ? 'muted' : 'outline'}>{license.credit ? 'credit required' : 'no credit required'}</Badge>}
          </div>
        </div>
      )}
    </div>
  )
}
