import { Lock } from 'lucide-react'
import type { ModelStatus } from '../../../../core/src/status.ts'
import { civitaiTypeEntries } from '../../../../core/src/search.ts'
import { familyFromCivitaiBaseModel } from '../../../../core/src/families.ts'
import type { CivitaiModelInfo, CivitaiSearchHit, Family } from '../../../../core/src/types.ts'
import { buildFamilyLineage } from '../../lib/family-lineage.ts'
import { Badge } from '../../primitives/badge.tsx'
import { SimpleTooltip } from '../../primitives/tooltip.tsx'
import { FamilyBadge } from '../../components/family-badge.tsx'
import { ModelCard } from '../../components/model-card.tsx'

/** Civitai's own word for a model type ('LyCORIS (LoCon)', 'Embedding', …). */
export function civitaiTypeLabel(type: string): string {
  return civitaiTypeEntries([type])[0]?.label ?? type
}

/** Early Access until a date, or paid-only: a badge, its end date in the tooltip. */
export function AccessBadge({ access, className }: { access: NonNullable<CivitaiModelInfo['access']>; className?: string }) {
  const until = access.endsAt ? new Date(access.endsAt).toLocaleDateString() : undefined
  return (
    <SimpleTooltip label={access.kind === 'early' ? (until ? `Early Access until ${until}` : 'Early Access') : 'Paid access only'}>
      <Badge variant="default" className={className}>
        <Lock />
        {access.kind === 'early' ? 'Early access' : 'Paid'}
      </Badge>
    </SimpleTooltip>
  )
}

/** A Civitai base model as a badge: in its family's color when weightroom knows the family. */
export function BaseModelBadge({ baseModel, families }: { baseModel: string; families: Family[] }) {
  const family = familyFromCivitaiBaseModel(baseModel)
  if (!family) return <Badge variant="outline" className="font-normal">{baseModel}</Badge>
  return <FamilyBadge family={family} label={baseModel} lineage={buildFamilyLineage(family, families)} />
}

export type CivitaiModelCardProps = {
  hit: CivitaiSearchHit
  families: Family[]
  thumbnail?: string
  nsfwThreshold: number
  status?: ModelStatus
  selected?: boolean
  onOpen: () => void
}

/** Image first: the preview, then name, Civitai type and base model, creator, downloads and likes, Early Access. */
export function CivitaiModelCard({ hit, families, thumbnail, nsfwThreshold, status, selected, onOpen }: CivitaiModelCardProps) {
  const baseModel = hit.civitai.baseModels[0] ?? hit.baseModel
  const family = baseModel ? familyFromCivitaiBaseModel(baseModel) : hit.family
  return (
    <ModelCard
      name={hit.name}
      version={hit.civitai.version}
      kind={hit.kind ?? 'other'}
      kindLabel={civitaiTypeLabel(hit.civitai.type)}
      family={family}
      familyLabel={baseModel}
      familyLineage={family ? buildFamilyLineage(family, families) : undefined}
      badges={!family && baseModel ? <Badge variant="outline" className="font-normal">{baseModel}</Badge> : undefined}
      thumbnail={thumbnail}
      nsfw={hit.nsfw}
      nsfwLevel={hit.thumbnail?.nsfwLevel}
      nsfwThreshold={nsfwThreshold}
      stats={hit.stats}
      creator={hit.creator?.name}
      flag={hit.civitai.access && <AccessBadge access={hit.civitai.access} className="shadow-xs" />}
      status={status}
      selected={selected}
      onClick={onOpen}
    />
  )
}
