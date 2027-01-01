import { ChevronDown, ChevronRight, User } from 'lucide-react'
import { type ReactNode, useMemo } from 'react'
import { useSourceModel, useWeightroom } from '../../../../react/mod.ts'
import { sourceModelKey } from '../../../../core/src/references.ts'
import type { Family, FileVariant, KindInfo, Target } from '../../../../core/src/types.ts'
import { buildFamilyLineage } from '../../lib/family-lineage.ts'
import { formatBytes, formatCompactNumber, formatRelativeTime } from '../../lib/format.ts'
import { usePersistentScroll, usePersistentState } from '../../lib/persistent-state.ts'
import { Badge } from '../../primitives/badge.tsx'
import { Button } from '../../primitives/button.tsx'
import { EmptyState } from '../../primitives/empty-state.tsx'
import { ErrorState } from '../../primitives/error-state.tsx'
import { Spinner } from '../../primitives/spinner.tsx'
import { DetailHeader } from '../../components/detail-header.tsx'
import { FamilyBadge } from '../../components/family-badge.tsx'
import { FileTable } from '../../components/file-table.tsx'
import { KindBadge } from '../../components/kind-badge.tsx'
import { ModelCardMarkdown } from '../../components/model-card-markdown.tsx'
import { VariantPicker } from '../huggingface/detail.tsx'
import { BackToResults, FitsPanel, PreflightPanel, useVersionDownload } from '../shared.tsx'
import { ModelScopeFactBadges } from './card.tsx'
import type { ModelScopeFilters } from './filters.tsx'

export type ModelScopeDetailProps = {
  id: string
  families: Family[]
  kinds: KindInfo[]
  targets: Target[]
  sourceSwitch?: ReactNode
  standalone?: boolean
  onBack: () => void
  onOpenLibrary?: () => void
  onFilter: (patch: Partial<ModelScopeFilters>) => void
  className?: string
}

export function ModelScopeDetail({ id, families, kinds, targets, sourceSwitch, standalone, onBack, onOpenLibrary, onFilter, className }: ModelScopeDetailProps) {
  const client = useWeightroom()
  const detail = useSourceModel('modelscope', id)
  const modelKey = sourceModelKey('modelscope', id)
  const version = detail.data?.versions[0]
  const versionKey = version ? `${modelKey}@${version.id}` : ''
  const [chosenFiles, setChosenFiles] = usePersistentState<string[] | undefined>('browse.modelscope.files', undefined, { scope: versionKey })
  const [showAllFiles, setShowAllFiles] = usePersistentState('browse.modelscope.allFiles', false)
  const scrollRef = usePersistentScroll('browse.modelscope.detail', { ready: detail.isSuccess, scope: modelKey })
  const variants = useMemo(() => version?.variants ?? [], [version])
  const recommended = useMemo(() => variants.filter((variant) => variant.recommended).flatMap((variant) => variant.files), [variants])
  const named = variants.find((variant) => variant.role === 'weights' && variant.files.every((file) => (chosenFiles ?? recommended).includes(file)))
  const download = useVersionDownload({
    source: 'modelscope', modelId: id, versionId: version?.id, latest: true, files: chosenFiles,
    title: [id, named?.label].filter(Boolean).join(' · '), onOpenLibrary,
  })
  const picked = chosenFiles ? new Set(chosenFiles) : download.preview.data ? download.selectedFiles : new Set(recommended)
  const classification = download.preview.data?.classification
  const base = { kind: classification?.kind ?? detail.data?.kind ?? null, family: classification?.family ?? detail.data?.family ?? null }
  const weightFiles = useMemo(() => new Set(variants.filter((variant) => variant.role === 'weights').flatMap((variant) => variant.files)), [variants])
  const pickedSize = (version?.files ?? []).filter((file) => picked.has(file.path)).reduce<number | null>((sum, file) => sum === null || file.size === null ? null : sum + file.size, 0)

  const pickWeights = (variant: FileVariant) => setChosenFiles([...new Set([...[...picked].filter((file) => !weightFiles.has(file)), ...variant.files])])
  const toggle = (files: string[], on: boolean) => {
    const next = new Set(picked)
    for (const file of files) on ? next.add(file) : next.delete(file)
    setChosenFiles([...next])
  }

  const data = detail.data
  const ms = data?.modelscope
  return (
    <div ref={scrollRef} className={className}>
      <BackToResults onBack={onBack} browseLabel={standalone ? 'ModelScope' : undefined}>{sourceSwitch}</BackToResults>
      {detail.isPending && <Spinner />}
      {detail.isError && <ErrorState message={detail.error.message} onRetry={() => detail.refetch()} />}
      {data && (
        <div className="flex flex-col gap-4">
          <DetailHeader
            title={data.id}
            href={data.url}
            badges={
              <>
                {base.kind && <KindBadge kind={base.kind} label={kinds.find((kind) => kind.id === base.kind)?.label} />}
                {base.family && <FamilyBadge family={base.family} label={families.find((family) => family.id === base.family)?.label} lineage={buildFamilyLineage(base.family, families)} />}
                {ms && <ModelScopeFactBadges info={ms} max={12} />}
                {ms?.license && <Badge variant="outline" className="font-normal">license {ms.license}</Badge>}
              </>
            }
            facts={
              <>
                {data.creator && (
                  <Button variant="link" size="xs" className="h-auto px-0 text-small" onClick={() => onFilter({ q: data.creator!.name })}>
                    <User className="size-3" />
                    {data.creator.name}
                  </Button>
                )}
                {data.stats?.downloads !== undefined && <span>{formatCompactNumber(data.stats.downloads)} downloads</span>}
                {data.stats?.likes !== undefined && <span>{formatCompactNumber(data.stats.likes)} stars</span>}
                {version?.publishedAt && <span>updated {formatRelativeTime(version.publishedAt)}</span>}
                {ms?.createdAt && <span>created {formatRelativeTime(ms.createdAt)}</span>}
              </>
            }
            action={version && download.action}
          />

          {download.errors}

          <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(19rem,25rem)]">
            <aside className="flex flex-col gap-3 lg:order-2">
              <div className="flex flex-col gap-2 rounded-md border border-border p-2.5">
                <p className="flex items-center justify-between text-small font-medium text-muted-foreground">
                  <span>Download</span>
                  <span className="font-normal">{picked.size} file{picked.size === 1 ? '' : 's'} · {formatBytes(pickedSize)}</span>
                </p>
                {variants.length > 0
                  ? (
                    <VariantPicker
                      variants={variants}
                      picked={picked}
                      files={download.preview.data?.resolution.files ?? version?.files ?? []}
                      installed={download.preview.data?.installed}
                      base={base}
                      targets={targets}
                      onPickWeights={pickWeights}
                      onToggle={(variant, on) => toggle(variant.files, on)}
                    />
                  )
                  : <p className="text-small text-muted-foreground">No weights found in this repo's structure — pick files below.</p>}
                <Button variant="ghost" size="xs" className="justify-start" onClick={() => setShowAllFiles(!showAllFiles)}>
                  {showAllFiles ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
                  All files ({version?.files.length ?? 0})
                </Button>
                {showAllFiles && version && (
                  <FileTable files={version.files} selected={picked} onToggle={(path, on) => toggle([path], on)} />
                )}
                {chosenFiles && (
                  <Button variant="link" size="xs" className="h-auto self-start px-0" onClick={() => setChosenFiles(undefined)}>Back to the default pick</Button>
                )}
              </div>
              {classification && <PreflightPanel classification={classification} families={families} />}
              {download.preview.data && (
                <FitsPanel
                  fits={download.preview.data.fits}
                  labels={new Map(targets.map((target) => [target.id, target.label]))}
                  className="flex flex-col gap-1.5 rounded-md border border-border p-2.5"
                />
              )}
            </aside>
            <section className="min-w-0 rounded-md border border-border p-4 lg:order-1">
              {data.card
                ? (
                  <ModelCardMarkdown
                    markdown={data.card}
                    imageUrl={(src) => client.thumbUrl(new URL(src, `${data.url}/resolve/${version?.id ?? 'master'}/`).toString())}
                  />
                )
                : <EmptyState title="No model card" description="This repo has no README." />}
            </section>
          </div>
        </div>
      )}
    </div>
  )
}
