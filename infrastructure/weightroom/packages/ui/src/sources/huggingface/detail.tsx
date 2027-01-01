import { ChevronDown, ChevronRight, GitBranch, User } from 'lucide-react'
import { type ReactNode, useMemo } from 'react'
import { useSourceModel, useWeightroom } from '../../../../react/mod.ts'
import { sourceModelKey } from '../../../../core/src/references.ts'
import { installedForFiles } from '../../../../core/src/status.ts'
import { HF_RELATIONS } from '../../../../core/src/search.ts'
import type { Family, FileVariant, Fit, KindInfo, RemoteFile, Target } from '../../../../core/src/types.ts'
import { buildFamilyLineage } from '../../lib/family-lineage.ts'
import { formatBytes, formatCompactNumber, formatRelativeTime } from '../../lib/format.ts'
import { usePersistentScroll, usePersistentState } from '../../lib/persistent-state.ts'
import { cn } from '../../lib/utils.ts'
import { variantFits } from '../../lib/variant-fit.ts'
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
import { TargetFit } from '../../components/target-fit.tsx'
import { BackToResults, FitsPanel, PreflightPanel, useVersionDownload } from '../shared.tsx'
import { HfFactBadges } from './card.tsx'
import type { HfFilters } from './filters.tsx'

const LAYOUT_NOTE: Record<FileVariant['layout'], (variant: FileVariant) => string | undefined> = {
  single: () => undefined,
  split: (variant) => `${variant.files.length} parts`,
  sharded: (variant) => `${variant.files.length} files`,
  diffusers: (variant) => `${variant.files.length} files`,
  folder: (variant) => `${variant.files.length} files (folder)`,
}

function VariantRow({ variant, picked, installed, fits, targetLabels, multiple, onPick }: {
  variant: FileVariant
  picked: boolean
  installed: boolean
  fits: Fit[]
  targetLabels: Map<string, string>
  /** a checkbox (projectors go with any model) rather than a choice */
  multiple: boolean
  onPick: () => void
}) {
  const usable = fits.filter((fit) => fit.level !== 'incompatible')
  return (
    <button
      type="button"
      role={multiple ? 'checkbox' : 'radio'}
      aria-checked={picked}
      onClick={onPick}
      className={cn(
        'flex w-full flex-col gap-1 rounded-md border px-2.5 py-1.5 text-left transition-colors',
        picked ? 'border-ring bg-accent/60' : 'border-transparent hover:bg-accent/40',
      )}
    >
      <span className="flex w-full items-center gap-2">
        <span className={cn('flex size-3.5 shrink-0 items-center justify-center border border-input', multiple ? 'rounded-sm' : 'rounded-full', picked && 'border-primary')}>
          {picked && <span className={cn('size-2 bg-primary', multiple ? 'rounded-[1px]' : 'rounded-full')} />}
        </span>
        <span className="min-w-0 flex-1 truncate font-mono text-small" title={variant.files.join('\n')}>{variant.label}</span>
        {variant.recommended && !multiple && <Badge variant="muted" className="font-normal">default</Badge>}
        {installed && <Badge variant="default" className="font-normal">Installed</Badge>}
        <span className="shrink-0 text-small text-muted-foreground">{formatBytes(variant.size)}</span>
      </span>
      {(LAYOUT_NOTE[variant.layout](variant) || (variant.quantization && variant.quantization !== variant.label) || usable.length > 0) && (
        <span className="flex flex-wrap items-center gap-x-3 gap-y-0.5 pl-5.5 text-small text-muted-foreground">
          {LAYOUT_NOTE[variant.layout](variant) && <span>{LAYOUT_NOTE[variant.layout](variant)}</span>}
          {variant.quantization && variant.quantization !== variant.label && <span className="font-mono">{variant.quantization}</span>}
          {usable.map((fit) => <TargetFit key={fit.target} fit={fit} targetLabel={targetLabels.get(fit.target)} className="text-small" />)}
        </span>
      )}
    </button>
  )
}

/** The variants a repo offers, grouped (a model's quants, a folder's files), with what each fits and whether it is already here. */
export function VariantPicker({ variants, picked, files, installed, base, targets, onPickWeights, onToggle }: {
  variants: FileVariant[]
  picked: Set<string>
  files: RemoteFile[]
  installed: Record<string, string> | undefined
  base: { kind: KindInfo['id'] | null; family: string | null }
  targets: Target[]
  onPickWeights: (variant: FileVariant) => void
  onToggle: (variant: FileVariant, on: boolean) => void
}) {
  const targetLabels = useMemo(() => new Map(targets.map((target) => [target.id, target.label])), [targets])
  const isPicked = (variant: FileVariant) => variant.files.length > 0 && variant.files.every((file) => picked.has(file))
  const isInstalled = (variant: FileVariant) => Boolean(installed && installedForFiles(files, variant.files, installed)?.length)
  const groups = [...new Set(variants.map((variant) => variant.group))]
  return (
    <div className="flex flex-col gap-3">
      {groups.map((group) => {
        const members = variants.filter((variant) => variant.group === group)
        const multiple = members[0].role === 'projector'
        return (
          <div key={group} className="flex flex-col gap-0.5">
            <p className="flex items-center justify-between px-1 text-small font-medium text-muted-foreground">
              <span className="truncate" title={group}>{group}</span>
              {members.length > 1 && <span className="font-normal">{members.length}</span>}
            </p>
            {members.map((variant) => (
              <VariantRow
                key={variant.id}
                variant={variant}
                picked={isPicked(variant)}
                installed={isInstalled(variant)}
                fits={variantFits(variant, base, targets)}
                targetLabels={targetLabels}
                multiple={multiple}
                onPick={() => multiple ? onToggle(variant, !isPicked(variant)) : onPickWeights(variant)}
              />
            ))}
          </div>
        )
      })}
    </div>
  )
}

export type HfDetailProps = {
  id: string
  families: Family[]
  kinds: KindInfo[]
  targets: Target[]
  /** the source switch, beside "Back to results" */
  sourceSwitch?: ReactNode
  /** opened in a tab of its own: Browse instead of Back to results */
  standalone?: boolean
  onBack: () => void
  /** open another repo (a base model) */
  onOpen: (id: string) => void
  onOpenLibrary?: () => void
  /** search the Hub for repos related to this one instead (its quantizations, its author's) */
  onFilter: (patch: Partial<HfFilters>) => void
  className?: string
}

/**
 * One Hub repo: the model card front and centre; beside it what to download — its variants
 * (GGUF quants with all their parts, sharded and single files, diffusers pipelines) with what each
 * fits, the projector, every other file folded away — then the header preflight and target fit
 * of the files picked, and the state-aware download action. The files picked and whether all
 * files are shown are remembered per repo revision.
 */
export function HfDetail({ id, families, kinds, targets, sourceSwitch, standalone, onBack, onOpen, onOpenLibrary, onFilter, className }: HfDetailProps) {
  const client = useWeightroom()
  const detail = useSourceModel('hf', id)
  const modelKey = sourceModelKey('hf', id)
  const version = detail.data?.versions[0]
  const versionKey = version ? `${modelKey}@${version.id}` : ''
  const [chosenFiles, setChosenFiles] = usePersistentState<string[] | undefined>('browse.hf.files', undefined, { scope: versionKey })
  const [showAllFiles, setShowAllFiles] = usePersistentState('browse.hf.allFiles', false)
  const scrollRef = usePersistentScroll('browse.hf.detail', { ready: detail.isSuccess, scope: modelKey })
  const variants = useMemo(() => version?.variants ?? [], [version])
  const recommended = useMemo(() => variants.filter((variant) => variant.recommended).flatMap((variant) => variant.files), [variants])
  const named = variants.find((variant) => variant.role === 'weights' && variant.files.every((file) => (chosenFiles ?? recommended).includes(file)))
  const download = useVersionDownload({
    source: 'hf', modelId: id, versionId: version?.id, latest: true, files: chosenFiles,
    title: [id, named?.label].filter(Boolean).join(' · '), onOpenLibrary,
  })
  // what will be fetched: the files picked, else the source's default (the recommended variants until it is known)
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
  const hf = data?.hf
  return (
    <div ref={scrollRef} className={className}>
      <BackToResults onBack={onBack} browseLabel={standalone ? 'Hugging Face' : undefined}>{sourceSwitch}</BackToResults>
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
                {hf && <HfFactBadges info={hf} max={12} />}
                {hf?.license && <Badge variant="outline" className="font-normal">license {hf.license}</Badge>}
              </>
            }
            facts={
              <>
                {data.creator && (
                  <Button variant="link" size="xs" className="h-auto px-0 text-small" onClick={() => onFilter({ author: data.creator!.name })}>
                    <User className="size-3" />
                    {data.creator.name}
                  </Button>
                )}
                {data.stats?.downloads !== undefined && <span>{formatCompactNumber(data.stats.downloads)} downloads</span>}
                {data.stats?.likes !== undefined && <span>{formatCompactNumber(data.stats.likes)} likes</span>}
                {hf?.trending ? <span>trending {formatCompactNumber(hf.trending)}</span> : null}
                {version?.publishedAt && <span>updated {formatRelativeTime(version.publishedAt)}</span>}
                {hf?.createdAt && <span>created {formatRelativeTime(hf.createdAt)}</span>}
              </>
            }
            action={version && download.action}
          />

          <div className="flex flex-wrap items-center gap-1.5 text-small">
            {hf?.baseModels.map((item) => (
              <Button key={item.repo} variant="outline" size="xs" className="font-normal" onClick={() => onOpen(item.repo)}>
                <GitBranch className="size-3" />
                {HF_RELATIONS.find((relation) => relation.id === item.relation)?.label ?? 'Based on'}
                {item.relation ? ' of ' : ' '}
                <span className="font-mono">{item.repo}</span>
              </Button>
            ))}
            <span className="text-muted-foreground">Find</span>
            {HF_RELATIONS.map((relation) => (
              <Button
                key={relation.id}
                variant="ghost"
                size="xs"
                // a fresh search for exactly these: the other filters would only hide some of them
                onClick={() => onFilter({ q: '', author: '', task: undefined, library: undefined, parameters: undefined, license: undefined, baseModel: data.id, relation: relation.id })}
              >
                {relation.plural}
              </Button>
            ))}
            <span className="text-muted-foreground">of this model</span>
          </div>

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
                    // relative paths are files of the repo at this revision; every image goes through the server's cache
                    imageUrl={(src) => client.thumbUrl(new URL(src, `${data.url}/resolve/${version?.id ?? 'main'}/`).toString())}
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
