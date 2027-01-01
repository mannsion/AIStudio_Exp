import { ChevronDown, ChevronRight } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import type { StorageBucket } from '../../../core/src/storage.ts'
import { formatBytes } from '../lib/format.ts'
import { type ChipCounts, folderValue, KIND_CHIPS, kindChip, QUESTIONS, type QuestionId, questionInfo, SOURCE_CHIPS, sourceChip, type StorageContext, type StorageFilters, tallyOf } from '../lib/storage-groups.ts'
import type { StorageRecord } from '../../../core/src/storage.ts'
import { groupBuckets, NO_FAMILY } from '../lib/storage.ts'
import { cn } from '../lib/utils.ts'

export type StorageFilterChipsProps = {
  records: readonly StorageRecord[]
  counts: ChipCounts
  context: Pick<StorageContext, 'now' | 'usageSince'>
  filters: StorageFilters
  /** the family buckets, biggest first decides which families show before "more" */
  families: readonly StorageBucket[]
  onChange: (patch: Partial<StorageFilters>) => void
  className?: string
}

function Chip({ label, count, bytes, active, onClick, title, disabled }: { label: string; count: number; bytes: number; active: boolean; onClick: () => void; title?: string; disabled?: boolean }) {
  return (
    <button type="button" onClick={onClick} aria-pressed={active} title={title} disabled={disabled}
      className={cn(
        'inline-flex items-baseline gap-1.5 rounded-full border px-2.5 py-0.5 text-small transition-colors',
        active ? 'border-primary bg-primary text-primary-foreground' : 'border-border bg-card hover:bg-accent/60',
        !active && count === 0 && 'opacity-45',
        disabled && 'cursor-not-allowed opacity-45 hover:bg-card',
      )}>
      <span className="font-medium">{label}</span>
      {disabled ? <span className="text-muted-foreground">not yet</span> : <span className={cn('tabular-nums', active ? 'text-primary-foreground/80' : 'text-muted-foreground')}>{count} · {formatBytes(bytes)}</span>}
    </button>
  )
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-start gap-2">
      <span className="w-16 shrink-0 pt-0.5 text-small text-muted-foreground">{label}</span>
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">{children}</div>
    </div>
  )
}

const toggle = <T extends string>(list: readonly T[], value: T): T[] => list.includes(value) ? list.filter((item) => item !== value) : [...list, value]

/**
 * One click filters, and they combine: each chip says how many models and how many bytes the list would hold with it
 * on, given everything else that is chosen. The kinds, families and sources replace the old bars.
 */
export function StorageFilterChips({ records, counts, context, filters, families, onChange, className }: StorageFilterChipsProps) {
  const [moreFamilies, setMoreFamilies] = useState(false)
  const present = {
    kinds: new Set(records.map(kindChip)),
    sources: new Set(records.map(sourceChip)),
    folders: new Map<string, number>(),
  }
  for (const record of records) if (kindChip(record) === 'other') present.folders.set(folderValue(record), (present.folders.get(folderValue(record)) ?? 0) + record.bytes)
  const folders = [...present.folders.entries()].sort((a, b) => b[1] - a[1]).map(([value]) => value)
  const familyGroups = groupBuckets(families, 8, filters.families.map((value) => value === NO_FAMILY ? null : value))
  const familyChip = (bucket: StorageBucket) => {
    const value = bucket.id ?? NO_FAMILY
    const tally = tallyOf(counts.families, value)
    return <Chip key={value} label={bucket.label} count={tally.count} bytes={tally.bytes} active={filters.families.includes(value)} onClick={() => onChange({ families: toggle(filters.families, value) })} />
  }
  const otherOn = filters.kinds.includes('other')
  return (
    <div className={cn('flex flex-col gap-1.5 rounded-lg border border-border bg-card p-3', className)}>
      <Row label="Kind">
        {KIND_CHIPS.filter((chip) => present.kinds.has(chip.id) || filters.kinds.includes(chip.id)).map((chip) => {
          const tally = tallyOf(counts.kinds, chip.id)
          return (
            <Chip key={chip.id} label={chip.label} count={tally.count} bytes={tally.bytes} active={filters.kinds.includes(chip.id)}
              onClick={() => onChange({ kinds: toggle(filters.kinds, chip.id), ...(chip.id === 'other' && otherOn ? { folders: [] } : {}) })}
              title={chip.id === 'other' ? 'Everything that is not one of the kinds listed. Choose it to split it by ComfyUI folder.' : chip.id === 'control' ? 'ControlNets, model patches, IP-Adapters, style models, GLIGEN and PhotoMaker.' : undefined} />
          )
        })}
      </Row>
      {otherOn && folders.length > 0 && (
        <Row label="Folder">
          {folders.map((folder) => {
            const tally = tallyOf(counts.folders, folder)
            return <Chip key={folder} label={folder} count={tally.count} bytes={tally.bytes} active={filters.folders.includes(folder)} onClick={() => onChange({ folders: toggle(filters.folders, folder) })} title="The ComfyUI folder these models sit in." />
          })}
        </Row>
      )}
      <Row label="Family">
        {familyGroups.shown.map(familyChip)}
        {familyGroups.rest.length > 0 && (
          <>
            {moreFamilies && familyGroups.rest.map(familyChip)}
            <button type="button" onClick={() => setMoreFamilies(!moreFamilies)} aria-expanded={moreFamilies} className="inline-flex items-center gap-0.5 rounded px-1 text-small text-muted-foreground hover:text-foreground">
              {moreFamilies ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}{moreFamilies ? 'Fewer families' : `${familyGroups.rest.length} more families`}
            </button>
          </>
        )}
      </Row>
      <Row label="Source">
        {SOURCE_CHIPS.filter((chip) => present.sources.has(chip.id) || filters.sources.includes(chip.id)).map((chip) => {
          const tally = tallyOf(counts.sources, chip.id)
          return <Chip key={chip.id} label={chip.label} count={tally.count} bytes={tally.bytes} active={filters.sources.includes(chip.id)} onClick={() => onChange({ sources: toggle(filters.sources, chip.id) })} />
        })}
      </Row>
      <Row label="Questions">
        {QUESTIONS.map((item) => {
          const tally = tallyOf(counts.questions, item.id)
          const info = questionInfo(item, context)
          return <Chip key={item.id} label={info.label} count={tally.count} bytes={tally.bytes} active={filters.questions.includes(item.id)} title={info.hint} disabled={!info.available && !filters.questions.includes(item.id)} onClick={() => onChange({ questions: toggle<QuestionId>(filters.questions, item.id) })} />
        })}
      </Row>
      <p className="pl-[4.5rem] text-small text-muted-foreground">
        {context.usageSince === null ? 'Weightroom has not recorded which models AIStudio asked for. ' : `Weightroom has recorded which models AIStudio asked for or ran since ${new Date(context.usageSince).toISOString().slice(0, 10)}; before that nothing is known. `}Counts are models and their own files, with every other chosen filter applied.
      </p>
    </div>
  )
}
