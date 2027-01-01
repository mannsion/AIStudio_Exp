import type { ReactNode } from 'react'
import type { DiskRow } from '~/lib/disk-use/types'
import { formatBytes } from '~/lib/utils'

/** A size bar: the share of `total` this row is. */
export function Share({ bytes, total }: { bytes: number; total: number }) {
  const share = total > 0 ? Math.min(1, bytes / total) : 0
  return <div className="h-1 w-24 shrink-0 overflow-hidden rounded-full bg-muted"><div className="h-full bg-primary/70" style={{ width: `${Math.max(share > 0 ? 2 : 0, share * 100)}%` }} /></div>
}

/** One line: optional checkbox, label with its plain-words detail, a share bar and the size. */
export function SizeLine({ label, detail, bytes, total, title, lead, trail }: { label: ReactNode; detail?: ReactNode; bytes: number; total: number; title?: string; lead?: ReactNode; trail?: ReactNode }) {
  return <div className="flex items-center gap-3 px-4 py-2">
    {lead}
    <div className="min-w-0 flex-1" title={title}>
      <div className="truncate text-ui text-card-foreground">{label}</div>
      {detail ? <div className="truncate text-small text-muted-foreground">{detail}</div> : null}
    </div>
    {trail}
    <Share bytes={bytes} total={total} />
    <span className="w-20 shrink-0 text-right text-ui tabular-nums text-card-foreground">{formatBytes(bytes)}</span>
  </div>
}

export function RowList({ rows, total, empty }: { rows: DiskRow[]; total: number; empty?: string }) {
  if (!rows.length) return empty ? <p className="px-4 py-3 text-small text-muted-foreground">{empty}</p> : null
  return <>{rows.map((row) => <SizeLine key={row.key} label={row.label} detail={row.detail} title={row.path} bytes={row.bytes} total={total} />)}</>
}
