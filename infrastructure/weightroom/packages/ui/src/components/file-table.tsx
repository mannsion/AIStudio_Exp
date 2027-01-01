import { formatBytes } from '../lib/format.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'

export type FileTableRow = {
  path: string
  name: string
  size: number | null
  format: string
  precision?: string | null
  /** Civitai 'pruned' | 'full', or any other source tag worth a column note */
  sizeTag?: string
  pickleScan?: string
  virusScan?: string
}

export type FileTableProps = {
  files: FileTableRow[]
  /** omit to render a plain (read-only) table, e.g. an installed record's files */
  selected?: Set<string>
  onToggle?: (path: string, nextSelected: boolean) => void
  className?: string
}

function ScanBadge({ label, value }: { label: string; value?: string }) {
  if (!value) return null
  const ok = /success|clean/i.test(value)
  const bad = /danger|error|virus|infected/i.test(value)
  return (
    <Badge variant={bad ? 'destructive' : ok ? 'muted' : 'outline'} className="font-normal">
      {label}: {value}
    </Badge>
  )
}

export function FileTable({ files, selected, onToggle, className }: FileTableProps) {
  const selectable = Boolean(onToggle)
  return (
    <div className={cn('overflow-hidden rounded-md border border-border', className)}>
      <table className="w-full text-ui">
        <thead className="bg-muted/60 text-small text-muted-foreground">
          <tr>
            {selectable && <th className="w-8 px-2 py-1.5" />}
            <th className="px-2.5 py-1.5 text-left font-medium">File</th>
            <th className="px-2.5 py-1.5 text-left font-medium">Format</th>
            <th className="px-2.5 py-1.5 text-left font-medium">Precision</th>
            <th className="px-2.5 py-1.5 text-right font-medium">Size</th>
            <th className="px-2.5 py-1.5 text-left font-medium">Scan</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {files.map((file) => (
            <tr key={file.path}>
              {selectable && (
                <td className="px-2 py-1.5">
                  <input
                    type="checkbox"
                    checked={selected?.has(file.path) ?? false}
                    onChange={(event) => onToggle?.(file.path, event.target.checked)}
                    className="size-3.5 accent-primary"
                  />
                </td>
              )}
              <td className="max-w-80 truncate px-2.5 py-1.5 font-mono text-small" title={file.path}>
                {file.name}
                {file.sizeTag && <span className="ml-1.5 text-muted-foreground">({file.sizeTag})</span>}
              </td>
              <td className="px-2.5 py-1.5 text-muted-foreground">{file.format}</td>
              <td className="px-2.5 py-1.5 text-muted-foreground">{file.precision ?? '—'}</td>
              <td className="px-2.5 py-1.5 text-right text-muted-foreground">{formatBytes(file.size)}</td>
              <td className="px-2.5 py-1.5">
                <div className="flex flex-wrap gap-1">
                  <ScanBadge label="pickle" value={file.pickleScan} />
                  <ScanBadge label="virus" value={file.virusScan} />
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
