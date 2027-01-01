import { Check, Copy, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import type { ViewStatus } from '../../../server/src/contract.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { Button } from '../primitives/button.tsx'
import { IconButton } from '../primitives/icon-button.tsx'

function CopySnippet({ snippet }: { snippet: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <div className="relative">
      <pre className="overflow-x-auto rounded-md bg-muted p-2.5 pr-10 font-mono text-small whitespace-pre">{snippet}</pre>
      <IconButton
        label={copied ? 'Copied' : 'Copy'}
        icon={copied ? <Check /> : <Copy />}
        size="sm"
        className="absolute top-1.5 right-1.5"
        onClick={() => navigator.clipboard?.writeText(snippet).then(() => {
          setCopied(true)
          setTimeout(() => setCopied(false), 1200)
        })}
      />
    </div>
  )
}

export type ViewsPanelProps = {
  views: ViewStatus[]
  onSync: () => void
  syncing?: boolean
  className?: string
}

export function ViewsPanel({ views, onSync, syncing, className }: ViewsPanelProps) {
  return (
    <div className={cn('flex flex-col gap-3', className)}>
      <div className="flex items-center justify-between">
        <h3 className="text-ui font-medium">Consumer views</h3>
        <Button variant="outline" size="sm" onClick={onSync} disabled={syncing}>
          <RefreshCw className={cn('size-3.5', syncing && 'animate-spin')} />
          {syncing ? 'Syncing…' : 'Sync views'}
        </Button>
      </div>
      {views.map((view) => (
        <div key={view.view} className="flex flex-col gap-2 rounded-md border border-border p-3">
          <div className="flex flex-wrap items-center gap-2">
            <Badge>{view.view}</Badge>
            <span className="truncate font-mono text-small text-muted-foreground" title={view.path}>{view.path}</span>
            <Badge variant="outline">{view.mode}</Badge>
            <span className="ml-auto text-small text-muted-foreground">{view.entries} entries</span>
          </div>
          {view.comfyExtraModelPaths && <CopySnippet snippet={view.comfyExtraModelPaths} />}
        </div>
      ))}
    </div>
  )
}
