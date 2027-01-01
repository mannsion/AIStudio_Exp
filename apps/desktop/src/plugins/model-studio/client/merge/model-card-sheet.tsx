import * as Dialog from '@radix-ui/react-dialog'
import { useQuery } from '@tanstack/react-query'
import { Check, Copy, GitMerge, X } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Tip } from '~/components/ui/tooltip'
import { errorMessage, plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { MergeSource } from '~/plugins/model-studio/contracts/merge'
import { mergeModelCardQuery } from './api'
import { ModelPreview, sourceChips } from './ingredients'
import { formatBytes, Skeleton, SourceBadge } from './theme'

/** Puts text on the clipboard; the check shows for a moment. */
function CopyButton({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false)
  return <Tip label={done ? 'Copied' : label}>
    <Button variant="ghost" size="icon-sm" aria-label={label} onClick={() => {
      void navigator.clipboard.writeText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1200) }).catch(() => undefined)
    }}>{done ? <Check className="size-3.5 text-emerald-500" /> : <Copy className="size-3.5" />}</Button>
  </Tip>
}

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return <section className="space-y-1.5">
    <div className="flex items-baseline gap-2"><h3 className="font-serif text-ui font-semibold">{title}</h3>{hint ? <span className="text-small text-muted-foreground">{hint}</span> : null}</div>
    {children}
  </section>
}

/**
 * A model's page from the library, in a side sheet: what the author wrote, the trigger words (one click copies), the example
 * prompts with their settings, and what the file's own metadata says it was merged from.
 */
export function ModelCardSheet({ source, onClose }: { source: MergeSource | null; onClose: () => void }) {
  const card = useQuery({ ...mergeModelCardQuery(source?.record ?? ''), enabled: Boolean(source) })
  const data = card.data
  const merged = data?.mergeInfo ?? null
  return <Dialog.Root open={source !== null} onOpenChange={(open) => { if (!open) onClose() }}>
    <Dialog.Portal>
      <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 data-[state=open]:animate-in data-[state=open]:fade-in-0" />
      <Dialog.Content aria-describedby={undefined} data-merge="model-card"
        className={cn('fixed inset-y-0 right-0 z-50 flex w-[min(32rem,100vw)] flex-col border-l border-border bg-background shadow-2xl outline-none',
          'data-[state=open]:animate-in data-[state=open]:slide-in-from-right data-[state=closed]:animate-out data-[state=closed]:slide-out-to-right duration-200')}>
        <header className="flex shrink-0 items-start gap-3 border-b border-border p-3">
          {source ? <div className="relative size-16 shrink-0 overflow-hidden rounded-lg bg-muted ring-1 ring-border/60">
            <ModelPreview source={source} className="size-full" />
            <SourceBadge id={source.id} size="sm" className="absolute top-1 left-1 shadow-sm" />
          </div> : null}
          <div className="min-w-0 flex-1 space-y-1">
            <Dialog.Title className="truncate font-serif text-ui font-semibold">{data?.title || source?.name}{source?.version ? <span className="font-sans font-normal text-muted-foreground"> · {source.version}</span> : null}</Dialog.Title>
            {source ? <p className="text-small text-muted-foreground tabular-nums">{source.family ?? 'unknown family'}{data?.baseModel ? ` · base ${data.baseModel}` : ''} · {formatBytes(source.size)}</p> : null}
            {source ? <div className="flex flex-wrap items-center gap-1">{sourceChips(source)}</div> : null}
          </div>
          <Dialog.Close asChild><Button variant="ghost" size="icon-sm" aria-label="Close"><X className="size-4" /></Button></Dialog.Close>
        </header>
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-3">
          {card.isPending ? <div className="space-y-2" aria-busy><Skeleton className="h-4 w-1/3" /><Skeleton className="h-3 w-full" /><Skeleton className="h-3 w-5/6" /><Skeleton className="h-3 w-2/3" /><Skeleton className="mt-4 h-4 w-1/4" /><Skeleton className="h-16 w-full" /></div>
            : card.error ? <ErrorLine variant="inline" message={errorMessage(card.error)} onRetry={() => void card.refetch()} />
              : data
                ? <>
                  {merged || source?.mergedFrom
                    ? <Section title="How it was made" hint="from the file's own metadata">
                      <div className="flex items-start gap-2 rounded-lg border border-primary/30 bg-primary/5 p-2.5 text-small">
                        <GitMerge className="mt-0.5 size-3.5 shrink-0 text-primary" />
                        <p className="min-w-0 whitespace-pre-wrap break-words">{merged ?? `Merged from ${source?.mergedFrom?.join(', ')}.`}</p>
                      </div>
                    </Section>
                    : null}
                  {data.triggerWords.length
                    ? <Section title="Trigger words" hint="click to copy">
                      <div className="flex flex-wrap gap-1.5">
                        {data.triggerWords.map((word) => <button key={word} type="button" onClick={() => void navigator.clipboard.writeText(word).catch(() => undefined)}
                          className="rounded-md border border-border bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] outline-none hover:border-primary/60 focus-visible:ring-2 focus-visible:ring-ring/50">{word}</button>)}
                      </div>
                    </Section>
                    : null}
                  {data.text
                    ? <Section title="About this model">
                      <p className="max-h-72 overflow-y-auto text-small leading-relaxed whitespace-pre-wrap break-words text-foreground/90">{data.text}</p>
                    </Section>
                    : <p className="text-small text-muted-foreground">The library has no description for this model.</p>}
                  {data.examples.length
                    ? <Section title="Example prompts" hint={plural(data.examples.length, 'example')}>
                      <ul className="space-y-2">
                        {data.examples.map((example, index) => <li key={index} className="rounded-lg border border-border bg-card/50 p-2">
                          <div className="flex items-start gap-1">
                            <p className="min-w-0 flex-1 font-mono text-[11px] leading-snug break-words whitespace-pre-wrap">{example.prompt}</p>
                            <CopyButton text={example.prompt} label="Copy the prompt" />
                          </div>
                          {example.settings ? <p className="mt-1 text-[10px] text-muted-foreground">{example.settings}</p> : null}
                        </li>)}
                      </ul>
                    </Section>
                    : null}
                </>
                : null}
          {source && source.triggerWords.length && !data?.triggerWords.length ? <Badge title="From the experiment's record of the file">{source.triggerWords.join(', ')}</Badge> : null}
        </div>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>
}
