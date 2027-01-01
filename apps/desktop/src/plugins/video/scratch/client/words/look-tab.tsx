import { useQuery } from '@tanstack/react-query'
import { memo } from 'react'
import { LoadingLine } from '~/components/ui/empty-state'
import { cn } from '~/lib/utils'
import { scratchVideoOptionsQuery } from '../api'
import { R } from '../rows/targets'
import { Line, RawNote } from './controls'
import { useWords, useWordsApi } from './words-context'
import { WordsText } from './words-text'

/** H3 takes at most this many style embeddings in one clip (the words' bounds, contracts/validation.ts). */
const EMBEDDINGS_MAX = 8
const embeddingName = (name: string) => name.replace(/^minimaxh3_/, '').replaceAll('_', ' ')

/** Look: how the clip looks (the style leads the prompt; an empty one reads the nearest row above's), and H3's built-in style embeddings, on or off. */
export const LookTab = memo(function LookTab({ rowId }: { rowId: string }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const options = useQuery(scratchVideoOptionsQuery())
  const raw = words.raw !== null
  const all = [...new Set([...options.data?.embeddings ?? [], ...words.embeddings])]
  const toggle = (name: string) => {
    const on = words.embeddings.includes(name)
    update({ embeddings: on ? words.embeddings.filter((item) => item !== name) : [...words.embeddings, name] })
    flush()
  }
  return <div className="space-y-3 p-3">
    <RawNote />
    <section className="space-y-0.5">
      <h3 className="px-1 text-small font-semibold">Style</h3>
      <p className="px-1 text-[11px] text-muted-foreground">One or two sentences of the look, said first in the prompt. Empty takes the nearest row above's, so one style holds the string.</p>
      <WordsText large scratch={R.field(rowId, 'style')} label="Style" value={words.style} onChange={(style) => update({ style })} disabled={raw} lines={4}
        placeholder="Cinematic, live-action, 35 mm film grain, dusk blue-grey light" />
    </section>
    <Line scratch={R.field(rowId, 'embeddings')} className="flex-wrap items-center gap-0.5">
      <span className="w-16 shrink-0 text-[10px] leading-5 text-muted-foreground" title="Style embeddings shipped with H3, added to the prompt">Embeddings</span>
      {all.length
        ? all.map((name) => {
          const on = words.embeddings.includes(name)
          return <button key={name} type="button" aria-pressed={on} title={on ? `${name}: on` : name} disabled={raw || (!on && words.embeddings.length >= EMBEDDINGS_MAX)} onClick={() => toggle(name)}
            className={cn('h-5 shrink-0 rounded-sm px-1.5 text-[11px] outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-40', on ? 'bg-primary/15 text-primary hover:bg-primary/25' : 'text-muted-foreground hover:bg-muted hover:text-foreground')}>{embeddingName(name)}</button>
        })
        : options.isPending ? <LoadingLine what="LoRAs" className="text-[11px] leading-5" /> : <span className="text-[11px] leading-5 text-muted-foreground/70">None installed</span>}
    </Line>
  </div>
})
