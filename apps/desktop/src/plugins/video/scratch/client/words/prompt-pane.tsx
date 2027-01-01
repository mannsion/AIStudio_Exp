import { Check, CircleAlert, Copy, PencilLine, TriangleAlert, Undo2 } from 'lucide-react'
import { Fragment, memo, useMemo, useState } from 'react'
import { plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import { h3SpeechBudget, h3SpokenWords, h3Warnings } from '~/lib/video/h3'
import { renderH3Prompt } from '~/lib/video/h3-prompt'
import { rowSpeakers, rowStyle } from '../../domain/rows'
import { R } from '../rows/targets'
import { rowOf, useRowPlan, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { errorMessage } from '~/lib/format'
import { useWords, useWordsApi } from './words-context'

const TOKENS = /(\[Shot \d+\]|<d>[\s\S]*?<\/d>|\(S\d+\)|<(?:Picture|Video|Audio|Subject) \d+>|\b(?:integrated_multimodal_description|overall_soundscape|non_diegetic_music|subject_definitions|summary|retention_analysis|detailed_description):)/g

/** The prompt with its structure picked out: section names, shot headers, speakers, dialogue and the reference labels. */
function Highlighted({ text }: { text: string }) {
  const pieces = text.split(TOKENS)
  return <>{pieces.map((piece, at) => {
    if (at % 2 === 0) return <Fragment key={at}>{piece}</Fragment>
    const tone = piece.startsWith('[Shot') ? 'font-semibold text-orange-600 dark:text-orange-400'
      : piece.startsWith('<d>') ? 'text-violet-700 dark:text-violet-300'
        : piece.startsWith('(S') ? 'font-semibold text-sky-600 dark:text-sky-400'
          : piece.startsWith('<') ? 'rounded-sm bg-primary/15 px-0.5 text-primary'
            : 'font-semibold text-emerald-700 dark:text-emerald-400'
    return <span key={at} className={tone}>{piece}</span>
  })}</>
}

const ACTION = 'inline-flex h-6 items-center gap-1 rounded-sm px-1.5 text-small text-muted-foreground outline-none hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-40'

/**
 * The exact prompt H3 gets for this row, beside its Details: the row's clip as the server plans it with the words as typed, its
 * length in words, the lines against what the row holds, what keeps it from rendering and what may make it come out worse, Copy,
 * and "Write it myself", which makes it the user's own text, edited in place and sent as it stands until "Back to the fields".
 */
export const PromptPane = memo(function PromptPane({ rowId, later }: { rowId: string; later: boolean }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const plan = useRowPlan(rowId)
  const row = useScratchSelect((data) => rowOf(data, rowId))
  const stored = row?.words
  const cast = useScratchSelect((data) => data.session.cast)
  // the style a row with none of its own reads: the nearest row above's
  const inherited = useScratchSelect((data) => {
    const found = rowOf(data, rowId)
    return found ? rowStyle(data.session, { ...found, words: { ...found.words, style: '' } }) : ''
  })
  const { notify } = useScratchActions()
  // the words as typed, as the server's row draft sends them: the cast's voices and the inherited style
  const sent = useMemo(() => row ? { ...words, style: words.style.trim() ? words.style : inherited, speakers: rowSpeakers({ cast }, { ...row, words }) } : words, [row, words, cast, inherited])
  const [copied, setCopied] = useState(false)
  const raw = words.raw !== null
  const rendered = useMemo(() => {
    if (!plan) return { text: '', error: null as string | null }
    try { return { text: renderH3Prompt(plan.clip, sent), error: null as string | null } } catch (cause) { return { text: '', error: errorMessage(cause) } }
  }, [plan, sent])
  // the warnings of the words as typed, then the plan's others (a checkpoint's); the problems as the server would refuse the row
  const warnings = useMemo(() => {
    if (!plan) return []
    const saved = stored ? h3Warnings(plan.clip, stored) : []
    return [...new Set([...h3Warnings(plan.clip, words), ...plan.warnings.filter((text) => !saved.includes(text))])]
  }, [plan, words, stored])
  const problems = plan?.problems ?? []
  const text = raw ? words.raw ?? '' : rendered.text
  const count = text.trim() ? text.trim().split(/\s+/).length : 0
  const spoken = h3SpokenWords(words)
  const budget = h3SpeechBudget(plan?.clip.seconds ?? 5, later)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
      notify('Prompt copied')
    } catch { /* the clipboard may be blocked */ }
  }
  return <section data-scratch={R.sent(rowId)} aria-label="What MiniMax H3 gets" className="flex min-h-0 flex-col border-l border-border bg-muted/20">
    <div className="flex h-9 shrink-0 items-center gap-1 border-b border-border/70 px-2">
      <h3 className="text-small font-semibold">What H3 gets</h3>
      <span className="px-1 text-[11px] text-muted-foreground tabular-nums">{plural(count, 'word')}</span>
      {spoken
        ? <span className={cn('px-1 text-[11px] tabular-nums', spoken > budget ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground')} title="The lines' words against what the row holds">speech {spoken}/{budget}</span>
        : null}
      {raw ? <span className="rounded-sm bg-amber-500/15 px-1 text-[10px] leading-4 font-medium text-amber-700 dark:text-amber-300">written by hand</span> : null}
      <span className="flex-1" />
      <button type="button" data-bit-free onClick={() => void copy()} disabled={!text} title="Copy the prompt" className={ACTION}>{copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}Copy</button>
      {raw
        ? <button type="button" onClick={() => { update({ raw: null }); flush() }} title="Write the prompt from the fields again" className={ACTION}><Undo2 className="size-3.5" />Back to the fields</button>
        : <button type="button" disabled={!rendered.text} onClick={() => { update({ raw: rendered.text }); flush() }} title="Edit the prompt itself: it is sent as it stands, and the fields are not used until you go back" className={ACTION}><PencilLine className="size-3.5" />Write it myself</button>}
    </div>
    {problems.length || warnings.length
      ? <ul className="shrink-0 space-y-0.5 border-b border-border/70 px-2 py-1.5 text-small">
        {problems.map((item) => <li key={item} className="flex items-start gap-1.5 text-destructive"><CircleAlert className="mt-0.5 size-3.5 shrink-0" />{item}</li>)}
        {warnings.map((item) => <li key={item} className="flex items-start gap-1.5 text-amber-700 dark:text-amber-300"><TriangleAlert className="mt-0.5 size-3.5 shrink-0" />{item}</li>)}
      </ul>
      : null}
    <div className="min-h-0 flex-1 overflow-y-auto">
      {raw
        ? <textarea aria-label="The prompt, written by hand" value={words.raw ?? ''} onChange={(event) => update({ raw: event.target.value })} onBlur={flush} spellCheck={false}
          className="block h-full min-h-40 w-full resize-none bg-transparent px-3 py-2 font-mono text-small leading-relaxed outline-none focus:bg-background focus:ring-1 focus:ring-ring focus:ring-inset" />
        : rendered.error
          ? <p className="px-3 py-2 text-small text-destructive">{rendered.error}</p>
          : <pre className={cn('px-3 py-2 font-mono text-small leading-relaxed break-words whitespace-pre-wrap', !rendered.text && 'text-muted-foreground')}>
            <Highlighted text={rendered.text || 'Nothing yet: write what happens.'} />
          </pre>}
    </div>
  </section>
})
