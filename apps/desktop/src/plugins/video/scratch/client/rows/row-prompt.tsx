import { memo } from 'react'
import { useScratchActions } from '../state/scratch-context'
import { useWords, useWordsApi } from '../words/words-context'
import { RowChips } from './row-chips'
import { R } from './targets'

/**
 * A row's prompt, right of its media: its first shot's words in a flat field as tall as the row allows (about five lines; the
 * whole prompt when it is written by hand), and the chips line at its foot. What is typed shows at once and is saved a moment
 * later, or when the field is left.
 */
export const RowPrompt = memo(function RowPrompt({ rowId, index }: { rowId: string; index: number }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const raw = words.raw !== null
  const text = raw ? words.raw ?? '' : words.shots[0]?.text ?? ''
  const change = (value: string) => update(raw ? { raw: value } : { shots: words.shots.map((shot, at) => at === 0 ? { ...shot, text: value } : shot) })
  const { openDetails } = useScratchActions()
  const cuts = raw ? [] : words.shots.slice(1)
  return <div className="flex min-w-0 flex-1 flex-col gap-0.5">
    <textarea data-scratch={R.prompt(rowId)} aria-label={`Row ${index + 1}: ${raw ? 'the prompt, written by hand' : 'what happens'}`} rows={5} value={text} spellCheck
      onChange={(event) => change(event.target.value)} onBlur={flush}
      placeholder={raw ? 'The prompt, exactly as MiniMax gets it' : 'What happens… (camera, action, sound)'}
      title={raw ? 'The prompt is written by hand: the fields are not sent (Details: back to the fields)' : words.shots.length > 1 ? 'Shot 1. The later shots, the lines and the voices are in the row\'s Details.' : 'Shot 1. Its lines, the voices, the sound and the exact prompt are in the row\'s Details.'}
      className="block min-h-0 w-full flex-1 resize-none rounded-sm bg-transparent px-1.5 py-1 text-ui leading-[18px] outline-none placeholder:text-muted-foreground/60 hover:bg-muted/40 focus:bg-background focus:ring-1 focus:ring-ring" />
    {cuts.map((shot) => <button key={shot.id} type="button" title={`Shot at ${shot.at.toFixed(1)} s: ${shot.text}\nClick to edit it in the row's Details.`}
      onClick={() => openDetails(rowId, 'script')}
      className="flex min-w-0 shrink-0 items-baseline gap-1 rounded-sm px-1.5 text-left text-small leading-[18px] hover:bg-muted/40">
      <span className="shrink-0 text-[10px] text-primary tabular-nums">↪ {shot.at.toFixed(1)} s</span>
      <span className="min-w-0 truncate text-muted-foreground">{shot.text}</span>
    </button>)}
    <RowChips rowId={rowId} index={index} />
  </div>
})
