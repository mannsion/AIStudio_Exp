import { PencilLine, Undo2 } from 'lucide-react'
import { Button } from '~/components/ui/button'
import { Textarea } from '~/components/ui/textarea'
import { useDraftText } from '~/lib/hooks/use-draft'
import { useDerived, useScripts } from '../state/hooks'

/** The user's own words for the prompt: typed in place, saved after a pause or on leaving the box. */
function OwnPrompt({ shotId, value }: { shotId: string; value: string }) {
  const { actions } = useScripts()
  const draft = useDraftText(value, (promptOverride) => void actions.change({ type: 'shot.update', id: shotId, patch: { promptOverride } }))
  return <Textarea aria-label="Your own prompt" value={draft.value} className="min-h-40 font-mono text-small"
    onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} />
}

/** The prompt MiniMax gets: derived from the script and read-only, or the user's own words when they choose to write them. */
export function PromptPanel({ shotId }: { shotId: string }) {
  const { actions } = useScripts()
  const derived = useDerived(shotId)
  if (!derived) return null
  // a shot saved before the user's own prompt existed has none
  const own = derived.shot.promptOverride ?? null
  const set = (promptOverride: string | null) => void actions.change({ type: 'shot.update', id: shotId, patch: { promptOverride } })

  return <section aria-label="Prompt" className="space-y-1.5">
    <div className="flex items-center justify-between">
      <h3 className="text-small font-medium text-muted-foreground">{own === null ? 'Made from the script' : 'Your own words'}</h3>
      {own === null
        ? <Button variant="ghost" size="sm" className="h-6 px-2 text-[11px]" onClick={() => set(derived.prompt)}><PencilLine className="size-3" />Write my own</Button>
        : <Button variant="ghost" size="sm" className="h-6 px-2 text-[11px]" onClick={() => set(null)}><Undo2 className="size-3" />Use the script's</Button>}
    </div>
    {own === null
      ? <pre className="max-h-56 overflow-auto rounded-md border border-border/60 bg-muted/40 p-2 font-mono text-small whitespace-pre-wrap text-muted-foreground">{derived.prompt || 'The prompt appears once the shot has something happening in it.'}</pre>
      : <OwnPrompt shotId={shotId} value={own} />}
  </section>
}
