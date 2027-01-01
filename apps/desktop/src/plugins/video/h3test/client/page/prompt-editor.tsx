import { Copy } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { CodeEditor } from '~/components/code/code-editor'
import { Button } from '~/components/ui/button'
import { rowOf, useScratchActions, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'

/** How long typing must pause before the prompt is saved. */
const SAVE_MS = 700

/** Each mounted prompt, by video: its save-now (typing waiting and a save on its way) and its text as the box holds it. */
const editors = new Map<string, { flush: () => Promise<void>; text: () => string }>()
/** Saves what was just typed in a video's prompt (Render, Copy and Continue wait for it). */
export const flushPrompt = async (rowId: string) => { await editors.get(rowId)?.flush() }
/** A video's prompt as its box holds it now, unsaved typing included; undefined when no box shows it. */
export const promptText = (rowId: string): string | undefined => editors.get(rowId)?.text()

/**
 * MiniMax H3's prompt, the real one: what is written here is what H3 gets, word for word (the video's `raw` words). The box and the
 * session agree on one text (`agreed`): the box shows the session's text whenever it has no typing of its own waiting, the user's
 * typing is saved over it, and a change from Bit that lands while there is typing not saved yet is offered, never dropped.
 */
export function PromptEditor({ rowId }: { rowId: string }) {
  const stored = useScratchSelect((data) => rowOf(data, rowId)?.words.raw ?? '')
  const { setRow, read } = useScratchActions()
  const [text, setText] = useState(stored)
  const latest = useRef(text)
  latest.current = text
  const agreed = useRef(stored)
  const timer = useRef<number | null>(null)
  const saving = useRef<Promise<void>>(Promise.resolve())
  // Bit's text, when it came while the box had typing of its own not saved yet
  const [incoming, setIncoming] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (stored === agreed.current) return
    if (timer.current === null && latest.current === agreed.current) { agreed.current = stored; setText(stored); setIncoming(null) }
    else setIncoming(stored)
  }, [stored])

  const save = useCallback(async (next: string) => {
    agreed.current = next
    setIncoming(null)
    const current = rowOf(read(), rowId)
    if (current && (current.words.raw ?? '') !== next) await setRow(rowId, { words: { ...current.words, raw: next } })
  }, [read, rowId, setRow])
  const flush = useCallback(async () => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current)
      timer.current = null
      saving.current = save(latest.current)
    }
    await saving.current
  }, [save])
  useEffect(() => {
    const entry = { flush, text: () => latest.current }
    editors.set(rowId, entry)
    return () => { if (editors.get(rowId) === entry) editors.delete(rowId); void flush() }
  }, [rowId, flush])

  const onChange = (next: string) => {
    setText(next)
    // the session's own text put in the box is not typing: nothing to save
    if (next === agreed.current) {
      if (timer.current !== null) { window.clearTimeout(timer.current); timer.current = null }
      return
    }
    if (timer.current !== null) window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => { timer.current = null; saving.current = save(latest.current) }, SAVE_MS)
  }
  const takeIncoming = () => {
    if (incoming === null) return
    if (timer.current !== null) { window.clearTimeout(timer.current); timer.current = null }
    agreed.current = incoming
    setText(incoming)
    setIncoming(null)
  }

  return <section className="flex min-h-0 flex-1 flex-col gap-2">
    <div className="flex items-center gap-3">
      <h2 className="text-sm font-semibold">MiniMax H3 prompt</h2>
      <span className="text-sm text-muted-foreground">Sent to H3 exactly as written.</span>
      <Button variant="ghost" size="sm" className="ml-auto" disabled={!text.trim()} onClick={() => void navigator.clipboard?.writeText(text).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500) }, () => undefined)}>
        <Copy className="size-3.5" />{copied ? 'Copied' : 'Copy'}
      </Button>
    </div>
    {incoming !== null
      ? <div role="status" className="flex items-center gap-3 rounded-md border border-primary/50 bg-primary/10 px-3 py-1.5 text-sm">
        <span className="flex-1">This prompt changed while you were typing (Bit, or its inputs changed).</span>
        <Button size="sm" variant="outline" onClick={takeIncoming}>Show the new one</Button>
        <Button size="sm" variant="ghost" onClick={() => { saving.current = save(latest.current) }}>Keep mine</Button>
      </div>
      : null}
    <div className="relative min-h-24 flex-1 overflow-hidden rounded-md border border-border"
      onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) void flush() }}>
      <CodeEditor value={text} onChange={onChange} language="plaintext" ariaLabel="MiniMax H3 prompt" onSave={() => void flush()} fontSize={14} className="h-full" />
      {text ? null : <p className="pointer-events-none absolute top-0.5 left-16 text-sm text-muted-foreground/70">Write the MiniMax H3 prompt here, or ask Bit.</p>}
    </div>
  </section>
}
