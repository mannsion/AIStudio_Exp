import { useQuery } from '@tanstack/react-query'
import { Check, ChevronDown, ChevronRight, Copy, ImagePlus, Radio } from 'lucide-react'
import { memo, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Textarea } from '~/components/ui/textarea'
import { dateTime, errorMessage } from '~/lib/format'
import { useDraftText } from '~/lib/hooks/use-draft'
import { cn } from '~/lib/utils'
import type { Brief, Character, LiveState } from '../../contracts/types'
import { missedWords } from '../../domain/metrics'
import { newestFirst } from '../../domain/view'
import { fileUrl } from '../api'
import { EngineSelect } from '../dialogs'
import { previewUrl } from '../queries'
import { type Shown, useOpenPictures } from './pictures'

/** The brief, edited in place: each field saves on its own (text after a pause or on leaving it). */
const BriefForm = memo(function BriefForm({ brief, save }: { brief: Brief; save: (patch: Partial<Brief>) => void }) {
  const description = useDraftText(brief.description, (value) => save({ description: value }), { delayMs: 800 })
  const style = useDraftText(brief.style, (value) => save({ style: value }), { delayMs: 800 })
  return <div className="space-y-3">
    <FormField size="sm" label="Description" htmlFor="brief-description" hint="Body, face, skin and hair. Every character is an adult.">
      <Textarea id="brief-description" rows={8} value={description.value} maxLength={8000} placeholder="Describe the character: what they look like"
        onChange={(event) => description.onChange(event.target.value)} onFocus={description.onFocus} onBlur={description.onBlur} />
    </FormField>
    <FormField size="sm" label="Style" htmlFor="brief-style" hint="Anime, realistic, clay…">
      <Input id="brief-style" value={style.value} maxLength={400} onChange={(event) => style.onChange(event.target.value)} onFocus={style.onFocus} onBlur={style.onBlur} />
    </FormField>
    <div className="grid grid-cols-2 gap-3">
      <FormField size="sm" label="Height" htmlFor="brief-height">
        <NumberBox id="brief-height" value={brief.heightCm} min={30} max={400} integer unit="cm" ariaLabel="Height in centimetres" onCommit={(heightCm) => save({ heightCm })} />
      </FormField>
      <FormField size="sm" label="Image engine" htmlFor="brief-engine">
        <EngineSelect id="brief-engine" value={brief.engine} onChange={(engine) => save({ engine })} />
      </FormField>
    </div>
    <p className="text-[10px] text-muted-foreground">A change to the brief makes the next design run draw from it; the pictures already made stay.</p>
  </div>
})

/** One design run: its body picture, its portrait and its hair picture when the engine drew them, and its words. */
type Candidate = {
  body: Shown; portrait: Shown | null; hair: Shown | null; runId: string; picked: boolean; at: number; when: string; words: string | null
  /** Why the run failed (an error: its picture is shown, never used), or null for a run that finished. */
  failed: string | null
  /** How many of its checks missed (they are measurements, not a failure), in words, or null. */
  missed: string | null
}

type Words = { prompt?: string; negative?: string; portrait?: string | null; hairPicture?: string | null; engine?: string; model?: string; style?: string; seed?: number; ownWords?: string | null }

/** What one copy of the words holds: the prompt, then the negative when there is one. */
const wordsText = (words: Words) => `${words.prompt ?? ''}${words.negative ? `\n\nNegative: ${words.negative}` : ''}${words.portrait ? `\n\nPortrait: ${words.portrait}` : ''}${words.hairPicture ? `\n\nHair picture: ${words.hairPicture}` : ''}`

/** The exact words the design was drawn from (the run's `words.json`), folded until opened; read only once opened. */
function WordsSent({ url }: { url: string }) {
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const words = useQuery({ queryKey: ['characters', 'words', url], queryFn: async () => {
    const response = await fetch(url)
    if (!response.ok) throw new Error(`The words could not be read (${response.status}).`)
    return await response.json() as Words
  }, enabled: open, staleTime: Infinity })
  const copy = () => {
    if (!words.data) return
    void navigator.clipboard.writeText(wordsText(words.data)).then(() => setCopied(true), () => setCopied(false))
  }
  return <div className="border-t border-border bg-card">
    <div className="flex items-center gap-1 px-2 py-1">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="inline-flex min-w-0 flex-1 items-center gap-1 text-left text-[11px] text-muted-foreground hover:text-foreground">
        {open ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}The words sent
      </button>
      {open && words.data ? <button type="button" onClick={copy} title="Copy the body prompt, its negative, the portrait prompt and the hair picture's" aria-label="Copy the words"
        className="inline-flex items-center gap-1 rounded px-1 text-[10px] text-muted-foreground hover:bg-accent hover:text-foreground">
        {copied ? <Check className="size-3" /> : <Copy className="size-3" />}{copied ? 'Copied' : 'Copy'}
      </button> : null}
    </div>
    {open
      ? <div className="space-y-1.5 px-2 pb-2 text-[11px]">
        {words.error ? <p className="text-destructive">{errorMessage(words.error)}</p> : !words.data ? <p className="text-muted-foreground">Reading…</p> : <>
          <p className="whitespace-pre-wrap select-text"><span className="font-medium">Body: </span>{words.data.prompt}</p>
          {words.data.negative ? <p className="whitespace-pre-wrap text-muted-foreground select-text"><span className="font-medium">Negative: </span>{words.data.negative}</p> : null}
          <p className="whitespace-pre-wrap select-text"><span className="font-medium">Portrait: </span>{words.data.portrait ?? <span className="text-muted-foreground">none (this engine cannot edit from a picture)</span>}</p>
          {words.data.hairPicture ? <p className="whitespace-pre-wrap select-text"><span className="font-medium">Hair picture: </span>{words.data.hairPicture}</p> : null}
          <p className="text-[10px] text-muted-foreground">
            {[words.data.engine, words.data.model, words.data.style ? `${words.data.style} prompt` : null, words.data.seed !== undefined ? `seed ${words.data.seed}` : null,
              words.data.ownWords ? 'your own words' : 'the brief\'s description'].filter(Boolean).join(' · ')}
          </p>
        </>}
      </div>
      : null}
  </div>
}

/**
 * Design: the brief beside the candidate pictures, large. A design run keeps one body picture and its portrait (the head), both bald,
 * and its hair picture (the same head with the hair the brief describes, which the hair model reads); "Use this one" picks that
 * run, so the stages after it are made from it, and the words it was drawn from open under it. A run that failed its checks shows its
 * picture too, marked with why, and cannot be used; a run whose checks missed is a finished run and says how many. While a run
 * draws, its live preview stands first with a Live tag.
 */
export function DesignView({ character, live, onPick, onSave }: {
  character: Character; live: LiveState | null; onPick: (runId: string) => void; onSave: (patch: Partial<Brief>) => void
}) {
  const open = useOpenPictures()
  const state = character.stages.design
  const candidates = useMemo<Candidate[]>(() => newestFirst(state.runs).filter((run) => run.status === 'done' || run.status === 'failed').flatMap((run) => {
    const url = (path: string) => fileUrl({ characterId: character.id, stage: 'design', runId: run.id, path })
    const body = run.files.find((file) => file.kind === 'image' && file.role === 'concept')
    if (!body) return []
    const portrait = run.files.find((file) => file.kind === 'image' && file.role === 'portrait')
    const hair = run.files.find((file) => file.kind === 'image' && file.role === 'hair-picture')
    const words = run.files.find((file) => file.role === 'words')
    const when = dateTime(run.createdAt)
    return [{
      body: { src: url(body.path), title: body.label || 'Design', subtitle: when },
      portrait: portrait ? { src: url(portrait.path), title: portrait.label || 'Portrait', subtitle: when } : null,
      hair: hair ? { src: url(hair.path), title: hair.label || 'Hair picture', subtitle: when } : null,
      runId: run.id, picked: run.id === state.picked, at: run.createdAt, when, words: words ? url(words.path) : null,
      failed: run.status === 'failed' ? run.error ?? 'This run failed.' : null,
      missed: run.status === 'done' ? missedWords(run.gates) : null,
    }]
  }), [state.runs, state.picked, character.id])
  // every picture in the order shown, for ← → in the viewer
  const pictures = useMemo(() => candidates.flatMap((item) => [item.body, ...item.portrait ? [item.portrait] : [], ...item.hair ? [item.hair] : []]), [candidates])
  const preview = live?.run?.stage === 'design' && live.preview?.kind === 'image' ? live.preview : null
  return <div className="flex h-full min-h-0 gap-4 overflow-hidden p-4">
    <aside className="w-80 shrink-0 overflow-y-auto pr-1">
      <h2 className="mb-2 font-serif text-ui font-semibold">Brief</h2>
      <BriefForm brief={character.brief} save={onSave} />
    </aside>
    <section className="min-w-0 flex-1 overflow-y-auto">
      {!candidates.length && !preview
        ? <EmptyState icon={ImagePlus} title={character.brief.description.trim() ? 'No design yet' : 'Describe the character, then Run all'} className="h-full justify-center">
          {character.brief.description.trim()
            ? 'Run this stage to draw the character from the brief: a bare body standing in a T pose.'
            : 'The design is drawn from the description. Or bring in a sculpt you already have: the stages after the sculpt grow from it.'}
        </EmptyState>
        : <div className="grid grid-cols-[repeat(auto-fill,minmax(min(26rem,100%),1fr))] gap-3">
          {preview
            ? <figure className="relative overflow-hidden rounded-lg border border-sky-500/60 bg-muted/40">
              <img src={previewUrl(preview.url)} alt={preview.label} className="aspect-square w-full object-contain" />
              <figcaption className="absolute top-2 left-2 inline-flex items-center gap-1 rounded bg-sky-600 px-1.5 py-0.5 text-[10px] font-medium text-white"><Radio className="size-3" />Live · {preview.label}</figcaption>
            </figure>
            : null}
          {candidates.map((item) => <figure key={item.runId}
            className={cn('group relative overflow-hidden rounded-lg border bg-muted/40', item.picked ? 'border-emerald-500/70' : item.failed ? 'border-destructive/50' : 'border-border')}>
            <div className="flex gap-1 p-1">
              <button type="button" onClick={() => open(pictures, pictures.indexOf(item.body))} title="The body: open large" className="block min-w-0 flex-[3]">
                <img src={item.body.src} alt={item.body.title} loading="lazy" className="aspect-square w-full object-contain" />
              </button>
              <div className="flex min-w-0 flex-[2] flex-col gap-1">
                {item.portrait
                  ? <div className={cn('grid gap-1', item.hair ? 'grid-cols-2' : 'grid-cols-1')}>
                    <button type="button" onClick={() => open(pictures, pictures.indexOf(item.portrait!))} title="The portrait, the bald head as the body picture has it: open large" className="block w-full">
                      <img src={item.portrait.src} alt={item.portrait.title} loading="lazy" className="aspect-square w-full rounded bg-background/40 object-contain" />
                      <span className="block text-left text-[10px] text-muted-foreground">Portrait</span>
                    </button>
                    {item.hair
                      ? <button type="button" onClick={() => open(pictures, pictures.indexOf(item.hair!))} title="The hair picture, the hair the brief describes: open large" className="block w-full">
                        <img src={item.hair.src} alt={item.hair.title} loading="lazy" className="aspect-square w-full rounded bg-background/40 object-contain" />
                        <span className="block text-left text-[10px] text-muted-foreground">Hair</span>
                      </button>
                      : null}
                  </div>
                  : <p className="text-[10px] text-muted-foreground">{item.failed ? 'No portrait: the run failed before it.' : 'No portrait: this engine cannot edit from a picture.'}</p>}
              </div>
            </div>
            <figcaption className="flex items-center gap-2 border-t border-border bg-card px-2 py-1.5">
              <span className="min-w-0 flex-1 truncate text-[10px] text-muted-foreground">{item.when}{item.missed ? <span className="text-amber-700 dark:text-amber-400"> · {item.missed}</span> : null}</span>
              {item.picked
                ? <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700 dark:text-emerald-400"><Check className="size-3" />In use</span>
                : item.failed
                  ? <span className="min-w-0 max-w-[70%] truncate text-[11px] font-medium text-destructive" title={item.failed}>Failed: {item.failed}</span>
                  : <Button size="xs" variant="outline" onClick={() => onPick(item.runId)} title="The stages after the design are made from this one">Use this one</Button>}
            </figcaption>
            {item.words ? <WordsSent url={item.words} /> : null}
          </figure>)}
        </div>}
    </section>
  </div>
}
