import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, AudioLines, Check, VolumeX } from 'lucide-react'
import { memo, useCallback, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { InlineName } from '~/components/ui/inline-name'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { errorMessage } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import { H3_SECONDS } from '~/lib/video/h3'
import { H3TEST_HOME } from '~/plugins/video/contracts/paths'
import { scratchViewQuery } from '~/plugins/video/scratch/client/api'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'
import { StitchControls } from '~/plugins/video/scratch/client/string/stitch-controls'
import { StopAllButton } from '~/plugins/video/scratch/client/page/stop-all'
import { rowOf, ScratchProvider, useScratchActions, useScratchData, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'
import { useScratchState } from '~/plugins/video/scratch/client/state/scratch-state'
import type { H3RecipeId, ScratchVideo } from '~/plugins/video/scratch/contracts/types'
import { activeOutput } from '~/plugins/video/scratch/domain/rows'
import { takeBusy } from '~/plugins/video/scratch/domain/view'
import { OutputPane } from '../output/output-pane'
import { useH3TestFocus } from './focus'
import { Tabs } from '~/components/ui/tabs'
import { cn } from '~/lib/utils'
import { InputsStrip } from './inputs-strip'
import { PromptEditor } from './prompt-editor'
import { Picker, SEGMENT } from './picker'
import { LoraMenu, ModelSelect, RecipeSelect, useRecipe } from './recipe-loop'
import { RenderButton } from './render-button'
import { useOpenVideo, VideoList } from './video-list'
import { AutoToggle } from './auto'

/** A failed change and the small good news, over the page, never moving it. */
const Notices = memo(function Notices() {
  const { error, notice } = useScratchData('error', 'notice')
  const { setError } = useScratchActions()
  return <>
    {error
      ? <div className="absolute top-2 left-1/2 z-30 w-[min(40rem,calc(100%-1rem))] -translate-x-1/2 rounded-md bg-popover shadow-lg">
        <ErrorLine variant="banner" message={error} onClear={() => setError(null)} />
      </div>
      : null}
    {notice
      ? <div role="status" className="pointer-events-none absolute bottom-28 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-lg border border-border bg-popover px-3.5 py-2 text-sm shadow-lg">
        <Check className="size-4 text-emerald-500" />{notice}
      </div>
      : null}
  </>
})

const SHAPES: { id: ScratchVideo['aspect']; label: string; detail: string }[] = [
  { id: '16:9', label: '16:9', detail: 'Wide' }, { id: '9:16', label: '9:16', detail: 'Tall' }, { id: '1:1', label: '1:1', detail: 'Square' }, { id: '4:3', label: '4:3', detail: 'Classic' },
  { id: '3:4', label: '3:4', detail: 'Classic, tall' }, { id: '21:9', label: '21:9', detail: 'Cinema' }, { id: '3:2', label: '3:2', detail: 'Photo' }, { id: '2:3', label: '2:3', detail: 'Photo, tall' },
  { id: 'auto', label: 'Auto', detail: 'The start picture\'s shape' },
]
const LENGTHS = [4, 5, 6, 8, 10, 12, 15]

/**
 * Clean sound: the sound pass alone on the open video's active output (its picture kept, its sound redone on the base model without
 * LoRAs and levelled), made a new output beside it in the video line; it becomes the active one when the one it cleans was made active.
 */
function CleanSound({ rowId }: { rowId: string }) {
  const activeId = useScratchSelect((data) => { const row = rowOf(data, rowId); return row ? activeOutput(row, data.takes)?.id ?? null : null })
  const video = useScratchSelect((data) => data.session.rows.findIndex((row) => row.id === rowId) + 1)
  const cleaning = useScratchSelect((data) => Boolean(activeId) && data.takes.some((take) => take.soundFrom === activeId && takeBusy(take)))
  const { sessionId, run, notify } = useScratchActions()
  const [sending, setSending] = useState(false)
  const clean = async () => {
    if (!activeId || sending) return
    setSending(true)
    try {
      const made = await run(() => scratchCalls.cleanSound(sessionId, activeId))
      if (made) notify(`Video ${video}: cleaning the sound`)
    } finally {
      setSending(false)
    }
  }
  const title = !activeId ? 'Clean sound: this video has no finished output yet'
    : cleaning ? 'The sound of this output is being cleaned'
    : `Run the sound pass on video ${video}'s active output: the same picture, its sound redone on the base model, as a new output beside it`
  return <span title={title} className="flex">
    <Button size="sm" variant="outline" disabled={!activeId || cleaning || sending} onClick={() => void clean()}><AudioLines className="size-3.5" />Clean sound</Button>
  </span>
}

/**
 * The sound pass switch: on, a take that has a LoRA gets its sound cleaned on the base model after it renders (the recipes' `auto`);
 * off, no take does, whatever the recipe (the session's `video.sound` pass `off`, which `recipeVideo` reads).
 */
function SoundPassSwitch() {
  const off = useScratchSelect((data) => data.session.video.sound?.pass === 'off')
  const { change } = useScratchActions()
  const flip = () => void change({ kind: 'video', video: { sound: { pass: off ? 'auto' : 'off', steps: 8, denoise: 0.7 } } })
  return <Button variant="ghost" aria-pressed={!off} onClick={flip} className={cn(SEGMENT, off && 'text-muted-foreground')}
    title={off ? 'Sound pass off: no take gets its sound cleaned. Click to turn it on.' : 'Sound pass on: a take with a LoRA gets its sound cleaned on the base model after it renders. Click to turn it off.'}>
    {off ? <VolumeX className="size-4" /> : <AudioLines className="size-4" />}{off ? 'Sound pass off' : 'Sound pass'}
  </Button>
}

/**
 * The page's one row: the test's name (double-click renames it), then a single control group (it wraps when narrow) that reads
 * left to right: the video's shape and length, the recipe, its model, its LoRAs, the sound pass switch, Render. One video setup, rendered again and
 * again: every render lands in the output list. At the right end Clean sound (the sound pass alone on the open video's active output)
 * and the stitch: every video's active output in the list's order, joined into one video to play large or download, and Stop all
 * (the Auto run off, Bit stopped, every render of the test cancelled).
 */
function Header({ selected, recipe, onRecipe }: { selected: string; recipe: H3RecipeId; onRecipe: (id: H3RecipeId) => void }) {
  const seconds = useScratchSelect((data) => data.session.video.seconds)
  const aspect = useScratchSelect((data) => data.session.video.aspect)
  const name = useScratchSelect((data) => data.session.name)
  const { change, sessionId, notify } = useScratchActions()
  const lengths = LENGTHS.includes(seconds) ? LENGTHS : [...LENGTHS, seconds].sort((x, y) => x - y)
  return <header className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-border px-6 py-2">
    <InlineName value={name} onRename={async (next) => { await change({ kind: 'name', name: next.trim() }) }} ariaLabel="Test name" className="max-w-64 text-ui font-semibold" />
    <div className="inline-flex max-w-full flex-wrap items-center divide-x divide-border overflow-hidden rounded-md border border-border bg-background shadow-xs">
      <Picker ariaLabel="Shape" value={aspect} onChange={(next) => void change({ kind: 'video', video: { aspect: next } })} options={SHAPES.map((one) => ({ value: one.id, label: one.label, detail: one.detail }))} />
      <Picker ariaLabel="Length" value={String(seconds)} onChange={(next) => void change({ kind: 'length', seconds: Number(next) })} options={lengths.map((one) => ({ value: String(one), label: `${one} s` }))} />
      <RecipeSelect recipe={recipe} onRecipe={onRecipe} />
      <ModelSelect rowId={selected} recipe={recipe} />
      <LoraMenu recipe={recipe} />
      <SoundPassSwitch />
      <RenderButton rowId={selected} recipe={recipe} />
      <AutoToggle recipe={recipe} />
    </div>
    <div className="ml-auto flex items-center gap-2"><CleanSound rowId={selected} /><StitchControls /><StopAllButton sessionId={sessionId} done={notify} /></div>
  </header>
}

/** The shot's whole setup in one column (recipe, inputs, prompt) over the one Render button, and the output pane beside it. */
const Body = memo(function Body() {
  const { sessionId } = useScratchActions()
  // the open video (there is always one); every render lands in the output list
  const [selected, setSelected] = useOpenVideo()
  // Bit fills in the prompt and the sound of the shot that is open
  useH3TestFocus(selected)
  const [recipe, setRecipe] = useRecipe(sessionId)
  const [tab, setTab] = useCenterTab(sessionId)
  // a picture or file held over a video opens it on its References & inputs, where it can be dropped
  const onDragRest = useCallback((rowId: string) => { setSelected(rowId); setTab('inputs') }, [setSelected, setTab])
  if (!selected) return null
  return <div className="relative flex h-full min-h-0">
    <VideoList open={selected} onOpen={setSelected} onDragRest={onDragRest} />
    <main className="@container/page flex min-w-0 flex-1 flex-col">
      <Header selected={selected} recipe={recipe} onRecipe={setRecipe} />
      <CenterTabs tab={tab} onTab={setTab} rowId={selected} />
      <div className="flex h-[13.5rem] shrink-0 flex-col border-t border-border"><OutputPane focusRowId={selected} /></div>
    </main>
    <Notices />
  </div>
})

/** The H3Test session page (/video/h3test/$sessionId). */
function Open({ sessionId }: { sessionId: string }) {
  const state = useScratchState(sessionId)
  // the session as it is, never staged: what Bit writes into the prompt box shows the moment he writes it
  const query = useQuery(scratchViewQuery(sessionId))
  const back = <Button asChild variant="outline" size="sm"><PluginLink href={H3TEST_HOME}><ArrowLeft className="size-3.5" />All tests</PluginLink></Button>
  if (query.error && !query.data) return <div className="space-y-3 p-6"><ErrorLine variant="banner" message={errorMessage(query.error)} />{back}</div>
  if (query.data === null) return <div className="space-y-3 p-6"><p className="text-ui">This test was deleted.</p>{back}</div>
  if (!query.data) return <LoadingLine what="the test" className="p-6" />
  return <ScratchProvider sessionId={sessionId} view={query.data} state={state}><Body /></ScratchProvider>
}

export function H3TestPage({ params }: { params: Record<string, string> }) {
  return <Open key={params.sessionId ?? ''} sessionId={params.sessionId ?? ''} />
}

type CenterTab = 'prompt' | 'inputs'
/** The middle of the page in two tabs: the prompt, and everything that goes in beside it (remembered per test). */
/** The center's tab, remembered per test. */
function useCenterTab(sessionId: string): [CenterTab, (next: CenterTab) => void] {
  const key = `h3test.tab.${sessionId}`
  const [tab, setTab] = useState<CenterTab>(() => { try { return localStorage.getItem(key) === 'inputs' ? 'inputs' : 'prompt' } catch { return 'prompt' } })
  const choose = useCallback((next: CenterTab) => { setTab(next); try { localStorage.setItem(key, next) } catch { /* not remembered */ } }, [key])
  return [tab, choose]
}

function CenterTabs({ tab, onTab: choose, rowId }: { tab: CenterTab; onTab: (next: CenterTab) => void; rowId: string }) {
  const count = useScratchSelect((data) => {
    const row = rowOf(data, rowId)
    const media = row?.media
    if (!row || !media) return 0
    return [row.first, media.last].filter(Boolean).length + media.pictures.length + media.videos.length + media.audios.length + media.guides.length + (media.audioAt ? 1 : 0) + (media.control ? 1 : 0)
  })
  return <div className="flex min-h-0 flex-1 flex-col">
    <Tabs variant="underline" value={tab} onChange={choose} ariaLabel="Prompt or inputs" className="shrink-0 px-6 pt-2"
      items={[{ id: 'prompt', label: 'Prompt' }, { id: 'inputs', label: 'References & inputs', badge: count || undefined }]} />
    {/* the prompt fills the tab and stays mounted, so its editor keeps its place and unsaved typing */}
    <div key={rowId} className={cn('flex min-h-0 flex-1 flex-col px-6 py-4', tab !== 'prompt' && 'hidden')}><PromptEditor rowId={rowId} /></div>
    {tab === 'inputs' ? <div className="min-h-0 flex-1 overflow-y-auto px-6 py-4"><InputsStrip rowId={rowId} /></div> : null}
  </div>
}
