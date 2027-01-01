import { useQuery } from '@tanstack/react-query'
import { ArrowRight, Clapperboard, FlaskConical, Library, Plus, ScrollText, Zap } from 'lucide-react'
import { type ReactNode, useCallback, useState } from 'react'
import { ItemCard } from '~/components/library/item-card'
import { LibraryPage } from '~/components/library/library-page'
import { Button } from '~/components/ui/button'
import { PluginLink } from '~/lib/plugins/host/context'
import { H3TEST_HOME, h3testPage, LIBRARY_PAGE, SCRATCH_HOME, scratchPage, SCRIPTS_HOME, scriptsPage } from '../contracts/paths'
import type { ScratchSummary } from '../scratch/contracts/types'
import { scratchListQuery, scratchMediaSrc, scratchTakeSrc } from '../scratch/client/api'
import { NewScratchDialog } from '../scratch/client/workspace/dialogs'
import { NewH3TestDialog } from '../h3test/client/home/h3test-home'
import { scriptsPosterSrc } from '../scripts/client/home/scripts-home'
import { scriptsListQuery } from '../scripts/client/queries'
import { NewScriptsDialog } from '../scripts/client/workspace/dialogs'

const RECENT = 4

const sessionCover = (item: ScratchSummary) => item.cover ? 'take' in item.cover ? scratchTakeSrc(item.id, item.cover.take, 'poster') : scratchMediaSrc(item.id, item.cover.media, { thumb: true }) : null

/** One part of Video: what it is for, its recent work and its actions. */
function Part({ icon: Icon, title, text, href, open, children, action }: { icon: typeof Clapperboard; title: string; text: string; href: string; open: string; children?: ReactNode; action?: ReactNode }) {
  return <section className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-card p-4">
    <header className="flex items-start gap-3">
      <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-primary/10 text-primary"><Icon className="size-4.5" /></span>
      <div className="min-w-0 flex-1">
        <h2 className="font-sans text-ui font-semibold">{title}</h2>
        <p className="text-small text-muted-foreground">{text}</p>
      </div>
    </header>
    {children}
    <div className="mt-auto flex flex-wrap gap-2">
      {action}
      <Button asChild size="sm" variant="outline"><PluginLink href={href}>{open}<ArrowRight className="size-3.5" /></PluginLink></Button>
    </div>
  </section>
}

/** /video: Scratch, Scripts and the Library side by side, each with its newest work. */
export function VideoHome() {
  const sessions = useQuery(scratchListQuery())
  const scripts = useQuery(scriptsListQuery())
  const [creating, setCreating] = useState<'scratch' | 'test' | 'scripts' | null>(null)
  const recentSessions = [...sessions.data ?? []].filter((item) => item.kind !== 'test').sort((a, b) => b.updatedAt - a.updatedAt).slice(0, RECENT)
  const recentTests = [...sessions.data ?? []].filter((item) => item.kind === 'test').sort((a, b) => b.updatedAt - a.updatedAt).slice(0, RECENT)
  const recentScripts = [...scripts.data ?? []].sort((a, b) => b.updatedAt - a.updatedAt).slice(0, RECENT)
  const newScratch = useCallback(() => setCreating('scratch'), [])
  const newTest = useCallback(() => setCreating('test'), [])
  const newScript = useCallback(() => setCreating('scripts'), [])
  return <>
    <LibraryPage title="Video" intro="Everything here is made with MiniMax H3, picture and sound together." className="@container/video">
      <div className="grid gap-4 @3xl/video:grid-cols-2 @7xl/video:grid-cols-3">
        <Part icon={FlaskConical} title="Scratch" href={SCRATCH_HOME} open="All scratches"
          text="One H3 clip at a time from words, pictures, videos, voices, music, a pose rig or a control video, with Bit working beside you."
          action={<Button size="sm" onClick={newScratch}><Plus className="size-3.5" />New scratch</Button>}>
          {recentSessions.length ? <div className="grid grid-cols-2 gap-2">{recentSessions.map((item) => <ItemCard key={item.id} id={item.id} href={scratchPage(item.id)} title={item.name} aspect="16/9" fallbackIcon={Clapperboard} cover={sessionCover(item)} />)}</div> : null}
        </Part>
        <Part icon={Zap} title="H3Test" href={H3TEST_HOME} open="All sessions"
          text="Play with one MiniMax H3 shot at a time: Fastest, Turbo NSFW and Quality in one click."
          action={<Button size="sm" onClick={newTest}><Plus className="size-3.5" />New session</Button>}>
          {recentTests.length ? <div className="grid grid-cols-2 gap-2">{recentTests.map((item) => <ItemCard key={item.id} id={item.id} href={h3testPage(item.id)} title={item.name} aspect="16/9" fallbackIcon={Zap} cover={sessionCover(item)} />)}</div> : null}
        </Part>
        <Part icon={ScrollText} title="Scripts" href={SCRIPTS_HOME} open="All scripts"
          text="A story written as scenes and shots. Characters, objects and places are drawn once and kept the same; every shot's state is tracked, so Bit can make the whole film from the script."
          action={<Button size="sm" onClick={newScript}><Plus className="size-3.5" />New script</Button>}>
          {recentScripts.length ? <div className="grid grid-cols-2 gap-2">{recentScripts.map((item) => <ItemCard key={item.id} id={item.id} href={scriptsPage(item.id)} title={item.name} aspect="16/9" fallbackIcon={ScrollText} cover={scriptsPosterSrc(item)} />)}</div> : null}
        </Part>
        <Part icon={Library} title="Library" href={LIBRARY_PAGE} open="Open the library"
          text="Every take chosen for a row or a shot and every stitched string, to play, download or copy the path of." />
      </div>
    </LibraryPage>
    {creating === 'scratch' ? <NewScratchDialog open onOpenChange={(open) => { if (!open) setCreating(null) }} /> : null}
    {creating === 'test' ? <NewH3TestDialog open onOpenChange={(open) => { if (!open) setCreating(null) }} /> : null}
    {creating === 'scripts' ? <NewScriptsDialog open onOpenChange={(open) => { if (!open) setCreating(null) }} /> : null}
  </>
}
