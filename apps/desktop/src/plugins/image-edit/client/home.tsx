import { useQuery } from '@tanstack/react-query'
import { ArrowRight, ImagePlus, Layers, Palette, Plus, ScanSearch } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import { LibraryPage } from '~/components/library/library-page'
import { Button } from '~/components/ui/button'
import { plural } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import { IMPORT_HOME } from '../contracts/import'
import { BULK_HOME, DETAIL_HOME, MAKE_HOME } from '../contracts/paths'
import { imageSessionsQuery } from '../make/client/api'
import { NewSessionDialog } from '../make/client/workspace/new-session'
import { editBoardsQuery } from './api'
import { NewBoardDialog } from './boards/board-dialogs'
import { NewDetailSessionDialog } from './detail/session-dialogs'
import { detailSessionsQuery } from './detail-api'
import { importsQuery } from './import/api'

/** One part of Image: what it is for, its count and its actions. */
function Part({ icon: Icon, title, text, count, href, open, action }: { icon: typeof Layers; title: string; text: string; count: string | null; href: string; open: string; action: ReactNode }) {
  return <section className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-card p-4">
    <header className="flex items-start gap-3">
      <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-primary/10 text-primary"><Icon className="size-4.5" /></span>
      <div className="min-w-0 flex-1">
        <h2 className="font-sans text-ui font-semibold">{title}</h2>
        <p className="text-small text-muted-foreground">{text}</p>
        {count ? <p className="mt-1 text-small text-muted-foreground/80">{count}</p> : null}
      </div>
    </header>
    <div className="mt-auto flex flex-wrap gap-2">
      {action}
      <Button asChild size="sm" variant="outline"><PluginLink href={href}>{open}<ArrowRight className="size-3.5" /></PluginLink></Button>
    </div>
  </section>
}

const counted = (n: number | undefined, word: string) => n === undefined ? null : plural(n, word)

/** /image: Import, Make, Bulk and Detail side by side. */
export function ImageHome() {
  const made = useQuery(imageSessionsQuery)
  const boards = useQuery(editBoardsQuery)
  const sessions = useQuery(detailSessionsQuery)
  const imports = useQuery(importsQuery)
  const [creating, setCreating] = useState<'make' | 'board' | 'session' | null>(null)
  return <>
    <LibraryPage title="Image" intro="Make pictures on any engine, bring pictures in, and edit them with Qwen-Image 2.1; every edited picture keeps its whole history.">
      <div className="@container/image">
        <div className="grid gap-4 @2xl/image:grid-cols-2 @6xl/image:grid-cols-4">
          <Part icon={ImagePlus} title="Import" href={IMPORT_HOME} open="Open Import" count={counted(imports.data?.pictures.length, 'picture')}
            text="Bring pictures in: drop files or whole folders. Each is read by vision and the picture judge, then drags to anything that takes pictures."
            action={null} />
          <Part icon={Palette} title="Make" href={MAKE_HOME} open="All sessions" count={counted(made.data?.length, 'session')}
            text="Make new pictures in sessions, each pinned to an engine line and kept in folders, with the image agent beside you."
            action={<Button size="sm" onClick={() => setCreating('make')}><Plus className="size-3.5" />New session</Button>} />
          <Part icon={Layers} title="Bulk" href={BULK_HOME} open="All boards" count={counted(boards.data?.length, 'board')}
            text="Boards of many pictures: edit, fill, resize and enhance a whole batch at once."
            action={<Button size="sm" onClick={() => setCreating('board')}><Plus className="size-3.5" />New board</Button>} />
          <Part icon={ScanSearch} title="Detail" href={DETAIL_HOME} open="All sessions" count={counted(sessions.data?.length, 'session')}
            text="One main picture with named references: place things on it, turn the camera, relight and refine, with an agent beside you."
            action={<Button size="sm" onClick={() => setCreating('session')}><Plus className="size-3.5" />New session</Button>} />
        </div>
      </div>
    </LibraryPage>
    {creating === 'make' ? <NewSessionDialog open onOpenChange={(open) => { if (!open) setCreating(null) }} /> : null}
    {creating === 'board' ? <NewBoardDialog open onOpenChange={(open) => { if (!open) setCreating(null) }} /> : null}
    {creating === 'session' ? <NewDetailSessionDialog open onOpenChange={(open) => { if (!open) setCreating(null) }} /> : null}
  </>
}
