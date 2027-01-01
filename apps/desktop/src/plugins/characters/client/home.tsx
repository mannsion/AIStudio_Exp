import { useQuery } from '@tanstack/react-query'
import { LoaderCircle, PersonStanding, Plus } from 'lucide-react'
import { memo, useState } from 'react'
import { NewCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { ago, errorMessage } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import { STAGES, type CharacterSummary } from '../contracts/types'
import { BADGE_LABELS, cardPicture, doneCount, isBusy } from '../domain/view'
import { fileUrl } from './api'
import { NewCharacterDialog } from './dialogs'
import { characterPage } from './paths'
import { characterQuery, listQuery } from './queries'
import { StageStrip } from './status'

/** The card's picture, fitted whole: the picked design's picture, else the newest look sheet (domain/view `cardPicture`). */
function CardPicture({ item }: { item: CharacterSummary }) {
  const character = useQuery(characterQuery(item.id))
  const chosen = character.data ? cardPicture(character.data) : null
  const ref = chosen ? { characterId: item.id, ...chosen } : item.thumbnail
  return ref
    // laid over the square, never in its flow: a tall picture in the flow stretches the card past its square
    ? <img src={fileUrl(ref)} alt="" loading="lazy" draggable={false} className="absolute inset-0 size-full object-contain p-1" />
    : <div className="absolute inset-0 flex items-center justify-center"><PersonStanding className="size-12 text-muted-foreground/30" /></div>
}

/** One character as a card: its picture, name, the ten stages as dots and when it last changed. */
const CharacterCard = memo(function CharacterCard({ item }: { item: CharacterSummary }) {
  const busy = isBusy(item.stages)
  const done = doneCount(item.stages)
  const failed = STAGES.find((stage) => item.stages[stage] === 'failed')
  return <PluginLink href={characterPage(item.id)}
    className="group flex min-w-0 flex-col overflow-hidden rounded-lg border border-border bg-card text-left transition-colors hover:border-primary/50">
    <div className="relative aspect-square bg-muted/40">
      <CardPicture item={item} />
      {busy ? <span className="absolute top-2 left-2 inline-flex items-center gap-1 rounded bg-black/70 px-1.5 py-0.5 text-[10px] font-medium text-white">
        <LoaderCircle className="size-3 animate-spin" />Working
      </span> : null}
    </div>
    <div className="flex min-w-0 flex-col gap-1.5 p-3">
      <h3 className="truncate font-sans text-ui font-semibold">{item.name}</h3>
      <div className="flex items-center gap-2">
        <StageStrip stages={item.stages} />
        <span className="text-[10px] text-muted-foreground tabular-nums">{done}/{STAGES.length}</span>
      </div>
      <p className="truncate text-[10px] text-muted-foreground">
        {failed ? `${BADGE_LABELS.failed} · ` : ''}Changed {ago(item.updatedAt)}
      </p>
    </div>
  </PluginLink>
})

/** /characters: every character of the workspace as a card, newest change first. */
export function CharactersHome() {
  const list = useQuery(listQuery())
  const [creating, setCreating] = useState(false)
  const items = [...list.data ?? []].sort((a, b) => b.updatedAt - a.updatedAt)
  return <>
    <LibraryPage title="Characters" intro="A character is designed, drawn from ten cameras, sculpted, then grown: a skeleton inside, muscle and fat, the skin over them, paint, hair and a rig, and then given motion."
      actions={<Button size="sm" onClick={() => setCreating(true)}><Plus className="size-3.5" />New character</Button>}
      error={list.error ? errorMessage(list.error) : null} onRetry={() => void list.refetch()} loading={list.isPending ? 'characters' : false}
      empty={list.data && !items.length
        ? <EmptyState icon={PersonStanding} title="No characters yet"
          action={<Button size="sm" onClick={() => setCreating(true)}><Plus className="size-3.5" />New character</Button>}>
          Describe a character, then Run all makes it stage by stage. Or bring in a sculpt you already have from the studio.
        </EmptyState>
        : undefined}>
      <LibraryGrid min="12rem">
        {items.map((item) => <CharacterCard key={item.id} item={item} />)}
        <NewCard label="New character" onClick={() => setCreating(true)} />
      </LibraryGrid>
    </LibraryPage>
    {creating ? <NewCharacterDialog onClose={() => setCreating(false)} /> : null}
  </>
}
