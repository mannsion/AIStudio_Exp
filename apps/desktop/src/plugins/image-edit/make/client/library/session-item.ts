import { Images } from 'lucide-react'
import type { ItemCardProps } from '~/components/library/item-card'
import { ago, plural } from '~/lib/format'
import { scratchImageUrl } from '~/plugins/image-edit/make/client/api'
import type { ImageSessionSummary } from '~/plugins/image-edit/make/contracts/types'
import { makeSessionPage } from '~/plugins/image-edit/contracts/paths'

/**
 * A session as the library's card (`ItemCard`): its newest picture, name, concept and counts. `note` names the folder a search
 * found it in. Only strings and booleans, so a card whose session did not change is not drawn again; the caller passes one
 * stable `onDelete(id)`.
 */
export function sessionCardProps(session: ImageSessionSummary, note?: string): Omit<ItemCardProps, 'onDelete'> {
  return {
    id: session.id,
    href: makeSessionPage(session.id),
    cover: session.latestImageId ? scratchImageUrl(session.id, session.latestImageId) : null,
    fallbackIcon: Images,
    aspect: '4/3',
    title: session.name,
    subtitle: session.concept || undefined,
    meta: `${note ? `in ${note} · ` : ''}${plural(session.imageCount, 'image')} · ${ago(session.updatedAt)}`,
    busy: session.running,
    deleteLabel: 'Delete session',
  }
}

/** A folder's card text: what is inside it. */
export function folderMeta(sessions: number, folders: number, rules: number): string {
  return [plural(sessions, 'session'), plural(folders, 'folder'), plural(rules, 'rule')].join(' · ')
}
