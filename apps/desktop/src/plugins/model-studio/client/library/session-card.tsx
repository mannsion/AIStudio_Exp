import { Hammer } from 'lucide-react'
import { memo } from 'react'
import { FolderCard as FolderTile, ItemCard } from '~/components/library/item-card'
import { plural } from '~/lib/format'
import type { ForgeFolder, ForgeSessionSummary } from '~/plugins/model-studio/contracts/types'
import { forgeRenderUrl } from '../api'
import { folderHref, sessionHref } from './tree'

/** A session as a card: its newest finished render, name and counts. Delete shows on hover; `note` names the folder a search found it in. Pass a stable `onDelete` (it gets the session id). */
export const SessionCard = memo(function SessionCard({ session, onDelete, note }: { session: ForgeSessionSummary; onDelete: (sessionId: string) => void; note?: string }) {
  return <ItemCard id={session.id} href={sessionHref(session.id)} cover={session.cover ? forgeRenderUrl(session.id, session.cover, 512) : null} fallbackIcon={Hammer} aspect="4/3"
    title={session.name} meta={`${note ? `in ${note} · ` : ''}${plural(session.renders, 'render')} · ${session.mode} · ${new Date(session.updatedAt).toLocaleDateString()}`}
    onDelete={onDelete} deleteLabel="Delete session" />
})

/** A folder as a card: its name and what is inside (its own sessions and subfolders). */
export const FolderCard = memo(function FolderCard({ folder, sessionCount, folderCount }: { folder: ForgeFolder; sessionCount: number; folderCount: number }) {
  return <FolderTile href={folderHref(folder.id)} title={folder.name} meta={[plural(sessionCount, 'session'), plural(folderCount, 'subfolder')].join(' · ')} />
})
