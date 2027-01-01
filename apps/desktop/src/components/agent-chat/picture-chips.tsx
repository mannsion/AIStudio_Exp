import { Eye, Tag, X } from 'lucide-react'
import type { ComponentType } from 'react'
import type { AgentAttachment } from '~/lib/agents/types'
import { pictureUrl } from '~/lib/pictures/api'
import { agentAttachmentKey, agentAttachmentPicture } from '~/plugins/registry/attachments'

export type AttachmentChipsProps = { items: (AgentAttachment & { label?: string })[]; onRemove?: (key: string) => void; imagesSeen?: boolean }

/**
 * The chips of attachments that are pictures, of any kind (the shared `picture` kind or a plugin's own: each kind says
 * which picture it is, src/lib/agents/attachments.ts `picture`): a thumbnail with an eye indicator when the agent's model
 * can see pictures, a compact tag otherwise.
 */
export function PictureChips({ items, onRemove, imagesSeen = false }: AttachmentChipsProps) {
  return <ul className="flex flex-wrap gap-1.5" aria-label="Attached pictures">
    {items.map((item) => {
      const key = agentAttachmentKey(item)
      const remove = onRemove ? <button type="button" aria-label={`Remove ${item.label ?? 'picture'}`} onClick={() => onRemove(key)} className="absolute -top-1.5 -right-1.5 grid size-4 place-items-center rounded-full border border-border bg-popover text-muted-foreground shadow hover:text-foreground"><X className="size-2.5" /></button> : null
      if (!imagesSeen) {
        return <li key={key} className="relative">
          <span title="This model can't see pictures; the agent gets the picture's details" className="flex items-center gap-1.5 rounded border border-border bg-muted px-2 py-1 text-small">
            <Tag className="size-3 shrink-0 text-muted-foreground" /><span className="max-w-24 truncate">{item.label ?? 'Attached picture'}</span>
          </span>
          {remove}
        </li>
      }
      return <li key={key} className="relative">
        <span title={item.label ?? 'The agent sees this picture and its details'} className="block h-14 w-12 overflow-hidden rounded border border-border bg-muted">
          <img src={pictureUrl(agentAttachmentPicture(item)!, 128)} alt="" loading="lazy" className="size-full object-cover" />
        </span>
        <Eye className="pointer-events-none absolute bottom-0.5 left-0.5 size-3 text-white drop-shadow" />
        {remove}
      </li>
    })}
  </ul>
}

/** Chips for a request's attachments: every picture here, whatever its kind; anything else by the feature's own chips. */
export function withPictureChips(Own: ComponentType<AttachmentChipsProps> | undefined): ComponentType<AttachmentChipsProps> {
  return function Chips({ items, onRemove, imagesSeen }) {
    const pictures = items.filter((item) => agentAttachmentPicture(item))
    const others = items.filter((item) => !agentAttachmentPicture(item))
    return <>
      {others.length && Own ? <Own items={others} onRemove={onRemove} imagesSeen={imagesSeen} /> : null}
      {pictures.length ? <PictureChips items={pictures} onRemove={onRemove} imagesSeen={imagesSeen} /> : null}
    </>
  }
}
