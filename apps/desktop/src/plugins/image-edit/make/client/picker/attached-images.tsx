import { usePluginHost } from '~/lib/plugins/host/context'
import { Eye, Tag, X } from 'lucide-react'
import type { AgentAttachment } from '~/lib/agents/types'
import { scratchImageUrl } from '~/plugins/image-edit/make/client/api'
import { openImageViewer } from '~/plugins/image-edit/make/client/viewer/image-windows'
import { usePolicies } from '~/lib/policies/context'
import { parseScratchImageAttachment, scratchImageAttachmentContract } from '../../contracts/attachments'
import { agentAttachmentKey } from '~/plugins/registry/attachments'

/**
 * Attached Make images: a thumbnail with an eye indicator when the
 * agent's model can see pictures, a compact tag otherwise (it still gets the
 * image's id, prompt and settings). Click to view, × to remove (when removable).
 */
export function AttachedImages({ items, onRemove, imagesSeen = false }: { items: (AgentAttachment & { label?: string })[]; onRemove?: (key: string) => void; imagesSeen?: boolean }) {
  const host = usePluginHost()
  const policies = usePolicies()
  return <ul className="flex flex-wrap gap-1.5" aria-label="Attached images">
    {items.map((item) => {
      const key = agentAttachmentKey(item)
      let reference
      try { reference = parseScratchImageAttachment(scratchImageAttachmentContract.payload(item)) }
      catch { return <li key={key} className="rounded border border-border px-2 py-1 text-small text-muted-foreground">{item.label ?? 'Attachment unavailable'}{onRemove ? <button className="ml-2 underline" onClick={() => onRemove(key)}>Remove</button> : null}</li> }
      const open = () => openImageViewer({ sessionId: reference.sessionId, imageId: reference.imageId, label: item.label }, policies, host)
      if (!imagesSeen) {
        return <li key={key} className="relative">
          <button type="button" title="This model can't see pictures; the agent gets the image's details (id, prompt, settings)" onClick={open}
            className="flex items-center gap-1.5 rounded border border-border bg-muted px-2 py-1 text-small hover:border-primary/60">
            <Tag className="size-3 shrink-0 text-muted-foreground" /><span className="max-w-24 truncate">{item.label ?? 'Attached image'}</span>
          </button>
          {onRemove ? <button type="button" aria-label={`Remove ${item.label ?? 'image'}`} onClick={() => onRemove(key)} className="absolute -top-1.5 -right-1.5 grid size-4 place-items-center rounded-full border border-border bg-popover text-muted-foreground shadow hover:text-foreground"><X className="size-2.5" /></button> : null}
        </li>
      }
      return <li key={key} className="relative">
      <button type="button" title="The agent sees this picture and its details" onClick={open}
        className="block h-14 w-12 overflow-hidden rounded border border-border bg-muted hover:border-primary/60">
        <img src={scratchImageUrl(reference.sessionId, reference.imageId)} alt="" loading="lazy" className="size-full object-cover" />
      </button>
      <Eye className="pointer-events-none absolute bottom-0.5 left-0.5 size-3 text-white drop-shadow" />
      {onRemove ? <button type="button" aria-label={`Remove ${item.label ?? 'image'}`} onClick={() => onRemove(key)} className="absolute -top-1.5 -right-1.5 grid size-4 place-items-center rounded-full border border-border bg-popover text-muted-foreground shadow hover:text-foreground"><X className="size-2.5" /></button> : null}
    </li>})}
  </ul>
}
