import { Image as ImageIcon, type LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import type { AppPolicies } from '~/lib/policies/schema'

/** A window size from the policies (`policies.ui.windows[key]`: width, height and the smallest it shrinks to). */
export type PictureWindowSize = AppPolicies['ui']['windows'][string]

/** The policy size for a picture window ('image' by default; 'metadata' for a record-shaped view). */
export const pictureWindowSize = (policies: AppPolicies, key = 'image'): PictureWindowSize => policies.ui.windows[key] ?? policies.ui.windows.image

/**
 * Opens a picture in a floating window (it never blocks the app). The same `id` reuses the window; windows of a `group`
 * open where the last one of that group was. Pass `size` from `pictureWindowSize(policies)`; without it the window opens
 * at the floating layer's default size.
 */
export function openPictureWindow(host: PluginHost, { id, title, group, content, size, icon }: {
  id: string; title: string; group?: string; content: ReactNode; size?: PictureWindowSize; icon?: LucideIcon
}) {
  return host.windows.open({
    id, title, icon: icon ?? ImageIcon, group: group ?? id, content,
    ...(size ? { size: { width: size.width, height: size.height }, minSize: { width: size.minWidth, height: size.minHeight } } : {}),
  })
}
