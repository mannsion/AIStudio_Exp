import type { useNavigate } from '@tanstack/react-router'
import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import type { TreeNode } from '~/components/tree/types'
import type { AccentColors } from '~/lib/accent'

/** A feature (installed plugin) as the shell sees it: its routes, name, icon and identity color. */
export type Section = {
  id: string
  pluginId: string
  label: string
  icon: LucideIcon
  /** Identity color shared by the feature's workspace node, tab bar and icons. */
  accent: AccentColors
  /** The feature's home route (its own page, e.g. every hero). */
  to: string
  /** The host keeps the plugin's persistent view mounted while one of its tabs is open. */
  persistent: boolean
}

/** A platform part of the workspace tree (the workspace's settings). */
export type WorkspaceContribution = {
  useNodes: () => TreeNode[]
  /** Open a node this part owns; false when the node is not its own. */
  open: (nodeId: string, navigate: ReturnType<typeof useNavigate>) => boolean
  /** Quick buttons on a node's row (shown on hover), for nodes this part owns. */
  actions?: (node: TreeNode) => ReactNode
}
