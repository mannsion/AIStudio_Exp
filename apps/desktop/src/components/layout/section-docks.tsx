import type { ReactNode } from 'react'
import { OutputPanel } from '~/components/dock/output-panel'
import { useRouterState } from '@tanstack/react-router'
import { usePluginViews } from '~/components/plugins/runtime-context'
import { PluginContent } from '~/components/plugins/slots'
import { pluginForPath } from '~/plugins/registry/manifests'

/**
 * The docks' contents now: what the view in front (`owner`, the plugin whose route it is) gives them. `right` is that
 * view's own side panel, null when it has none; a plugin can hide the bottom dock with `false`. Contributions are
 * published by each owner, so the platform never invokes plugin hooks.
 */
export function useSectionDocks(): { owner: string | null; right: ReactNode | null; bottom: ReactNode | null } {
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const owner = pluginForPath(pathname)?.id
  const docks = usePluginViews().docks.find((entry) => entry.owner === owner)?.value
  const pick = (key: 'right' | 'bottom') => {
    const content = docks?.[key]
    return content && owner ? <PluginContent pluginId={owner}>{content}</PluginContent> : content
  }
  const right = pick('right')
  const bottom = pick('bottom')
  return { owner: owner ?? null, right: right || null, bottom: bottom === false ? null : bottom ?? <OutputPanel /> }
}
