import { createFileRoute, useNavigate, useRouterState } from '@tanstack/react-router'
import { useEffect } from 'react'
import { PluginRouteView } from '~/components/plugins/slots'
import { matchPluginRoute } from '~/lib/plugins/routes'
import { movedPluginRoute, pluginModules } from '~/plugins/registry/client'

export const Route = createFileRoute('/$')({ component: InstalledPluginRoute })

function InstalledPluginRoute() {
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  for (const plugin of pluginModules) for (const route of plugin.routes ?? []) {
    const params = matchPluginRoute(route.path, pathname)
    if (params) return <PluginRouteView pluginId={plugin.id} route={route.path} params={params} />
  }
  const moved = movedPluginRoute(pathname)
  if (moved) return <Moved href={moved} />
  return <p className="p-6 text-ui text-muted-foreground">This page is not available.</p>
}

/** An old route of an installed plugin (its manifest's `legacyRoutes`): the page it moved to replaces it in history. */
function Moved({ href }: { href: string }) {
  const navigate = useNavigate()
  useEffect(() => { void navigate({ href, replace: true }) }, [navigate, href])
  return null
}
