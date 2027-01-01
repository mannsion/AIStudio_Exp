import { Dumbbell } from 'lucide-react'
import { useMemo } from 'react'
import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import { usePluginHost, usePluginHostSelector, usePluginWorkspace } from '~/lib/plugins/host/context'
import { LiveWeightroomFrame, WeightroomFrame } from './workspace/weightroom-frame'
import { compactTabTitle, FIND_KEY, isWeightroomPage, modelTabOf, ROUTE_KEY, routeHash, useWeightroomPage, WEIGHTROOM_PAGES } from './state/page-context'
import { defineTabLabel } from '~/lib/plugins/tab-label'
import { modelLibraryNavigation } from '~/lib/plugins/capabilities/model-library'

/** In the workspace tree: weightroom's pages; the node itself opens the library on the page last shown. */
function Contributions() {
  const host = usePluginHost()
  const { page } = useWeightroomPage()
  const onLibrary = usePluginHostSelector((state) => state.location.pathname === '/models')
  usePluginWorkspace(useMemo(() => ({
    items: WEIGHTROOM_PAGES.map(({ id, label, icon }) => ({ id, label, icon })),
    open: (itemId: string | null) => {
      if (itemId && isWeightroomPage(itemId)) host.state.remember('models.page', itemId)
      void host.navigation.open('/models')
    },
    selected: onLibrary ? page : null,
    menu: () => [],
  }), [host, page, onLibrary]))
  return null
}

/** A center tab's label: a model opened in its own tab shows its name compacted (full name in the tooltip), else the plugin's. */
const ModelTabLabel = defineTabLabel([
  { match: (path) => { const url = new URL(path, 'http://aistudio.local'); return modelTabOf({ pathname: url.pathname, search: url.search })?.title || null },
    useName: (title) => compactTabTitle(title), fallback: 'Model Library', title: (title) => title },
], 'Model Library')

export const modelLibraryPlugin: PluginClientModule = {
  id: 'model-library', icon: Dumbbell, Persistent: WeightroomFrame, TabLabel: ModelTabLabel, Contributions,
  activate: (host) => host.capabilities.provide(modelLibraryNavigation, {
    open: async (page, find) => {
      if (!isWeightroomPage(page)) throw new Error('This model-library page is not supported.')
      host.state.remember('models.page', page)
      if (find && page === 'browse') host.state.remember(FIND_KEY, JSON.stringify(find))
      await host.navigation.open('/models')
    },
    openRoute: async (route) => {
      if (!routeHash(route)) throw new Error('That is not a model-library location.')
      host.state.remember('models.page', 'browse')
      host.state.remember(ROUTE_KEY, route)
      await host.navigation.open('/models')
    },
    Frame: ({ route }) => host.views.render(<LiveWeightroomFrame route={route} />),
  }),
  routes: [{ path: '/models', Component: () => null }, { path: '/models/tab', Component: () => null }],
}
