import { useHealth } from '../../../react/mod.ts'
import { usePersistentState } from '../lib/persistent-state.ts'
import { cn } from '../lib/utils.ts'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../primitives/tabs.tsx'
import { KeyStatus } from '../components/key-status.tsx'
import { DownloadsPanel } from './downloads-panel.tsx'
import { LibraryView } from './library-view.tsx'
import { ModelBrowser } from './model-browser.tsx'
import { TargetsView } from './targets-view.tsx'
import { ViewsView } from './views-view.tsx'

const TABS = ['browse', 'library', 'downloads', 'views', 'targets'] as const
type TabId = (typeof TABS)[number]

const TAB_LABEL: Record<TabId, string> = {
  browse: 'Browse', library: 'Library', downloads: 'Downloads', views: 'Views', targets: 'Targets',
}

export type ModelManagerProps = { nsfwThreshold?: number; className?: string }

/** The whole manager, tabbed — the one component a host drops in to get everything; the tab and every view's state are remembered. */
export function ModelManager({ nsfwThreshold = 4, className }: ModelManagerProps) {
  const [tab, setTab] = usePersistentState<TabId>('manager.tab', 'browse')
  const health = useHealth()

  return (
    <div className={cn('flex flex-col gap-3', className)}>
      <Tabs value={tab} onValueChange={(value) => setTab(value as TabId)} className="flex flex-col gap-3">
        <div className="flex items-center justify-between gap-3">
          <TabsList>
            {TABS.map((id) => <TabsTrigger key={id} value={id}>{TAB_LABEL[id]}</TabsTrigger>)}
          </TabsList>
          {health.data && <KeyStatus keys={health.data.keys} />}
        </div>

        <TabsContent value="browse"><ModelBrowser nsfwThreshold={nsfwThreshold} onOpenLibrary={() => setTab('library')} /></TabsContent>
        <TabsContent value="library"><LibraryView nsfwThreshold={nsfwThreshold} /></TabsContent>
        <TabsContent value="downloads"><DownloadsPanel onOpenLibrary={() => setTab('library')} /></TabsContent>
        <TabsContent value="views"><ViewsView /></TabsContent>
        <TabsContent value="targets"><TargetsView onFindForRole={() => setTab('browse')} /></TabsContent>
      </Tabs>
    </div>
  )
}
