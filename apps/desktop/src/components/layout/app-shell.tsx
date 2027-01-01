import { useQuery } from '@tanstack/react-query'
import { ThemeApplier } from '~/components/theme/theme-menu'
import { useRouterState } from '@tanstack/react-router'
import { type ReactNode, useEffect } from 'react'
import { FloatingLayer } from '~/components/floating'
import { DockLayout } from '~/components/dock/dock-layout'
import { TooltipProvider } from '~/components/ui/tooltip'
import { useUiSettings } from '~/hooks/use-ui-settings'
import { applyTheme } from '~/lib/theme'
import { applyTypography } from '~/lib/typography'
import { NO_WORKSPACE_TITLE, workspaceQuery } from '~/lib/workspace'
import { sectionForPath, sections } from '~/sections'
import { useApp } from '~/store/app-store'
import { Button } from '~/components/ui/button'
import { PluginSlot } from '~/components/plugins/slots'
import { AppGate } from '~/components/startup/app-gate'
import { pluginForPath } from '~/plugins/registry/manifests'
import { CenterTabs } from './center-tabs'
import { WorkspaceExplorer } from '~/sections/workspace-explorer'
import { useTabs } from '~/store/tab-store'
import { useSectionDocks } from './section-docks'
import { Topbar } from './topbar'
import { ViewPanel } from './view-panel'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'

/** Features' kept-alive center views: mounted while one of their tabs is open, visible on their own route. */
function PersistentViews({ pathname }: { pathname: string }) {
  const current = sectionForPath(pathname)?.id
  const tabbed = useTabs((state) => state.tabs.map((tab) => sectionForPath(tab.path.split('?')[0]!)?.id).join(' '))
  return <>{sections.filter((section) => section.persistent && (section.id === current || tabbed.split(' ').includes(section.id))).map((section) => {
    return <div key={section.id} className={current === section.id ? 'absolute inset-0 flex flex-col bg-background' : 'hidden'}><PluginSlot pluginId={section.pluginId} kind="persistent" /></div>
  })}</>
}

/**
 * Right-click is the app's: what can be acted on opens its own menu, and the browser's never shows anywhere (text fields keep
 * theirs, for spelling and paste). The listener is on the document in the bubble phase, so the app's menus (which open from the
 * element's own handler first) are untouched, and it lives for the page's life: leaving a view or a hot update never loses it.
 */
/**
 * A modal menu or dialog that went away mid-close can leave `pointer-events: none` on the body, and then nothing on the page takes a
 * click or a right-click. With no menu or dialog open, any such leftover is cleared.
 */
function unlockStrandedPointer() {
  const body = document.body
  if (body.style.pointerEvents !== 'none') return
  if (document.querySelector('[role="dialog"][data-state="open"], [role="menu"][data-state="open"], [role="alertdialog"][data-state="open"]')) return
  body.style.pointerEvents = ''
}

function useNoBrowserMenu() {
  useEffect(() => {
    const guard = (event: MouseEvent) => {
      unlockStrandedPointer()
      const element = event.target as HTMLElement | null
      if (element?.closest?.('input, textarea, [contenteditable=""], [contenteditable="true"], [data-native-menu]')) return
      event.preventDefault()
    }
    document.addEventListener('contextmenu', guard)
    document.addEventListener('pointerdown', unlockStrandedPointer, true)
    // a lock set on the body is checked again a moment later: with nothing open by then, it was left behind
    let timer: ReturnType<typeof setTimeout> | undefined
    const watch = new MutationObserver(() => {
      if (document.body.style.pointerEvents !== 'none') return
      clearTimeout(timer)
      timer = setTimeout(unlockStrandedPointer, 400)
    })
    watch.observe(document.body, { attributes: true, attributeFilter: ['style'] })
    return () => { document.removeEventListener('contextmenu', guard); document.removeEventListener('pointerdown', unlockStrandedPointer, true); watch.disconnect(); clearTimeout(timer) }
  }, [])
}

export function AppShell({ children }: { children: ReactNode }) {
  useNoBrowserMenu()
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const globalSettings = /^\/settings\/[^/]+$/.test(pathname) && pathname !== '/settings/workspace'
  const shell = <ShellLayout>{children}</ShellLayout>
  const plugin = pluginForPath(pathname)
  const workspaceOptional = globalSettings || plugin?.workspace === 'optional'
  return <AppGate pluginId={plugin?.id} workspaceOptional={workspaceOptional}>{shell}</AppGate>
}

/**
 * Keeps the shell's UI state in sync with the saved global UI settings and shows when saving fails. Its own component:
 * every remembered view choice is saved here a moment later, and that save must redraw this banner only, never the shell.
 */
function UiSettingsSync() {
  const uiSettings = useUiSettings()
  return uiSettings.error ? <div className="flex shrink-0 items-start gap-2 border-b border-border px-3 py-1.5">
    <ErrorLine variant="banner" message={errorMessage(uiSettings.error)} onRetry={() => void uiSettings.retry()} retryLabel="Retry saving" className="min-w-0 flex-1" />
    <Button size="xs" variant="outline" onClick={() => void uiSettings.loadSaved()}>Load saved settings</Button>
  </div> : null
}

function ShellLayout({ children }: { children: ReactNode }) {
  const docks = useSectionDocks()
  const theme = useApp((state) => state.theme)
  const { data: workspace } = useQuery(workspaceQuery)
  const pathname = useRouterState({
    select: (state) => state.location.pathname,
  })

  useEffect(() => {
    applyTheme(theme)
    if (theme !== 'system') return
    const media = globalThis.matchMedia('(prefers-color-scheme: dark)')
    const onChange = () => applyTheme('system')
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [theme])

  useEffect(() => {
    if (workspace === undefined) return
    document.title = workspace?.name ?? NO_WORKSPACE_TITLE
    applyTypography(workspace?.settings.typography)
    // The workspace list must not keep showing a closed (possibly hidden) workspace's name.
    return () => { document.title = NO_WORKSPACE_TITLE }
  }, [workspace])


  return (
    <TooltipProvider>
      <div className="flex h-dvh w-full overflow-hidden bg-background text-foreground">
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          <Topbar />
          <UiSettingsSync />
          <ThemeApplier />
          <DockLayout
            left={<WorkspaceExplorer />}
            center={
              <div className="flex min-h-0 min-w-0 flex-1 flex-col">
                <CenterTabs />
                <div className="flex min-h-0 min-w-0 flex-1">
                  <div className="inset-3d flex min-h-0 min-w-0 flex-1">
                    <main data-scroll-restoration-id="center" className="min-h-0 min-w-0 flex-1 overflow-auto">
                      {children}
                    </main>
                    <PersistentViews pathname={pathname} />
                  </div>
                  {docks.owner && docks.right ? <ViewPanel owner={docks.owner}>{docks.right}</ViewPanel> : null}
                </div>
              </div>
            }
            bottom={docks.bottom}
          />
        </div>
      </div>
      {/* Image viewers and metadata windows float above everything without blocking it. */}
      <FloatingLayer />
    </TooltipProvider>
  )
}
