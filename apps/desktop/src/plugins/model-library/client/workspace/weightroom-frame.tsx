import { useQuery } from '@tanstack/react-query'
import { CIVITAI_SAFE_RATINGS, type CivitaiSafeRating, DEFAULT_CIVITAI_HIDDEN_WORDS, DEFAULT_CIVITAI_SAFE_RATING } from '@weightroom/core'
import { createClient, type WeightroomClient } from '@weightroom/client'
import { useConfiguration, useHealth, WeightroomProvider } from '@weightroom/react'
import {
  BLUR_NSFW_KEY,
  cn,
  ContentPolicyProvider,
  HIDDEN_WORDS_KEY,
  KeyStatus,
  type OpenTabHandler,
  OpenTabProvider,
  SAFE_RATING_KEY,
  Switch,
  useContentPolicy,
  usePersistentScroll,
  usePersistentState,
  type ViewRoute,
  ViewRouteProvider,
} from '@weightroom/ui'
import {
  AiProvidersPanel,
  DownloadsPanel,
  LibraryView,
  ModelBrowser,
  StorageView,
  TargetsView,
  ViewsView,
} from '@weightroom/ui/connected'
import { LoaderCircle, TriangleAlert } from 'lucide-react'
import { type ComponentProps, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { InfoLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { usePluginHost, usePluginHostSelector, usePluginRemembered } from '~/lib/plugins/host/context'
import { workspaceQuery } from '~/lib/workspace'
import { weightroomSignInQuery } from '~/plugins/model-library/client/api'
import {
  FIND_KEY,
  findHash,
  modelTabOf,
  modelTabPath,
  ROUTE_KEY,
  routeHash,
  useWeightroomPage,
  WEIGHTROOM_PAGES,
  type WeightroomPageId,
} from '~/plugins/model-library/client/state/page-context'

/** Centered status notice shown while the local Model Library service is connecting or unreachable. */
function FrameMessage(props: Omit<ComponentProps<typeof InfoLine>, 'className'>) {
  return <InfoLine {...props} className="h-full min-h-0" />
}

/** Strips `#/<section>` or `/<section>` prefix from a Model Library route so ViewRoute gets the section-relative route. */
function sectionSubRoute(full: string, section: string): string {
  const cleaned = full.replace(/^#/, '')
  const prefix = `/${section}`
  if (cleaned === prefix) return ''
  if (cleaned.startsWith(`${prefix}/`)) return cleaned.slice(prefix.length + 1)
  if (cleaned.startsWith(`${prefix}?`)) return cleaned.slice(prefix.length)
  return cleaned.replace(/^\/+/, '')
}

/** Authenticates this browser session with the local Model Library API over same-origin cookies and exposes a shared client. */
function useModelLibraryClient() {
  const [attempt, setAttempt] = useState(0)
  const sessionKey = useMemo(() => `session-${attempt}`, [attempt])
  const signIn = useQuery(weightroomSignInQuery(sessionKey))
  const [ready, setReady] = useState(false)
  const [authError, setAuthError] = useState<string | null>(null)
  const reauthing = useRef(false)

  useEffect(() => {
    const url = signIn.data
    if (!url) return
    let cancelled = false
    setAuthError(null)
    fetch(url, { credentials: 'same-origin', headers: { accept: 'application/json' } })
      .then((res) => {
        if (cancelled) return
        if (!res.ok) throw new Error(`Model Library sign-in failed (HTTP ${res.status}).`)
        reauthing.current = false
        setReady(true)
      })
      .catch((cause) => {
        if (cancelled) return
        reauthing.current = false
        setReady(false)
        setAuthError(cause instanceof Error ? cause.message : 'Model Library sign-in failed.')
      })
    return () => { cancelled = true }
  }, [signIn.data])

  const retry = useCallback(() => {
    setReady(false)
    setAuthError(null)
    setAttempt((n) => n + 1)
  }, [])

  const client = useMemo<WeightroomClient>(() => {
    const authedFetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const response = await fetch(input, init)
      if (response.status === 401 && !reauthing.current) {
        reauthing.current = true
        setReady(false)
        setAttempt((n) => n + 1)
      }
      return response
    }
    return createClient({ baseUrl: '/weightroom', fetch: authedFetch })
  }, [])

  return {
    client,
    ready,
    loading: !ready && !signIn.isError && !authError,
    error: signIn.isError ? signIn.error.message : authError,
    retry,
  }
}

/** Syncs workspace NSFW policy and the server's configured ceiling directly into the native Model Library tree. */
function UnifiedContentPolicy({ blurNsfw, children }: { blurNsfw: boolean; children: ReactNode }) {
  const workspaceNsfw = Boolean(useQuery(workspaceQuery).data?.settings.nsfw)
  const configured = useConfiguration().data
  const allowNsfw = workspaceNsfw && configured?.nsfw?.allowed !== false
  const value = useMemo(() => ({ allowNsfw, blurNsfw: !allowNsfw || blurNsfw }), [allowNsfw, blurNsfw])
  return <ContentPolicyProvider value={value}>{children}</ContentPolicyProvider>
}

function SafeRatingSetting() {
  const [rating, setRating] = usePersistentState<CivitaiSafeRating>(SAFE_RATING_KEY, DEFAULT_CIVITAI_SAFE_RATING)
  const [words, setWords] = usePersistentState<string[]>(HIDDEN_WORDS_KEY, DEFAULT_CIVITAI_HIDDEN_WORDS)
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-ui">With NSFW off, show Civitai models rated up to</span>
      <div role="radiogroup" aria-label="Safe rating" className="flex w-fit gap-1 rounded-md border border-border bg-muted/40 p-1">
        {CIVITAI_SAFE_RATINGS.map((option) => (
          <button
            key={option.id}
            type="button"
            role="radio"
            aria-checked={rating === option.id}
            onClick={() => setRating(option.id)}
            className={cn(
              'rounded px-2.5 py-1 text-small',
              rating === option.id ? 'bg-background font-medium text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {option.label}
          </button>
        ))}
      </div>
      <p className="text-small text-muted-foreground">
        Judged by Civitai&apos;s rating of each model, not the creator&apos;s NSFW flag (many adult models leave it off). &ldquo;Creator flag only&rdquo; shows everything not flagged.
      </p>
      <label className="mt-2 flex flex-col gap-1.5 text-ui">
        Also hide models whose name or tags contain
        <input
          defaultValue={words.join(', ')}
          onBlur={(event) => setWords(event.target.value.split(',').map((word) => word.trim()).filter(Boolean))}
          className="h-8 rounded-md border border-input bg-background px-2 text-small"
        />
      </label>
      <p className="text-small text-muted-foreground">
        Comma-separated, any case. Catches what Civitai rates safe but you still do not want; leave empty to rely on the rating alone.
      </p>
    </div>
  )
}

function BlurSetting({ blur, setBlur }: { blur: boolean; setBlur: (blur: boolean) => void }) {
  const { allowNsfw } = useContentPolicy()
  return (
    <div className="flex flex-col gap-1">
      <label className={cn('flex items-center gap-2 text-ui', !allowNsfw && 'text-muted-foreground')}>
        <Switch checked={allowNsfw ? blur : true} disabled={!allowNsfw} onCheckedChange={setBlur} />Blur NSFW images
      </label>
      <p className="text-small text-muted-foreground">
        {allowNsfw ? 'Off: NSFW images show without a click to reveal.' : 'NSFW images always blur while NSFW is off.'}
      </p>
    </div>
  )
}

function ModelLibrarySettings({ blur, setBlur }: { blur: boolean; setBlur: (blur: boolean) => void }) {
  const health = useHealth()
  const { allowNsfw } = useContentPolicy()
  const scrollRef = usePersistentScroll('settings', { ready: health.isSuccess })
  if (!health.data) return null
  return (
    <div ref={scrollRef} className="flex max-w-xl flex-col gap-3">
      <h2 className="text-base font-semibold">Status</h2>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-ui">
        <dt className="text-muted-foreground">Version</dt><dd>{health.data.version} (API v{health.data.api})</dd>
        <dt className="text-muted-foreground">Library home</dt><dd className="font-mono text-small">{health.data.home}</dd>
        <dt className="text-muted-foreground">Models</dt><dd>{health.data.models}</dd>
        <dt className="text-muted-foreground">Jobs</dt><dd>{health.data.jobs.running} running, {health.data.jobs.queued} queued</dd>
      </dl>
      <KeyStatus keys={health.data.keys} />
      <h2 className="mt-3 text-base font-semibold">Content</h2>
      <p className="text-ui text-muted-foreground">
        NSFW controls are {allowNsfw ? 'shown' : 'hidden'}, controlled by this workspace&apos;s Settings › Workspace › Allow NSFW.
      </p>
      <BlurSetting blur={blur} setBlur={setBlur} />
      <SafeRatingSetting />
      <AiProvidersPanel className="mt-3 flex flex-col" />
    </div>
  )
}

function ModelLibraryShell({
  activePage,
  onSelectPage,
  viewRoute,
  blur,
  setBlur,
}: {
  activePage: WeightroomPageId
  onSelectPage: (page: WeightroomPageId) => void
  viewRoute: ViewRoute
  blur: boolean
  setBlur: (blur: boolean) => void
}) {
  const health = useHealth()
  const title = WEIGHTROOM_PAGES.find((entry) => entry.id === activePage)?.label ?? 'Model Library'
  return (
    <div className="flex size-full min-h-0 flex-col bg-background text-foreground">
      <header className="flex shrink-0 items-center justify-between gap-3 border-b border-border px-4 py-2.5">
        <h1 className="text-ui font-medium">{title}</h1>
        <div className="flex items-center gap-2.5">
          {health.data ? <KeyStatus keys={health.data.keys} /> : null}
        </div>
      </header>
      <main className="min-h-0 min-w-0 flex-1 overflow-y-auto p-4">
        <ViewRouteProvider value={viewRoute}>
          {activePage === 'browse' ? <ModelBrowser onOpenLibrary={() => onSelectPage('library')} />
            : activePage === 'library' ? <LibraryView />
            : activePage === 'storage' ? <StorageView onOpenLibrary={() => onSelectPage('library')} />
            : activePage === 'downloads' ? <DownloadsPanel onOpenLibrary={() => onSelectPage('library')} />
            : activePage === 'views' ? <ViewsView />
            : activePage === 'targets' ? <TargetsView />
            : <ModelLibrarySettings blur={blur} setBlur={setBlur} />}
        </ViewRouteProvider>
      </main>
    </div>
  )
}

/**
 * The unified native `/models` & `/models/tab` surface: renders the Model Library React views
 * directly inside AIStudio with shared theme tokens, shared React Query cache, direct workspace
 * NSFW policy, and native AIStudio tab integration (no iframe).
 */
export function WeightroomFrame() {
  const { page, setPage } = useWeightroomPage()
  const host = usePluginHost()
  const location = usePluginHostSelector((state) => state.location)
  const modelTab = modelTabOf(location)
  const [find, setFind] = usePluginRemembered(FIND_KEY)
  const [route, setRoute] = usePluginRemembered(ROUTE_KEY)
  const [blur, setBlur] = usePersistentState<boolean>(BLUR_NSFW_KEY, true)
  const [subRoutes, setSubRoutes] = useState<Partial<Record<WeightroomPageId, { route: string; canonical: boolean }>>>({})
  const session = useModelLibraryClient()

  // Apply one-shot "find models" or deep Browse links from other plugins directly into Browse's route.
  useEffect(() => {
    if (modelTab) return
    const found = find ? findHash(find) : route ? routeHash(route) : null
    if (!found) return
    const nextRoute = sectionSubRoute(found, 'browse')
    setSubRoutes((prev) => ({ ...prev, browse: { route: nextRoute, canonical: true } }))
    if (find) setFind('')
    if (route) setRoute('')
  }, [find, route, modelTab, setFind, setRoute])

  const activePage: WeightroomPageId = modelTab ? 'browse' : page

  const openTabHandler = useMemo<OpenTabHandler>(() => ({
    openTab: (targetRoute, title) => {
      const path = modelTabPath(targetRoute, title)
      if (path) void host.tabs.open(path, { keep: true })
    },
    linkForRoute: (targetRoute) => {
      const path = modelTabPath(targetRoute, '')
      return path ? `${window.location.origin}${path}` : `${window.location.origin}/models`
    },
  }), [host])

  const viewRoute = useMemo<ViewRoute>(() => {
    if (modelTab) {
      return {
        route: sectionSubRoute(modelTab.route, 'browse'),
        canonical: true,
        navigate: (nextRoute) => {
          const full = nextRoute ? `/browse/${nextRoute.replace(/^\/+/, '')}` : '/browse'
          const path = modelTabPath(full, modelTab.title)
          if (path) void host.navigation.open(path)
          else {
            setSubRoutes((prev) => ({ ...prev, browse: { route: nextRoute, canonical: true } }))
            setPage('browse')
            void host.navigation.open('/models')
          }
        },
      }
    }
    const current = subRoutes[activePage] ?? { route: '', canonical: false }
    return {
      route: current.route,
      canonical: current.canonical,
      navigate: (nextRoute) => {
        setSubRoutes((prev) => ({ ...prev, [activePage]: { route: nextRoute, canonical: true } }))
      },
    }
  }, [modelTab, activePage, subRoutes, host, setPage])

  if (session.loading) return <FrameMessage icon={<LoaderCircle className="size-5 animate-spin" />}>Connecting to Model Library…</FrameMessage>
  if (session.error) {
    return (
      <FrameMessage
        icon={<TriangleAlert className="size-5" />}
        action={<Button size="sm" variant="outline" onClick={session.retry}>Retry</Button>}
      >
        {session.error}
      </FrameMessage>
    )
  }

  return (
    <WeightroomProvider client={session.client}>
      <UnifiedContentPolicy blurNsfw={blur}>
        <OpenTabProvider value={openTabHandler}>
          <ModelLibraryShell
            key={modelTab ? `tab:${modelTab.route}` : activePage}
            activePage={activePage}
            onSelectPage={(next) => {
              setPage(next)
              void host.navigation.open('/models')
            }}
            viewRoute={viewRoute}
            blur={blur}
            setBlur={setBlur}
          />
        </OpenTabProvider>
      </UnifiedContentPolicy>
    </WeightroomProvider>
  )
}

/**
 * Embedded Model Library browser for another plugin's live view (e.g. an agent's model scout
 * following Browse locations live) — rendered natively without an iframe.
 */
export function LiveWeightroomFrame({ route }: { route: string | null }) {
  const [blur] = usePersistentState<boolean>(BLUR_NSFW_KEY, true)
  const [localRoute, setLocalRoute] = useState<string>('')
  const session = useModelLibraryClient()

  useEffect(() => {
    const hash = route ? routeHash(route) : null
    if (hash) setLocalRoute(sectionSubRoute(hash, 'browse'))
  }, [route])

  const viewRoute = useMemo<ViewRoute>(() => ({
    route: localRoute,
    canonical: Boolean(localRoute),
    navigate: (nextRoute) => setLocalRoute(nextRoute),
  }), [localRoute])

  if (session.loading) return <FrameMessage icon={<LoaderCircle className="size-5 animate-spin" />}>Connecting to Model Library…</FrameMessage>
  if (session.error) {
    return (
      <FrameMessage
        icon={<TriangleAlert className="size-5" />}
        action={<Button size="sm" variant="outline" onClick={session.retry}>Retry</Button>}
      >
        {session.error}
      </FrameMessage>
    )
  }

  return (
    <WeightroomProvider client={session.client}>
      <UnifiedContentPolicy blurNsfw={blur}>
        <div className="size-full min-h-0 overflow-y-auto bg-background p-4 text-foreground">
          <ViewRouteProvider value={viewRoute}>
            <ModelBrowser />
          </ViewRouteProvider>
        </div>
      </UnifiedContentPolicy>
    </WeightroomProvider>
  )
}
