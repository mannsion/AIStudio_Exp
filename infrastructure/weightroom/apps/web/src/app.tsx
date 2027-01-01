import {
  AiProvidersPanel, DownloadsPanel, LibraryView, ModelBrowser, StorageView, TargetsView, ViewsView,
} from '@weightroom/ui/connected'
import { cn, type ContentPolicy, ContentPolicyProvider, KeyStatus, readPersistentState, HIDDEN_WORDS_KEY, SAFE_RATING_KEY, Switch, useContentPolicy, usePersistentScroll, usePersistentState, type ViewRoute, ViewRouteProvider, writePersistentState, isFramed, SIGNED_OUT_MESSAGE } from '@weightroom/ui'
import { CIVITAI_SAFE_RATINGS, type CivitaiSafeRating, DEFAULT_CIVITAI_HIDDEN_WORDS, DEFAULT_CIVITAI_SAFE_RATING } from '@weightroom/core'
import { isWeightroomError, type WeightroomClient } from '@weightroom/client'
import { useConfiguration, useHealth, WeightroomProvider } from '@weightroom/react'
import { MutationCache, QueryCache, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import {
  Download, FolderTree, HardDrive, LibraryBig, LogIn, Moon, Search, Settings, Sun, Target as TargetIcon,
} from 'lucide-react'
import { type ReactNode, useEffect, useMemo, useState } from 'react'
import { go, type Place, readPlace } from './location.ts'
import { useContentPolicySource } from './policy.ts'
import { chooseTheme, readTheme, type ThemeMode } from './theme.ts'

const SECTIONS = [
  { id: 'browse', label: 'Browse', icon: Search },
  { id: 'library', label: 'Library', icon: LibraryBig },
  { id: 'storage', label: 'Storage', icon: HardDrive },
  { id: 'downloads', label: 'Downloads', icon: Download },
  { id: 'views', label: 'Views', icon: FolderTree },
  { id: 'targets', label: 'Targets', icon: TargetIcon },
  { id: 'settings', label: 'Settings', icon: Settings },
] as const

type SectionId = (typeof SECTIONS)[number]['id']

const SECTION_KEY = 'app.section'

function isSection(id: string): id is SectionId {
  return SECTIONS.some((section) => section.id === id)
}

/**
 * Where the app is: the hash (`#/<section>/<route>`), kept in step with history. A location
 * without a section (a fresh load, a login redirect) opens the section used last.
 */
function useAppLocation(): [Place & { section: SectionId }, (section: SectionId) => void, ViewRoute] {
  const [place, setPlace] = useState<Place>(() => {
    const current = readPlace()
    if (isSection(current.section)) return current
    const remembered = readPersistentState<string>(SECTION_KEY, 'browse')
    go(isSection(remembered) ? remembered : 'browse', '', { replace: true, canonical: false })
    return readPlace()
  })
  const section: SectionId = isSection(place.section) ? place.section : 'browse'

  useEffect(() => {
    const onChange = () => setPlace(readPlace())
    addEventListener('popstate', onChange)
    addEventListener('hashchange', onChange)
    return () => {
      removeEventListener('popstate', onChange)
      removeEventListener('hashchange', onChange)
    }
  }, [])

  useEffect(() => writePersistentState(SECTION_KEY, section), [section])

  const open = (id: SectionId) => {
    go(id, '', { canonical: false })
    setPlace(readPlace())
  }

  const viewRoute = useMemo<ViewRoute>(() => ({
    route: place.route,
    canonical: place.canonical,
    navigate: (route, options) => {
      go(section, route, { replace: options?.replace, canonical: true })
      setPlace(readPlace())
    },
  }), [section, place.route, place.canonical])

  return [{ ...place, section }, open, viewRoute]
}

/** The cap on Civitai results while NSFW is off: Civitai's own rating, since many adult models are not flagged NSFW by their creators. */
function SafeRatingSetting() {
  const [rating, setRating] = usePersistentState<CivitaiSafeRating>(SAFE_RATING_KEY, DEFAULT_CIVITAI_SAFE_RATING)
  const [words, setWords] = usePersistentState<string[]>(HIDDEN_WORDS_KEY, DEFAULT_CIVITAI_HIDDEN_WORDS)
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-ui">With NSFW off, show Civitai models rated up to</span>
      <div role="radiogroup" aria-label="Safe rating" className="flex w-fit gap-1 rounded-md border border-border bg-muted/40 p-1">
        {CIVITAI_SAFE_RATINGS.map((option) => (
          <button key={option.id} type="button" role="radio" aria-checked={rating === option.id} onClick={() => setRating(option.id)}
            className={cn('rounded px-2.5 py-1 text-small', rating === option.id ? 'bg-background font-medium text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground')}>{option.label}</button>
        ))}
      </div>
      <p className="text-small text-muted-foreground">Judged by Civitai's rating of each model, not the creator's NSFW flag (many adult models leave it off). "Creator flag only" shows everything not flagged.</p>
      <label className="mt-2 flex flex-col gap-1.5 text-ui">
        Also hide models whose name or tags contain
        <input defaultValue={words.join(', ')} onBlur={(event) => setWords(event.target.value.split(',').map((word) => word.trim()).filter(Boolean))}
          className="h-8 rounded-md border border-input bg-background px-2 text-small" />
      </label>
      <p className="text-small text-muted-foreground">Comma-separated, any case. Catches what Civitai rates safe but you still do not want; leave empty to rely on the rating alone.</p>
    </div>
  )
}

/** Whether NSFW images blur until clicked: a choice only while NSFW is allowed (after the host's ceiling); otherwise they always blur. */
function BlurSetting({ blur, setBlur }: { blur: boolean; setBlur: (blur: boolean) => void }) {
  const { allowNsfw } = useContentPolicy()
  return (
    <div className="flex flex-col gap-1">
      <label className={cn('flex items-center gap-2 text-ui', !allowNsfw && 'text-muted-foreground')}>
        <Switch checked={allowNsfw ? blur : true} disabled={!allowNsfw} onCheckedChange={setBlur} />Blur NSFW images
      </label>
      <p className="text-small text-muted-foreground">{allowNsfw ? 'Off: NSFW images show without a click to reveal.' : 'NSFW images always blur while NSFW is off.'}</p>
    </div>
  )
}

function SettingsSection({ allowNsfw, setAllowNsfw, blur, setBlur }: { allowNsfw: boolean; setAllowNsfw?: (allow: boolean) => void; blur: boolean; setBlur: (blur: boolean) => void }) {
  const health = useHealth()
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
      {setAllowNsfw
        ? <label className="flex items-center gap-2 text-ui"><Switch checked={allowNsfw} onCheckedChange={setAllowNsfw} />Show NSFW controls</label>
        : <p className="text-ui text-muted-foreground">NSFW controls are {allowNsfw ? 'shown' : 'hidden'}, set by the app showing weightroom (its workspace settings).</p>}
      <BlurSetting blur={blur} setBlur={setBlur} />
      <SafeRatingSetting />
      <AiProvidersPanel className="mt-3 flex flex-col" />
    </div>
  )
}

type ContentSource = ReturnType<typeof useContentPolicySource>

function Section({ id, onOpen, content }: { id: SectionId; onOpen: (id: SectionId) => void; content: ContentSource }) {
  switch (id) {
    case 'browse': return <ModelBrowser onOpenLibrary={() => onOpen('library')} />
    case 'library': return <LibraryView />
    case 'storage': return <StorageView onOpenLibrary={() => onOpen('library')} />
    case 'downloads': return <DownloadsPanel onOpenLibrary={() => onOpen('library')} />
    case 'views': return <ViewsView />
    case 'targets': return <TargetsView />
    case 'settings': return <SettingsSection allowNsfw={content.policy.allowNsfw} setAllowNsfw={content.setAllowNsfw} blur={content.blurSetting} setBlur={content.setBlurNsfw} />
  }
}

/** Shown whenever a query or mutation gets a 401 — no session cookie / expired session. */
function SignInScreen() {
  // framed by AIStudio: ask it for a fresh sign-in instead of showing the link text
  useEffect(() => { if (isFramed()) parent.postMessage({ type: SIGNED_OUT_MESSAGE }, location.origin) }, [])
  return (
    <div className="flex h-screen flex-col items-center justify-center gap-3 px-6 text-center">
      <LogIn className="size-8 text-muted-foreground" />
      <p className="text-ui font-medium">Sign-in required</p>
      <p className="max-w-sm text-small text-muted-foreground">
        Sign in with the link from <code className="rounded bg-muted px-1 py-0.5 font-mono">weightroom ui</code>, or
        open weightroom from AIStudio.
      </p>
    </div>
  )
}

function isUnauthorized(error: unknown): boolean {
  return isWeightroomError(error) && error.status === 401
}

/** Hash-only navigation (`#/library`, `#/browse/civitai/376130`, …) — never touches the document
 *  path, so this app works unmodified behind any reverse-proxy prefix or inside an iframe. */
function Shell({ content }: { content: ContentSource }) {
  // framed by a host (AIStudio's Models view) that has its own page list: show only the page
  const embedded = window.self !== window.top
  const [place, openSection, viewRoute] = useAppLocation()
  const section = place.section
  const [theme, setTheme] = useState<ThemeMode>(() => readTheme())
  const health = useHealth()

  const toggleTheme = () => {
    const next: ThemeMode = theme === 'dark' ? 'light' : 'dark'
    setTheme(next)
    chooseTheme(next)
  }

  return (
    <div className="flex h-screen">
      {!embedded && <nav className="flex w-48 shrink-0 flex-col gap-0.5 border-r border-border bg-card p-2">
        <p className="px-2 py-2 text-ui font-semibold">weightroom</p>
        {SECTIONS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => openSection(id)}
            className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-left text-ui transition-colors ${
              section === id ? 'bg-accent text-accent-foreground' : 'text-muted-foreground hover:bg-accent/50 hover:text-foreground'
            }`}
          >
            <Icon className="size-4" />
            {label}
          </button>
        ))}
      </nav>}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between gap-3 border-b border-border px-4 py-2.5">
          <h1 className="text-ui font-medium">{SECTIONS.find((s) => s.id === section)?.label}</h1>
          <div className="flex items-center gap-2.5">
            {health.data && <KeyStatus keys={health.data.keys} />}
            <button
              type="button"
              onClick={toggleTheme}
              aria-label="Toggle dark mode"
              className="rounded-md p-1.5 text-muted-foreground hover:bg-accent hover:text-accent-foreground"
            >
              {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </button>
          </div>
        </header>
        <main className="min-w-0 flex-1 overflow-y-auto p-4">
          <ViewRouteProvider value={viewRoute}>
            <Section key={section} id={section} onOpen={openSection} content={content} />
          </ViewRouteProvider>
        </main>
      </div>
    </div>
  )
}

export type AppProps = { client: WeightroomClient }

/**
 * A host's configuration (`PUT /api/configure`) is a ceiling on the content policy: when it disallows NSFW the NSFW
 * controls disappear, whatever this browser or the framing host allowed (the server enforces it either way).
 */
function ConfiguredContentPolicy({ policy, children }: { policy: ContentPolicy; children: ReactNode }) {
  const configured = useConfiguration().data
  const allowNsfw = policy.allowNsfw && configured?.nsfw?.allowed !== false
  // NSFW not allowed (here or by the host's configuration): images always blur
  const value = useMemo(() => ({ allowNsfw, blurNsfw: !allowNsfw || policy.blurNsfw }), [allowNsfw, policy.blurNsfw])
  return <ContentPolicyProvider value={value}>{children}</ContentPolicyProvider>
}

export function App({ client }: AppProps) {
  const [unauthorized, setUnauthorized] = useState(false)
  // Owned here (not left to WeightroomProvider's default) so a 401 on ANY query or
  // mutation — not just health — flips the whole app into the sign-in screen.
  const [queryClient] = useState(() =>
    new QueryClient({
      defaultOptions: { queries: { staleTime: 15_000, retry: 1 } },
      queryCache: new QueryCache({ onError: (error) => { if (isUnauthorized(error)) setUnauthorized(true) } }),
      mutationCache: new MutationCache({ onError: (error) => { if (isUnauthorized(error)) setUnauthorized(true) } }),
    })
  )

  const content = useContentPolicySource()

  return (
    <QueryClientProvider client={queryClient}>
      <WeightroomProvider client={client}>
        <ConfiguredContentPolicy policy={content.policy}>
          {unauthorized ? <SignInScreen /> : <Shell content={content} />}
        </ConfiguredContentPolicy>
      </WeightroomProvider>
    </QueryClientProvider>
  )
}
