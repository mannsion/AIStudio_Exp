import type { IconName } from '~/components/tree/types'
import { usePluginRemembered } from '~/lib/plugins/host/context'

/** Weightroom's pages (its hash routes); the section's panel lists them, the framed UI shows them. */
export const WEIGHTROOM_PAGES = [
  { id: 'browse', label: 'Browse', icon: 'search' },
  { id: 'library', label: 'Library', icon: 'library' },
  { id: 'downloads', label: 'Downloads', icon: 'download' },
  { id: 'views', label: 'Views', icon: 'views' },
  { id: 'targets', label: 'Targets', icon: 'target' },
  { id: 'storage', label: 'Storage', icon: 'folder' },
  { id: 'settings', label: 'Settings', icon: 'settings' },
] as const satisfies readonly { id: string; label: string; icon: IconName }[]

export type WeightroomPageId = (typeof WEIGHTROOM_PAGES)[number]['id']

const PAGE_KEY = 'models.page'

export function isWeightroomPage(value: string): value is WeightroomPageId {
  return WEIGHTROOM_PAGES.some((page) => page.id === value)
}

/** The page chosen in the panel, shared with the /models route's frame; remembered across reloads with the app's UI state. */
export function useWeightroomPage(): { page: WeightroomPageId; setPage: (page: WeightroomPageId) => void } {
  const [value, setPage] = usePluginRemembered(PAGE_KEY)
  return { page: isWeightroomPage(value) ? value : WEIGHTROOM_PAGES[0].id, setPage }
}

/** A pending "find in Browse" (ModelLibraryFind as JSON) the frame shows once, then clears. */
export const FIND_KEY = 'models.find'

/** A pending Browse location (`civitai/376130`) the frame shows once, then clears. */
export const ROUTE_KEY = 'models.route'

/** Weightroom's hash for a Browse location; null for anything that is not one (only Civitai and Hub locations are). */
export function routeHash(route: string): string | null {
  return /^(civitai|hf)(\/[^?#\s]+|\?[^#\s]*)?$/.test(route) ? `#/browse/${route}` : null
}

/** Weightroom's hash for a find: Civitai results filtered to some families and kinds (an engine role's). */
export function findHash(value: string): string | null {
  try {
    const find = JSON.parse(value) as { families?: unknown; kinds?: unknown }
    if (!Array.isArray(find.families) && !Array.isArray(find.kinds)) return null
    const params = new URLSearchParams()
    for (const family of Array.isArray(find.families) ? find.families : []) params.append('family', String(family))
    for (const kind of Array.isArray(find.kinds) ? find.kinds : []) params.append('kind', String(kind))
    return `#/browse/civitai?${params.toString().replaceAll('%2F', '/')}`
  } catch {
    return null
  }
}

/** The path of a model opened in a tab of its own (Weightroom's "Open in new tab"); the route and the title live in its search, so every such tab has its own location. */
export const MODEL_TAB_PATH = '/models/tab'

const TAB_ROUTE = /^\/browse\/(civitai|hf)\/[^#\s]{1,300}$/

/** The tab path for a Weightroom hash route (without the `#`, e.g. `/browse/civitai/376130?standalone=1`) and a title; null for anything that is not a model's page. */
export function modelTabPath(route: unknown, title: unknown): string | null {
  if (typeof route !== 'string' || !TAB_ROUTE.test(route)) return null
  const name = typeof title === 'string' ? title.trim().slice(0, 200) : ''
  return `${MODEL_TAB_PATH}?${new URLSearchParams({ route, title: name })}`
}

/** What a model tab shows: its Weightroom hash route and full title; null when the location is not a model tab. */
export function modelTabOf(location: { pathname: string; search: string }): { route: string; title: string } | null {
  if (location.pathname !== MODEL_TAB_PATH) return null
  const params = new URLSearchParams(location.search)
  const route = params.get('route')
  return route && TAB_ROUTE.test(route) ? { route, title: params.get('title') ?? '' } : null
}

/** A tab's title shortened for display; the full title stays in its tooltip. */
export function compactTabTitle(title: string, max = 24): string {
  const text = title.trim()
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text
}
