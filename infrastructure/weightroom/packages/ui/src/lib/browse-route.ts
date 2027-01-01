import type { CivitaiSort, SourceId } from '../../../core/src/types.ts'
import { TARGETS } from '../../../core/src/targets.ts'
import { FAMILIES } from '../../../core/src/families.ts'
import { KINDS } from '../../../core/src/kinds.ts'
import type { RouteCodec } from './navigation.ts'

/**
 * What a host asks Browse to find, optionally with search words and a sort, as an agent searched them: models of some
 * families and kinds in Weightroom's own vocabulary (`#/browse/civitai?family=krea2&kind=lora&q=armor`; each family with
 * its descendants), or the models for one role of a target (`?target=comfyui/krea2&role=model`, default role `model`).
 * The source sets its filters to it once, in its own terms, and the route goes back to plain results.
 */
export type BrowseFind = { target?: string; role?: string; families?: string[]; kinds?: string[]; q?: string; sort?: CivitaiSort }

const SORTS: readonly CivitaiSort[] = ['Highest Rated', 'Most Downloaded', 'Most Liked', 'Most Discussed', 'Most Collected', 'Most Images', 'Newest', 'Oldest']

/** Where Browse is: a source and, when a model is open, its id. No source: the one used last. */
export type BrowseLocation = {
  source?: SourceId
  id?: string
  find?: BrowseFind
  /** a model opened in a tab of its own (`?standalone=1`): no results sit behind it, so its header offers Browse instead of Back to results */
  standalone?: boolean
}

function parseFind(query: string): BrowseFind | undefined {
  const params = new URLSearchParams(query)
  const q = params.get('q')?.trim().slice(0, 200)
  const sort = SORTS.find((item) => item === params.get('sort'))
  const extra = { ...(q ? { q } : {}), ...(sort ? { sort } : {}) }
  const families = params.getAll('family').filter((id) => FAMILIES.some((family) => family.id === id))
  const kinds = params.getAll('kind').filter((id) => KINDS.some((kind) => kind.id === id))
  if (families.length || kinds.length) return { ...(families.length ? { families } : {}), ...(kinds.length ? { kinds } : {}), ...extra }
  const target = TARGETS.find((item) => item.id === params.get('target'))
  if (!target) return undefined
  const role = params.get('role')
  return { target: target.id, ...(role && target.accepts.some((rule) => rule.role === role) ? { role } : {}), ...extra }
}

function formatFind(find: BrowseFind | undefined): string {
  if (!find) return ''
  const params = new URLSearchParams()
  for (const family of find.families ?? []) params.append('family', family)
  for (const kind of find.kinds ?? []) params.append('kind', kind)
  if (!find.families?.length && !find.kinds?.length && find.target) {
    params.set('target', find.target)
    if (find.role) params.set('role', find.role)
  }
  if (find.q) params.set('q', find.q)
  if (find.sort) params.set('sort', find.sort)
  const text = params.toString()
  return text ? `?${text.replaceAll('%2F', '/')}` : ''
}

export function browseRoute(sources: readonly SourceId[]): RouteCodec<BrowseLocation> {
  const isSource = (value: string | undefined): value is SourceId => sources.includes(value as SourceId)
  return {
    // a model in a tab of its own is that tab's, not where Browse was left
    persist: (location) => location.standalone ? null : location,
    /** `civitai`, `civitai/376130`, `civitai/376130?standalone=1` (opened in its own tab), `hf/Comfy-Org/Qwen-Image-2.1` (the repo's own slash kept readable), `civitai?target=comfyui/krea2`; '' is the last source's results */
    format: (location) => location.source ? [location.source, ...(location.id ? location.id.split('/') : [])].map(encodeURIComponent).join('/') + (location.id ? (location.standalone ? '?standalone=1' : '') : formatFind(location.find)) : '',
    parse: (route) => {
      const [path, query = ''] = route.split('?', 2)
      const [source, ...id] = path.split('/').filter(Boolean).map(decodeURIComponent)
      if (!isSource(source)) return {}
      if (id.length > 0) return { source, id: id.join('/'), ...(new URLSearchParams(query).get('standalone') === '1' ? { standalone: true } : {}) }
      const find = parseFind(query)
      return find ? { source, find } : { source }
    },
  }
}
