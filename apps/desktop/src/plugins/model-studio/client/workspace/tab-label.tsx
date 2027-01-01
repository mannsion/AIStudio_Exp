import { useQuery } from '@tanstack/react-query'
import { lineById } from '~/lib/image-inference/lines'
import { defineTabLabel } from '~/lib/plugins/tab-label'
import { forgeLibraryQuery, forgeSessionsQuery } from '../api'
import { MERGE_ARCHITECTURES } from '~/plugins/model-studio/domain/merge/architectures'
import { mergeLibraryQuery } from '../merge/api'
import { useForgeLines } from '../library/hooks'

/** The route without its query string or trailing slash. */
const routeOf = (path: string) => path.split('?')[0]!.replace(/\/$/, '')

/** The id a path's pattern captures (decoded), or null when the path is not that route. */
const idOf = (pattern: RegExp) => (path: string) => {
  const match = pattern.exec(routeOf(path))?.[1]
  return match ? decodeURIComponent(match) : null
}

/** A center tab's label: Model Studio, Merge Exp and its experiments, a line, folder or session by name. */
export const StudioTabLabel = defineTabLabel([
  { match: (path) => routeOf(path) === '/studio/merge' ? new URLSearchParams(path.split('?')[1] ?? '').get('engine') ?? '' : null,
    useName: (engine) => engine ? `${MERGE_ARCHITECTURES[engine as keyof typeof MERGE_ARCHITECTURES]?.label ?? engine} merges` : undefined, fallback: 'Merge Exp' },
  { match: idOf(/^\/studio\/merge\/([^/]+)$/), useName: (id) => useQuery(mergeLibraryQuery).data?.experiments.find((item) => item.id === id)?.name, fallback: 'Merge experiment' },
  { match: idOf(/^\/studio\/lora\/lines\/([^/]+)$/), useName: (id) => lineById(useForgeLines().lines, id)?.short, fallback: 'Engine line' },
  { match: idOf(/^\/studio\/lora\/folders\/([^/]+)$/), useName: (id) => useQuery(forgeLibraryQuery).data?.folders.find((item) => item.id === id)?.name, fallback: 'Folder' },
  { match: idOf(/^\/studio\/lora\/([^/]+)$/), useName: (id) => useQuery(forgeSessionsQuery).data?.find((item) => item.id === id)?.name, fallback: 'Forge session' },
], 'Model Studio')
