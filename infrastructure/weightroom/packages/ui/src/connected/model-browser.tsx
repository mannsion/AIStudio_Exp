import { useEffect } from 'react'
import type { SourceId } from '../../../core/src/types.ts'
import { type BrowseLocation, browseRoute } from '../lib/browse-route.ts'
export type { BrowseFind } from '../lib/browse-route.ts'
import { useRoutedState } from '../lib/navigation.ts'
import { usePersistentState } from '../lib/persistent-state.ts'
import { SegmentedControl } from '../primitives/segmented-control.tsx'
import { SOURCE_MODULES } from '../sources/mod.ts'

export type ModelBrowserProps = {
  nsfwThreshold?: number
  /** the host shows its library view (switches section or tab); enables "Show in library" */
  onOpenLibrary?: () => void
  className?: string
}

export type { BrowseLocation }

const SOURCES = Object.keys(SOURCE_MODULES) as SourceId[]

function isSource(value: string | undefined): value is SourceId {
  return SOURCES.includes(value as SourceId)
}

/** The route of Browse: the source and the open model (`#/browse/hf/Comfy-Org/Qwen-Image-2.1`). */
export const BROWSE_ROUTE = browseRoute(SOURCES)

/**
 * Browse: a source switch over one browser per source (`sources/`), each with its own filters,
 * cards and detail, and each remembering everything on its own — search, filters, sort, scroll,
 * loaded pages and the open model (docs/design.md §10). The location (source and open model) is
 * the route: opening a model or switching source is a history entry; switching back to a source
 * shows the model it had open.
 */
export function ModelBrowser({ nsfwThreshold = 4, onOpenLibrary, className }: ModelBrowserProps) {
  const [lastSource, setLastSource] = usePersistentState<SourceId>('browse.source', 'civitai')
  const [location, setLocation] = useRoutedState<BrowseLocation>('browse.selected', {}, BROWSE_ROUTE)
  // each source's open model, so switching back to it shows what it had open
  const [openBySource, setOpenBySource] = usePersistentState<Partial<Record<SourceId, string>>>('browse.open', {})
  const source: SourceId = isSource(location.source) ? location.source : isSource(lastSource) ? lastSource : 'civitai'

  // a host's find link: the source's browser (a child, so its effect ran first) took the filters; leave plain results
  useEffect(() => {
    if (location.find) setLocation({ source }, { replace: true })
  }, [location.find]) // eslint-disable-line react-hooks/exhaustive-deps

  // the route moved (Back, Forward, a link): remember it as this source's place
  useEffect(() => {
    if (location.standalone) return
    if (location.source && location.source !== lastSource) setLastSource(location.source)
    if (location.source && openBySource[location.source] !== location.id) setOpenBySource((current) => ({ ...current, [location.source!]: location.id }))
  }, [location.source, location.id, location.standalone]) // eslint-disable-line react-hooks/exhaustive-deps

  const module = SOURCE_MODULES[source]
  const Browser = module.Browser
  const switchSource = (next: SourceId) => {
    if (next !== source) setLocation({ source: next, ...(openBySource[next] ? { id: openBySource[next] } : {}) })
  }

  return (
    <Browser
      key={source}
      openId={location.source === source ? location.id : undefined}
      find={location.source === source ? location.find : undefined}
      standalone={location.source === source && location.standalone ? true : undefined}
      onOpen={(id) => setLocation({ source, id })}
      onBack={() => setLocation({ source })}
      sourceSwitch={
        <SegmentedControl
          value={source}
          onChange={switchSource}
          options={SOURCES.map((id) => ({ value: id, label: SOURCE_MODULES[id].label }))}
        />
      }
      nsfwThreshold={nsfwThreshold}
      onOpenLibrary={onOpenLibrary}
      className={className}
    />
  )
}
