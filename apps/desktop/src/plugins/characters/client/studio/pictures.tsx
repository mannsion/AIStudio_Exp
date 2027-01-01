import { useCallback, useState } from 'react'
import { openPictureWindow, PictureViewer, pictureWindowSize } from '~/components/pictures/viewer'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'

export type Shown = { src: string; title: string; subtitle?: string }

/** A set of pictures in the shared viewer, ← → through them. */
function Pictures({ items, start }: { items: readonly Shown[]; start: number }) {
  const [index, setIndex] = useState(start)
  const item = items[index] ?? items[0]!
  return <PictureViewer src={item.src} metadata={null} title={item.title} subtitle={item.subtitle} details={false} drag={null}
    steps={items.length > 1 ? {
      index, total: items.length,
      previous: index > 0 ? () => setIndex(index - 1) : undefined,
      next: index < items.length - 1 ? () => setIndex(index + 1) : undefined,
    } : undefined} />
}

/** Opens pictures large in a floating window (one window for the studio's pictures). */
export function useOpenPictures() {
  const host = usePluginHost()
  const policies = usePolicies()
  return useCallback((items: readonly Shown[], start = 0) => {
    if (!items.length) return
    openPictureWindow(host, {
      id: 'characters-picture', group: 'characters-picture', title: items[start]?.title ?? 'Picture', size: pictureWindowSize(policies),
      content: <Pictures key={`${items[start]?.src}`} items={items} start={start} />,
    })
  }, [host, policies])
}
