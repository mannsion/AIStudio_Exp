import { Box } from 'lucide-react'
import { lazy, Suspense, useCallback, useMemo, useState } from 'react'
import { pictureWindowSize } from '~/components/pictures/viewer'
import { ToggleChip } from '~/components/ui/badge'
import type { ViewerLayer } from '~/components/viewer3d'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'

const Viewer3D = lazy(() => import('~/components/viewer3d').then((module) => ({ default: module.Viewer3D })))

/** One kept mesh file to look at by itself: its URL, what it is, and where it came from. */
export type ShownMesh = { url: string; title: string; subtitle?: string }

type Shading = ViewerLayer['shading']
const SHADINGS: { id: Shading; label: string; title: string }[] = [
  { id: 'clay', label: 'Clay', title: 'The shape alone' },
  { id: 'color', label: 'Colour', title: 'The file\'s own materials and textures' },
  { id: 'vertex', label: 'Vertex colours', title: 'The colours stored on its vertices' },
  { id: 'wire', label: 'Wire', title: 'Its triangles' },
]

/** A mesh by itself in the shared viewer, in the frame the file is in (a head sculpted in its own unit frame shows at that size). */
function Mesh({ item }: { item: ShownMesh }) {
  const [shading, setShading] = useState<Shading>('clay')
  const layers = useMemo<ViewerLayer[]>(() => [{ id: 'mesh', label: item.title, url: item.url, visible: true, opacity: 1, shading }], [item.url, item.title, shading])
  return <div className="flex h-full min-h-0 flex-col">
    <div className="flex shrink-0 flex-wrap items-center gap-1 border-b border-border px-2 py-1">
      {SHADINGS.map((option) => <ToggleChip key={option.id} active={shading === option.id} onClick={() => setShading(option.id)} title={option.title}>{option.label}</ToggleChip>)}
      {item.subtitle ? <span className="ml-auto min-w-0 truncate text-[11px] text-muted-foreground" title={item.subtitle}>{item.subtitle}</span> : null}
    </div>
    <div className="relative min-h-0 flex-1">
      <Suspense fallback={<p className="grid h-full place-items-center text-small text-muted-foreground">3D view is loading…</p>}>
        <Viewer3D layers={layers} preset="front" className="absolute inset-0" />
      </Suspense>
    </div>
  </div>
}

/**
 * Opens a kept mesh by itself in a floating viewer window (one window for the studio's meshes), so every mesh a run keeps can be
 * looked at, not only the ones a stage's layers show: the raw sculpt, the body's sculpt before the head was grafted, the head's own
 * sculpt, the guess the views were drawn over.
 */
export function useOpenMesh() {
  const host = usePluginHost()
  const policies = usePolicies()
  return useCallback((item: ShownMesh) => {
    const size = pictureWindowSize(policies)
    host.windows.open({
      id: 'characters-mesh', group: 'characters-mesh', title: item.title, icon: Box, content: <Mesh key={item.url} item={item} />,
      size: { width: size.width, height: size.height }, minSize: { width: size.minWidth, height: size.minHeight },
    })
  }, [host, policies])
}
