/**
 * The shared 3D viewer's props (the Characters studio's contract). A layer is one GLB, or one named node of a GLB when its URL ends
 * in `#node=<name>` (several layers then share one loaded file).
 */

export interface ViewerLayer {
  id: string
  label: string
  url: string
  visible: boolean
  opacity: number
  shading: 'clay' | 'color' | 'vertex' | 'wire'
  tint?: string
}

export interface ViewerStatus {
  loading: { id: string; fraction: number | null }[]
  errors: { id: string; message: string }[]
  clips: string[]
  morphs: string[]
  triangles: number
}

export interface Viewer3DProps {
  layers: ViewerLayer[]
  /** t 0..1 across the ordered layers: each rises into view in turn. */
  grow?: { order: string[]; t: number } | null
  /** split 0..1 across the view, draggable. */
  compare?: { left: string; right: string; split: number } | null
  /** A glTF animation of a layer. */
  clip?: { name: string; playing: boolean; time?: number } | null
  morphs?: Record<string, number>
  preset?: 'front' | 'side' | 'back' | 'threeQuarter'
  lighting?: ViewerLighting
  onStatus?(status: ViewerStatus): void
  onCompareSplit?(split: number): void
  className?: string
}

export type ViewerLighting = 'studio' | 'dramatic' | 'daylight' | 'flat'

/** What a parent can ask of the viewer through `ref`. */
export interface Viewer3DHandle {
  /** A PNG of the current view. */
  capture(): Promise<Blob>
  /** Frames the visible layers. */
  fit(): void
}

export type ViewerPreset = NonNullable<Viewer3DProps['preset']>
