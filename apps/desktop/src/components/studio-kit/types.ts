import type { ReactElement, ReactNode } from 'react'
import type { MenuEntry } from '~/components/ui/action-menu'

/**
 * The studio kit: shared pieces the video pages are built from. One owner writes each component; every other screen uses it through these props only. All are memoized, take stable
 * callbacks, and change no state in move, drag, scroll or measure handlers (positions go straight to the DOM).
 */

// ---- Players (src/components/studio-kit/synced-players.tsx) --------------------------------------------

export type PlayerSource = { id: string; url: string; label: string; poster?: string | null; frames?: number | null; fps?: number }
export type SyncedPlayersProps = {
  sources: PlayerSource[]
  /** one big player, two side by side, or a 2×2 grid; all share one transport */
  layout: 'one' | 'two' | 'four'
  /** J/K/L, Space and ←/→ frame steps while focused */
  keys?: boolean
  muted?: boolean
  onFrame?: (frame: number) => void
  /** a frame to seek to when it changes */
  seek?: number | null
}

/** A sequence of clip segments played as one (Stitch's preview): each from `in` to `out` of its source, crossfaded over `fade` frames into the next. */
export type SequencePlayerProps = {
  segments: { id: string; url: string; in: number; out: number; fade: number; gain: number }[]
  tracks?: { url: string; at: number; in: number; out: number; gain: number }[]
  fps: number
  onFrame?: (frame: number) => void
  seek?: number | null
}

// ---- Waveform (src/components/studio-kit/waveform.tsx) ---------------------------------------------------

export type WaveformProps = {
  /** an audio or video URL decoded in the browser (WebAudio), or a ready waveform picture */
  url: string
  picture?: string | null
  seconds: number
  height?: number
  /** a selected range in seconds, dragged to change */
  selection?: [number, number] | null
  onSelect?: (range: [number, number]) => void
  /** silences to shade (seconds) */
  silences?: [number, number][]
  playhead?: number | null
}

// ---- A drop slot that checks and explains (src/components/studio-kit/role-slot.tsx) -----------------------

export type RoleSlotProps = {
  label: string
  accepts: ('image' | 'video' | 'audio')[]
  value: { id: string; label: string; thumb?: string | null; name?: string | null } | null
  /** pool item ids or app pictures dropped */
  onDrop: (drop: TimelineDrop) => void
  onClear?: () => void
  onOpen?: () => void
  /** red: why it cannot take this; grey: what it will do */
  problem?: string | null
  note?: string | null
  target?: string
  compact?: boolean
  /** wraps a trigger button in a picker: the empty area and a "Choose another" button become its triggers */
  picker?: (trigger: ReactElement) => ReactElement
  /** the picture box's shape: `video` (16:9, the default: frames and clips), `portrait` (3:4, character sheet slots) or `square` */
  aspect?: 'video' | 'portrait' | 'square' | 'card'
  /** more actions for the slot (rename, remove…), in a "…" menu of its hover toolbar */
  menu?: MenuEntry[]
  /**
   * Files from the computer dropped on the slot (the ones that are a kind it `accepts`). When set, the slot takes OS files and lights
   * up while they hover; without it, files are refused as everywhere else.
   */
  onFiles?: (files: File[]) => void
  children?: ReactNode
}

// What a drop slot takes: items of a session, pictures or media by reference.
export type TimelineDrop = { kind: 'items'; ids: string[] } | { kind: 'pictures'; refs: { source: string; ref: string }[] } | { kind: 'media'; refs: { source: string; ref: string }[] }

// ---- Session shell (src/components/session-shell/session-shell.tsx) -------------------------------------------------

export type ShellArea = { id: string; label: string; group: string; badge?: string | null }
export type SessionShellProps = {
  title: ReactNode
  areas: ShellArea[]
  area: string
  onArea: (area: string) => void
  /** right end of the toolbar (queue chip, disk meter, /config, Bit's dock spot) */
  actions?: ReactNode
  /** the left rail (the pool); resizable and foldable, its width and fold remembered under `railKey` */
  rail?: ReactNode
  railKey: string
  children: ReactNode
}

/** The MIME pool items travel by inside the video pages (pictures also carry the app's PICTURE_MIME, so they drop anywhere in the app). */
export const VIDEO_ITEMS_MIME = 'application/x-aistudio-video-items'
export type DraggedItems = { session: string; ids: string[] }
