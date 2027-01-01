import type { PictureRef } from '~/lib/pictures/types'

/**
 * Media records: what travels with a clip or an audio file, as `StoredPicture` does for pictures
 * (src/lib/pictures/types.ts). A plugin keeps a `StoredMedia` beside its clip; a copy into another place keeps it and adds a
 * lineage step. Scratch and the Library use it.
 */
export type MediaRef = { source: string; ref: string }

export type MediaLineage = { ref: MediaRef | PictureRef; label: string; how: 'copied' | 'cut' | 'rendered' | 'derived' | 'imported'; at: number }

export type ClipAnalysis = {
  frames: number; fps: number; seconds: number; width: number; height: number; audio: boolean
  /** loudness of the whole sound (EBU R128 integrated LUFS, true peak dBTP) and its silences (seconds) */
  sound: { lufs: number; peak: number; silences: [number, number][] } | null
  /** scene changes found in the picture (seconds) */
  cuts: number[]
}

export type AudioAnalysis = { seconds: number; lufs: number | null; peak: number | null; silences: [number, number][] }

export type StoredMedia = {
  origin: { by: 'generated' | 'cut' | 'rendered' | 'imported' | 'recorded'; label: string; at: number; filename?: string; sha256?: string }
  lineage: MediaLineage[]
  analysis?: { state: 'pending' | 'ready' | 'failed'; at: number; clip?: ClipAnalysis; audio?: AudioAnalysis; error?: string }
}

/** A clip or audio dragged between places: one MIME, the media's own handle and what it is. */
export const MEDIA_MIME = 'application/x-aistudio-media'
export type DraggedMedia = { ref: MediaRef; label: string; kind: 'video' | 'audio'; seconds: number | null; container?: string }
