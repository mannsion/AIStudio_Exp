import { useQuery } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import { H3_FAST_EDGE, H3_FPS, H3_FULL_EDGE, H3_SECONDS, h3Frames, h3SecondsOf } from './h3'

/**
 * How long a clip the video engine's card runs well. H3 renders up to 15 s (362 frames), but on a 24 GB card clips past about
 * 345 frames hit a cliff (3 to 17 times slower); 328 frames (17·19+5, 13.67 s) is stable. A card with more memory runs H3's own
 * longest. The server reads the card (`server/video/limits.ts`); everything that sets a length clamps to it.
 */

/** The memory assumed when the video engine's card is not known. */
export const H3_DEFAULT_VRAM_GB = 24
/** The longest clip a 24 GB card runs well (17·19+5 frames). */
export const H3_FRAMES_24GB = 328

export type VideoLimits = { vramGb: number; maxFrames: number; maxSeconds: number }

/** The most frames a card with this much memory (GB) runs well: 328 up to 24 GB, H3's own longest (362) above. */
export function h3MaxFrames(vramGb: number): number {
  const memory = Number.isFinite(vramGb) && vramGb > 0 ? vramGb : H3_DEFAULT_VRAM_GB
  return memory <= 24.5 ? H3_FRAMES_24GB : h3Frames(H3_SECONDS.max)
}

/** The limits of a card with this much memory (GB). */
export function videoLimitsOf(vramGb: number): VideoLimits {
  const maxFrames = h3MaxFrames(vramGb)
  return { vramGb, maxFrames, maxSeconds: h3SecondsOf(maxFrames) }
}

/** The limits when the card is not known. */
export const DEFAULT_VIDEO_LIMITS: VideoLimits = videoLimitsOf(H3_DEFAULT_VRAM_GB)

/** A length in seconds as the page says it ("13.7 s"). */
export const secondsLabel = (seconds: number) => `${(Math.round(seconds * 10) / 10).toString()} s`

/** Why a length stops where it does, in plain words. */
export const limitsWhy = (limits: VideoLimits) => `This card runs up to ${secondsLabel(limits.maxSeconds)} well (${limits.maxFrames} frames at ${H3_FPS} fps); longer clips get much slower.`

/** The canvas long edge a choice names: Fast is 1216, Full 1344. */
export type CanvasChoice = 'fast' | 'full'
export const CANVAS_EDGE: Record<CanvasChoice, number> = { fast: H3_FAST_EDGE, full: H3_FULL_EDGE }

export const getVideoLimits = createServerFn({ method: 'GET' }).handler(async (): Promise<VideoLimits> => (await import('~/server/video/limits')).videoLimits())

/** The limits of the video engine's card (the 24 GB ones until the server answers). */
export function useVideoLimits(): VideoLimits {
  return useQuery({ queryKey: ['video-limits'], queryFn: () => getVideoLimits(), staleTime: 60_000, retry: false }).data ?? DEFAULT_VIDEO_LIMITS
}
