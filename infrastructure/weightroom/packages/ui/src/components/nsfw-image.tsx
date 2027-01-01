import { Eye } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import { useContentPolicy } from '../lib/content-policy.tsx'
import { cn } from '../lib/utils.ts'

export type NsfwImageProps = {
  src: string
  alt: string
  /** the image's own NSFW level (Civitai scale: 1 none … 16+ explicit, or 0 unknown) */
  nsfwLevel: number
  /** blur when `nsfwLevel` is at or above this; the host reads the setting (search `nsfw` toggle, a library preference) */
  threshold: number
  /** the frame's classes; with `fit` "contain" the frame wraps the image */
  className?: string
  /**
   * "cover" (cards, thumbnails): the image fills the frame, cropped. "contain" (a model's main image): the whole image,
   * never upscaled, as large as `imageClassName` lets it be (its max height and width).
   */
  fit?: 'cover' | 'contain'
  imageClassName?: string
  /** false: a blurred image shows no reveal button (a thumbnail that opens the image where it can be revealed) */
  revealable?: boolean
  loading?: 'lazy' | 'eager'
  /** shown instead when the image cannot be loaded (gone from disk, a host that refuses it) */
  fallback?: ReactNode
}

/**
 * Blurs at or above `threshold` until clicked, unless the content policy turns the blur off (only while NSFW is
 * allowed). A reveal belongs to that one image: the next one blurs again. Never fetches or decodes anything the host
 * didn't already give it a URL for.
 */
export function NsfwImage({ src, alt, nsfwLevel, threshold, className, fit = 'cover', imageClassName, revealable = true, loading = 'lazy', fallback }: NsfwImageProps) {
  const { blurNsfw } = useContentPolicy()
  const [revealed, setRevealed] = useState<string | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  if (fallback && failed === src) return <div className={cn('relative overflow-hidden', className)}>{fallback}</div>
  const shouldBlur = blurNsfw && nsfwLevel >= threshold && revealed !== src
  return (
    <div className={cn('relative overflow-hidden', className)}>
      <img
        src={src}
        alt={shouldBlur ? '' : alt}
        loading={loading}
        decoding="async"
        onError={() => setFailed(src)}
        className={cn(
          'transition-[filter] duration-200',
          fit === 'cover' ? 'size-full object-cover' : 'block h-auto w-auto object-contain',
          imageClassName,
          shouldBlur && 'scale-105 blur-xl',
        )}
      />
      {shouldBlur && revealable && (
        <button
          type="button"
          onClick={() => setRevealed(src)}
          aria-label={`Reveal image (NSFW level ${nsfwLevel})`}
          className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-black/30 text-white"
        >
          <Eye className="size-5" />
          <span className="text-small font-medium">Click to reveal</span>
        </button>
      )}
    </div>
  )
}
