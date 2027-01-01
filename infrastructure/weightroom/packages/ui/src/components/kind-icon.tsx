import {
  Aperture, AudioLines, Box, ChevronsUp, Eraser, Eye, Film, Frame, Hash, ImagePlus, Layers, type LucideIcon, Maximize2,
  MessageSquareText, Mic, Network, Package, Palette, Projector, Puzzle, Scan, ScanFace, Shapes, Smile, Sparkles, Type, UserRound,
  Waypoints, Zap,
} from 'lucide-react'
import type { Kind } from '../../../core/src/types.ts'
import { hueFor } from '../lib/hash.ts'
import { cn } from '../lib/utils.ts'

/** A glyph per kind (display only); a kind without one gets the generic package. */
const KIND_ICON: Partial<Record<Kind, LucideIcon>> = {
  checkpoint: Box, 'diffusion-model': Layers, lora: Sparkles, vae: Aperture, 'text-encoder': Type, 'clip-vision': Eye,
  controlnet: Waypoints, embedding: Hash, upscaler: Maximize2, ipadapter: ImagePlus, detector: Scan, segmentation: Shapes,
  hypernetwork: Network, 'style-model': Palette, gligen: Frame, photomaker: UserRound, 'motion-module': Film, 'vae-approx': Zap,
  'face-restore': Smile, 'face-analysis': ScanFace, 'background-removal': Eraser, 'audio-encoder': AudioLines, tts: Mic,
  'model-patch': Puzzle, 'latent-upscaler': ChevronsUp, llm: MessageSquareText, 'llm-projector': Projector,
}

export function KindIcon({ kind, className }: { kind: Kind | null; className?: string }) {
  const Icon = (kind && KIND_ICON[kind]) || Package
  return <Icon className={className} aria-hidden />
}

export type ModelPlaceholderProps = { kind: Kind | null; family: string | null; className?: string }

/**
 * What a card shows when a model has no image: its kind's glyph on its family's color (the same
 * hashed hue as `FamilyBadge`), so a page of placeholders still reads at a glance.
 */
export function ModelPlaceholder({ kind, family, className }: ModelPlaceholderProps) {
  const hue = family ? hueFor(family) : null
  const style = hue === null
    ? undefined
    : { background: `linear-gradient(135deg, hsl(${hue} 55% 50% / 0.22), hsl(${hue} 55% 50% / 0.06))`, color: `hsl(${hue} 50% 50%)` }
  return (
    <div className={cn('flex size-full items-center justify-center bg-muted text-muted-foreground', className)} style={style}>
      <KindIcon kind={kind} className="size-1/4 max-h-14 max-w-14 opacity-80" />
    </div>
  )
}
