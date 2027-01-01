import { useEffect, useRef } from 'react'
import { spatial, type Trace } from '~/plugins/model-studio/domain/trace'
import { heat, stretch } from './levels'

/** The render with a LoRA's spatial push painted over it: the sum over the picked blocks in one step bucket, as heat (stretched levels, see levels.ts). */
export function PushOverlay({ src, trace, lora, block0, block1, bucket, alt }: {
  src: string; trace: Trace; lora: number; block0: number; block1: number; bucket: number; alt: string
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [gy, gx] = trace.header.grid
  useEffect(() => {
    const element = canvas.current
    const context = element?.getContext('2d')
    if (!element || !context || !trace.spatial) return
    const sums = new Float32Array(gy * gx)
    const blocks = trace.spatial.shape[1]
    for (let block = block0; block <= Math.min(block1, blocks - 1); block++) {
      const cells = spatial(trace, lora, block, bucket)
      for (let i = 0; i < sums.length; i++) sums[i] += cells[i]
    }
    // stretched levels in a heat ramp, faint where it pushes little, so the hot spots read over the picture
    const level = stretch(sums)
    const image = context.createImageData(gx, gy)
    for (let i = 0; i < sums.length; i++) {
      const t = level(sums[i])
      const [r, g, b] = heat(t)
      image.data[i * 4] = r; image.data[i * 4 + 1] = g; image.data[i * 4 + 2] = b
      image.data[i * 4 + 3] = Math.round(30 + 200 * t)
    }
    context.putImageData(image, 0, 0)
  }, [trace, lora, block0, block1, bucket, gx, gy])
  return <div className="relative w-fit max-w-full">
    <img src={src} alt={alt} className="block h-auto max-h-[28rem] w-auto max-w-full rounded border border-border" />
    <canvas ref={canvas} width={gx} height={gy} aria-hidden className="pointer-events-none absolute inset-0 size-full rounded mix-blend-normal" style={{ imageRendering: 'auto' }} />
  </div>
}

/** One block's spatial map alone (the component inspector), without the picture. */
export function SpatialMap({ trace, lora, block, bucket }: { trace: Trace; lora: number; block: number; bucket: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [gy, gx] = trace.header.grid
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context || !trace.spatial) return
    const cells = spatial(trace, lora, block, bucket)
    const level = stretch(cells)
    const image = context.createImageData(gx, gy)
    for (let i = 0; i < cells.length; i++) {
      const [r, g, b] = heat(level(cells[i]))
      image.data[i * 4] = r; image.data[i * 4 + 1] = g; image.data[i * 4 + 2] = b; image.data[i * 4 + 3] = 255
    }
    context.putImageData(image, 0, 0)
  }, [trace, lora, block, bucket, gx, gy])
  return <canvas ref={canvas} width={gx} height={gy} aria-label="Spatial push" className="size-24 rounded border border-border bg-muted" style={{ imageRendering: 'pixelated' }} />
}
