import { type RefObject, useEffect, useState } from 'react'
import { readCanvasClear } from '~/lib/theme'

export type GpuStatus = 'pending' | 'unsupported' | 'ready' | 'error'

export function useWebGpuClear(
  canvasRef: RefObject<HTMLCanvasElement | null>,
): GpuStatus {
  const [status, setStatus] = useState<GpuStatus>('pending')

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    if (!('gpu' in navigator) || !navigator.gpu) {
      setStatus('unsupported')
      return
    }

    let stopped = false
    let frame = 0
    let context: GPUCanvasContext | null = null
    let device: GPUDevice | null = null

    const resize = () => {
      const dpr = Math.min(globalThis.devicePixelRatio || 1, 2)
      const width = Math.max(1, Math.floor(canvas.clientWidth * dpr))
      const height = Math.max(1, Math.floor(canvas.clientHeight * dpr))
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width
        canvas.height = height
      }
    }

    const draw = () => {
      if (stopped || !context || !device) return
      resize()
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: context.getCurrentTexture().createView(),
            clearValue: readCanvasClear(),
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      })
      pass.end()
      device.queue.submit([encoder.finish()])
      frame = requestAnimationFrame(draw)
    }

    const start = async () => {
      try {
        const adapter = await navigator.gpu.requestAdapter({
          powerPreference: 'high-performance',
        })
        if (!adapter || stopped) {
          setStatus('unsupported')
          return
        }
        device = await adapter.requestDevice()
        if (stopped) return
        context = canvas.getContext('webgpu')
        if (!context) {
          setStatus('unsupported')
          return
        }
        context.configure({
          device,
          format: navigator.gpu.getPreferredCanvasFormat(),
          alphaMode: 'opaque',
        })
        device.lost.then(() => {
          if (!stopped) start()
        })
        setStatus('ready')
        draw()
      } catch {
        if (!stopped) setStatus('error')
      }
    }

    const observer = new ResizeObserver(() => resize())
    observer.observe(canvas)
    start()

    return () => {
      stopped = true
      cancelAnimationFrame(frame)
      observer.disconnect()
      device?.destroy()
    }
  }, [canvasRef])

  return status
}
