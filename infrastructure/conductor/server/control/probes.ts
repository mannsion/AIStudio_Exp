/** One FIFO concurrency limit shared by all probes of a controller or Docker adapter. */
export function createProbeLimiter(parallelism: number) {
  let active = 0
  const waiting: (() => void)[] = []
  return async function probe<T>(operation: () => Promise<T>): Promise<T> {
    if (active >= parallelism) await new Promise<void>((resolve) => waiting.push(resolve))
    else active++
    try { return await operation() } finally {
      const next = waiting.shift()
      if (next) next()
      else active--
    }
  }
}


export async function boundProbe<T>(operation: Promise<T>, timeoutMs: number, message: string, signal?: AbortSignal): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  let cancel = () => {}
  try { return await Promise.race([operation, new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(message)), timeoutMs)
    cancel = () => reject(signal?.reason ?? new Error('GPU verification was cancelled.'))
    signal?.addEventListener('abort', cancel, { once: true })
    if (signal?.aborted) cancel()
  })]) }
  finally { clearTimeout(timer); signal?.removeEventListener('abort', cancel) }
}
