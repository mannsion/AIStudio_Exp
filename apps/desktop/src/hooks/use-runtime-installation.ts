import { useEffect, useRef, useState } from 'react'
import type { SetupStatus } from '../../../../infrastructure/conductor/contracts/setup-status'

export type RuntimeInstallationInput = {
  status: SetupStatus | undefined
  available: boolean
  blocked: boolean
  install(): Promise<SetupStatus>
  refresh(): Promise<SetupStatus | undefined>
  accept(status: SetupStatus): void
}
type RequestPhase = 'starting' | 'checking'

/** Conductor owns installation and verification; observing it never starts or confirms work. */
export function useRuntimeInstallation(input: RuntimeInstallationInput) {
  const latest = useRef(input)
  latest.current = input
  const admission = useRef(false)
  const generation = useRef(0)
  const [phase, setPhase] = useState<RequestPhase | null>(null)
  const [requestError, setRequestError] = useState<string | null>(null)
  useEffect(() => { generation.current++; return () => { generation.current++ } }, [])
  const operation = input.status?.installOperation
  const running = operation?.state === 'running'
  const paused = operation?.state === 'paused'
  const active = phase !== null || running
  const error = active ? null : requestError ?? (operation?.state === 'failed' ? operation.error ?? operation.message : null)

  useEffect(() => {
    if (running || input.status?.ready) setRequestError(null)
  }, [running, input.status?.ready])

  async function start() {
    const current = latest.current
    if (admission.current || phase || current.blocked || !current.available || !current.status || current.status.ready || current.status.installOperation?.state === 'running') return
    admission.current = true
    const attempt = generation.current
    setRequestError(null)
    try {
      setPhase('starting')
      const result = await current.install()
      if (attempt === generation.current) current.accept(result)
    } catch (cause) {
      if (attempt !== generation.current) return
      setPhase('checking')
      let observed: SetupStatus | undefined
      try { observed = await current.refresh() } catch { /* Keep the action error when the latest status is unavailable. */ }
      if (attempt !== generation.current) return
      if (observed) current.accept(observed)
      if (observed?.installOperation?.state !== 'running' && observed?.installOperation?.state !== 'complete' && !observed?.ready) {
        setRequestError(cause instanceof Error ? cause.message : 'Runtime preparation failed. Refresh its status and retry.')
      }
    } finally {
      admission.current = false
      if (attempt === generation.current) setPhase(null)
    }
  }
  const message = phase === 'checking' ? 'Checking runtime preparation status…'
    : running || paused ? operation?.message ?? 'Preparation is paused.' : phase === 'starting' ? 'Starting runtime preparation…'
    : input.status?.ready ? 'The runtime is ready.' : null
  const label = phase === 'checking' ? 'Checking status…' : active ? 'Preparing runtime…'
    : paused ? 'Preparation paused' : input.status?.ready ? 'Runtime ready' : error ? 'Retry preparation' : 'Start services and verify'
  return { start, active, requestPending: phase !== null, paused, error, message, label, elapsedMs: operation?.elapsedMs ?? null,
    reset: () => setRequestError(null),
  }
}
export type RuntimeInstallation = ReturnType<typeof useRuntimeInstallation>
