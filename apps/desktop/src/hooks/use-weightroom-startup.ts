import { useEffect, useRef, useState } from 'react'
import type { ConfigureWeightroomRequest, WeightroomSetupStatus } from '../../../../infrastructure/conductor/contracts/runtime-setup'
import type { SetupStatus } from '../../../../infrastructure/conductor/contracts/setup-status'

type LocalPhase = 'saving' | 'starting' | 'checking'
export type WeightroomStartupInput = {
  status: WeightroomSetupStatus | undefined
  request: ConfigureWeightroomRequest | null
  blocked: boolean
  configure(request: ConfigureWeightroomRequest): Promise<SetupStatus>
  start(): Promise<SetupStatus>
  refresh(): Promise<SetupStatus | undefined>
  accept(status: SetupStatus): void
  saved(request: ConfigureWeightroomRequest): void
}
const operationMessage: Record<NonNullable<WeightroomSetupStatus['operation']>['phase'], string> = {
  validating: 'Checking the model library location and credentials…',
  preparing: 'Preparing the Weightroom service…',
  stopping: 'Stopping Weightroom to apply the saved changes…',
  starting: 'Starting the Weightroom container. The first start may take a few minutes.',
  launching: 'Starting the model library…',
  checking: 'Checking model library readiness…',
}

/** The request and the observed service operation have one admission boundary, including slow responses. */
export function useWeightroomStartup(input: WeightroomStartupInput) {
  const latest = useRef(input)
  latest.current = input
  const admission = useRef(false)
  const generation = useRef(0)
  const [phase, setPhase] = useState<LocalPhase | null>(null)
  const [requestError, setRequestError] = useState<string | null>(null)
  useEffect(() => { generation.current++; return () => { generation.current++ } }, [])
  const { status, request } = input
  const changed = Boolean(request && (status?.home !== request.home.trim() || Object.values(request.credentials ?? {}).some((value) => value !== undefined)))
  const active = phase !== null || Boolean(status?.operation)
  const ready = Boolean(status?.ready && !changed)
  useEffect(() => { if (status?.operation || ready) setRequestError(null) }, [status?.operation, ready])
  const error = active ? null : requestError ?? (ready ? null : status?.error ?? null)
  const message = phase === 'saving' ? 'Saving the model library configuration…'
    : phase === 'checking' ? 'Checking whether Weightroom started…'
    : status?.operation ? operationMessage[status.operation.phase]
    : phase === 'starting' ? operationMessage.starting
    : ready ? `Weightroom is ready${status?.models !== null && status?.models !== undefined ? ` · ${status.models} installed models` : ''}.`
    : null
  const label = phase === 'saving' ? 'Saving…' : phase === 'checking' ? 'Checking status…' : active ? 'Starting Weightroom…'
    : ready ? 'Continue' : changed && status?.home ? 'Save changes and restart' : error ? 'Retry Weightroom' : 'Start Weightroom'

  async function start() {
    const current = latest.current
    if (admission.current || current.blocked || !current.request || !current.status || current.status.operation) return
    const needsSave = current.status.home !== current.request.home.trim() || Object.values(current.request.credentials ?? {}).some((value) => value !== undefined)
    if (current.status.ready && !needsSave) return
    admission.current = true
    const attempt = generation.current
    const live = () => attempt === generation.current
    let saved = !needsSave
    setRequestError(null)
    setPhase(needsSave ? 'saving' : 'starting')
    try {
      if (needsSave) {
        const result = await current.configure(current.request)
        if (!live()) return
        saved = true
        current.accept(result)
        current.saved(current.request)
        setPhase('starting')
      }
      const result = await current.start()
      if (live()) current.accept(result)
    } catch (cause) {
      if (!live()) return
      // A timed-out HTTP response does not prove that the service operation failed.
      setPhase('checking')
      let observed: SetupStatus | undefined
      try { observed = await current.refresh() } catch { /* Keep the original action error if status cannot be read. */ }
      if (!live()) return
      if (observed) current.accept(observed)
      if (!observed?.weightroom.operation && (!saved || !observed?.weightroom.ready)) setRequestError(cause instanceof Error ? cause.message : 'Weightroom could not be started. Refresh its status and retry.')
    } finally {
      admission.current = false
      if (live()) setPhase(null)
    }
  }
  return { start, active, ready, changed, error, message, label, elapsedMs: status?.operation?.elapsedMs ?? null, reset: () => setRequestError(null) }
}

export type WeightroomStartup = ReturnType<typeof useWeightroomStartup>
