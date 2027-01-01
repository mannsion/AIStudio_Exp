import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import type { SetupStatus } from '../../../../infrastructure/conductor/contracts/setup-status'
import { discoverSetupGpus, installSetup, setupGpusQuery, setupStateQuery } from '~/lib/setup/api'
import { configureRuntimeServices, configureSetupWeightroom, startSetupWeightroom, restartRuntimeService } from '~/lib/setup/runtime-api'
import { credentialChange, emptyCredentialDraft, reconcileRuntimeDraft, runtimeConnections, missingLibraryCredentials, gpuSwapPair, swapGpuDevices, turnOffIncapableCpuServices, type CredentialDraft, type RuntimeDraft, type RuntimeDraftState, type RuntimeStep } from '~/lib/setup/runtime-draft'
import { settingsValuesEqual } from '~/lib/settings-engine/changes'
import { useWeightroomStartup } from './use-weightroom-startup'
import { useRuntimeInstallation } from './use-runtime-installation'
import { errorMessage } from '~/lib/format'


/** Runtime setup owns one draft across all three steps. Refreshes and Back navigation never reinitialize it. */
/** The GPU services setup edits: the required ones and those that can be turned off (the video engine). */
function gpuServices(status: { services: readonly { id: string; hardware?: unknown; allowedModes: readonly string[] }[]; requiredServices: readonly string[] }) {
  return status.services.filter((service) => service.hardware && (status.requiredServices.includes(service.id) || service.allowedModes.includes('disabled'))).map((service) => service.id)
}

export function useRuntimeSetup() {
  const queryClient = useQueryClient()
  const status = useQuery({ ...setupStateQuery, refetchOnWindowFocus: true })
  // A discovery in progress arrives as `gpu.inventory` events (setupGpusQuery applies them).
  const gpus = useQuery({ ...setupGpusQuery, enabled: Boolean(status.data?.weightroom.ready), retry: false })
  const [step, setStep] = useState<RuntimeStep | null>(null)
  const [draft, setDraft] = useState<RuntimeDraftState | null>(null)
  const [credentials, setCredentials] = useState<Record<string, CredentialDraft>>({})
  const [loadError, setLoadError] = useState<Error | null>(null)

  useEffect(() => {
    if (!status.data) return
    setDraft((previous) => reconcileRuntimeDraft(previous, status.data!))
    setStep((previous) => previous ?? (status.data!.stage === 'ready' ? 'weightroom' : status.data!.stage))
  }, [status.data])
  // A service on a CPU that cannot run it (and that may be turned off) is turned off in the draft, so Save works.
  const cpu = gpus.data?.cpu ?? null
  useEffect(() => {
    if (!status.data || !cpu) return
    setDraft((previous) => {
      const connections = previous ? turnOffIncapableCpuServices(previous.value.connections, status.data!.services, cpu) : null
      return previous && connections ? { ...previous, value: { ...previous.value, connections } } : previous
    })
  }, [cpu, draft, status.data])
  useEffect(() => { if (status.error) setLoadError(status.error); else if (status.isSuccess) setLoadError(null) }, [status.error, status.isSuccess])
  useEffect(() => { void queryClient.invalidateQueries({ queryKey: ['model-library'] }) }, [queryClient, status.data?.weightroom.home, status.data?.weightroom.models])
  const pendingConfiguration = Boolean(draft && !settingsValuesEqual(draft.value, draft.baseline)) || Object.values(credentials).some((entry) => credentialChange(entry) !== undefined)
  const missingCredentials = status.data ? missingLibraryCredentials(status.data.weightroom, credentials) : []

  function update(change: (value: RuntimeDraft) => RuntimeDraft) {
    setDraft((previous) => previous ? { ...previous, value: change(previous.value) } : previous)
  }
  function credential(id: string) { return credentials[id] ?? emptyCredentialDraft() }
  function changeCredential(id: string, change: Partial<CredentialDraft>) {
    setCredentials((previous) => ({ ...previous, [id]: { ...(previous[id] ?? emptyCredentialDraft()), ...change } }))
  }
  function accept(value: SetupStatus) {
    // A poll admitted before this action must not replace its newer operation snapshot.
    void queryClient.cancelQueries({ queryKey: setupStateQuery.queryKey, exact: true })
    queryClient.setQueryData(setupStateQuery.queryKey, value)
    void queryClient.invalidateQueries({ queryKey: ['settings-engine'] })
  }
  function requireDraft() {
    if (!draft || !status.data) throw new Error('Wait for setup configuration to load.')
    if (draft.conflict) throw new Error(draft.conflict)
    return { draft, status: status.data }
  }

  const hf = credentialChange(credential('hf'))
  const civitai = credentialChange(credential('civitai'))
  const weightroom = useWeightroomStartup({
    status: status.data?.weightroom,
    request: draft ? { revision: draft.revision, home: draft.value.home, credentials: { ...(hf !== undefined ? { hf } : {}), ...(civitai !== undefined ? { civitai } : {}) } } : null,
    blocked: !status.isSuccess || Boolean(draft?.conflict) || !draft?.value.home.trim() || missingCredentials.length > 0,
    configure: (request) => configureSetupWeightroom({ data: request }), start: () => startSetupWeightroom(), refresh: async () => (await status.refetch()).data,
    accept,
    saved: (request) => {
      setCredentials((current) => {
        const next = { ...current }
        for (const id of ['hf', 'civitai'] as const) if (request.credentials?.[id] !== undefined && credentialChange(current[id] ?? emptyCredentialDraft()) === request.credentials[id]) next[id] = emptyCredentialDraft()
        return next
      })
    },
  })
  const services = useMutation({
    mutationFn: async () => {
      const { draft, status } = requireDraft()
      const editable = new Set(gpuServices(status))
      const connections = Object.fromEntries(Object.entries(runtimeConnections(draft.value, status.services)).filter(([id]) => editable.has(id)))
      const changed = Object.fromEntries([...editable].flatMap((id) => { const change = credentialChange(credential(`service:${id}`)); return change === undefined ? [] : [[id, change]] }))
      return configureRuntimeServices({ data: { revision: draft.revision, connections, ...(Object.keys(changed).length ? { credentials: changed } : {}) } })
    },
    onSuccess: async (value) => {
      accept(value)
      await queryClient.invalidateQueries({ queryKey: ['secret-status'] })
      setCredentials((current) => Object.fromEntries(Object.entries(current).map(([id, entry]) => [id, id === 'hf' || id === 'civitai' ? entry : emptyCredentialDraft()])))
      if (value.stage === 'verify' || value.stage === 'ready') setStep('verify')
    },
  })
  /** The two local NVIDIA-holding services, when exactly two hold devices; the swap sends ONE save with both exchanged. */
  const swapPair = draft && status.data ? gpuSwapPair(runtimeConnections(draft.value, status.data.services), gpuServices(status.data)) : null
  const swap = useMutation({
    mutationFn: async () => {
      const { draft, status } = requireDraft()
      const pair = gpuSwapPair(runtimeConnections(draft.value, status.services), gpuServices(status))
      if (!pair) throw new Error('Swapping needs exactly two local services holding NVIDIA devices.')
      const swapped = swapGpuDevices(runtimeConnections(draft.value, status.services), pair)
      accept(await configureRuntimeServices({ data: { revision: draft.revision, connections: { [pair[0]]: swapped[pair[0]], [pair[1]]: swapped[pair[1]] } } }))
      // the save stops both: start each on its new GPU (the optional video engine included, which setup's install never
      // starts), then verify the runtime as Start & verify does, so agents and models are ready again without another step
      await restartRuntimeService({ data: { ids: [...pair] } })
      return installSetup()
    },
    onSuccess: async (value) => {
      accept(value)
      await queryClient.invalidateQueries({ queryKey: ['secret-status'] })
      if (value.stage === 'verify' || value.stage === 'ready') setStep('verify')
    },
    onSettled: () => void queryClient.invalidateQueries({ queryKey: setupStateQuery.queryKey }),
  })
  const installation = useRuntimeInstallation({
    status: status.data, available: status.isSuccess, blocked: pendingConfiguration || Boolean(draft?.conflict) || weightroom.active || services.isPending,
    install: () => installSetup(), refresh: async () => (await status.refetch()).data, accept,
  })
  const discover = useMutation({ mutationFn: () => discoverSetupGpus({ data: { prepare: true, refresh: true } }), onSuccess: (value) => queryClient.setQueryData(setupGpusQuery.queryKey, value) })
  const restart = useMutation({ mutationFn: (id: string) => restartRuntimeService({ data: { ids: [id] } }), onSuccess: () => queryClient.invalidateQueries({ queryKey: setupStateQuery.queryKey }) })
  const busy = weightroom.active || services.isPending || swap.isPending || installation.requestPending || installation.active
  const error = [status.error, loadError, services.error, swap.error].find(Boolean)

  return {
    status, gpus, step, setStep, draft, update, credential, changeCredential,
    weightroom, services, swap, swapPair, installation, discover, restart, busy, pendingConfiguration, missingCredentials, error: error ? errorMessage(error) : null,
    reload: () => { if (status.data) { setDraft(reconcileRuntimeDraft(null, status.data)); setCredentials({}); weightroom.reset(); services.reset(); swap.reset(); installation.reset() } },
  }
}
