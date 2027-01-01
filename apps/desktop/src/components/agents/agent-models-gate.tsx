import { useQuery, useQueryClient } from '@tanstack/react-query'
import { LoaderCircle } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { GateHold } from '~/components/startup/boot-cover'
import { StartupScreen } from '~/components/startup/startup-screen'
import { Button } from '~/components/ui/button'
import { Select } from '~/components/ui/select'
import { agentModelCheckQuery, fixAgentModels, type AgentModelCheck, type StaleAgentModel } from '~/lib/agents/model-check'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'

const clean = (check: AgentModelCheck) => check.stale.length === 0 && check.vision.length === 0
const keyOf = (entry: Pick<StaleAgentModel, 'scope' | 'id'>) => `${entry.scope}:${entry.id}`

/** The app opens only once every agent's saved model is one its provider lists; a failed check never locks the user out. */
export function AgentModelsGate({ children }: { children: ReactNode }) {
  const check = useQuery(agentModelCheckQuery)
  // Once it passed it stays passed for this session.
  const [passed, setPassed] = useState(false)
  const ok = passed || check.isError || (check.isSuccess && clean(check.data))
  if (ok && !passed) setPassed(true)
  if (ok) return <>{children}</>
  if (!check.data) return <GateHold />
  return <AgentModelsFix check={check.data} onFixed={() => setPassed(true)} />
}

function AgentModelsFix({ check, onFixed }: { check: AgentModelCheck; onFixed: () => void }) {
  const queryClient = useQueryClient()
  const [chosen, setChosen] = useState<Record<string, string>>({})
  const [images, setImages] = useState<Record<string, 'yes' | 'no'>>({})
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const modelOf = (entry: StaleAgentModel) => chosen[keyOf(entry)] ?? (entry.models.length === 1 ? entry.models[0] : '')
  const complete = check.stale.every((entry) => modelOf(entry)) && check.vision.every((entry) => images[entry.provider])
  const useForAll = (first: StaleAgentModel) => {
    const model = modelOf(first)
    setChosen((current) => ({ ...current, ...Object.fromEntries(check.stale.filter((entry) => entry.provider === first.provider && entry.models.includes(model)).map((entry) => [keyOf(entry), model])) }))
  }
  const save = async () => {
    setSaving(true)
    setError('')
    try {
      const result = await fixAgentModels({ data: {
        agents: check.stale.map((entry) => ({ scope: entry.scope, id: entry.id, model: modelOf(entry) })),
        images: check.vision.map((entry) => ({ provider: entry.provider, value: images[entry.provider] })),
      } })
      queryClient.setQueryData(agentModelCheckQuery.queryKey, result)
      if (clean(result)) onFixed()
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setSaving(false)
    }
  }
  const firstOnProvider = (entry: StaleAgentModel) => check.stale.find((item) => item.provider === entry.provider) === entry
  const shared = (entry: StaleAgentModel) => check.stale.filter((item) => item.provider === entry.provider).length > 1
  return <StartupScreen title={check.stale.length ? 'Agent models need a fix' : 'Agent models need an answer'}
    description={check.stale.length ? 'These agents are saved with a model their provider no longer lists. Pick a model for each.' : "These providers' model lists don't say whether their models read pictures."}>
    <div className="max-w-xl space-y-6">
      {check.stale.length ? <ul className="space-y-3">
        {check.stale.map((entry) => {
          const id = `agent-model-${keyOf(entry)}`
          return <li key={keyOf(entry)} className="space-y-2 rounded-xl border border-border bg-card p-4">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <label htmlFor={id} className="text-base font-medium">{entry.name}</label>
              {entry.scope === 'proxy' ? <span className="text-small text-muted-foreground">proxy agent</span> : null}
              <span className="text-small text-muted-foreground">{entry.providerLabel}</span>
            </div>
            <p className="text-small text-muted-foreground">was: <span className="line-through">{entry.model}</span></p>
            <div className="flex items-center gap-2">
              <Select id={id} aria-label={`Model for ${entry.name}`} value={modelOf(entry)} disabled={saving} onChange={(event) => setChosen((current) => ({ ...current, [keyOf(entry)]: event.target.value }))}>
                <option value="">Choose a model…</option>
                {entry.models.map((model) => <option key={model} value={model}>{model}</option>)}
              </Select>
              {shared(entry) && firstOnProvider(entry)
                ? <Button type="button" variant="outline" className="shrink-0" disabled={saving || !modelOf(entry)} aria-label={`Use ${modelOf(entry) || 'this model'} for all agents on ${entry.providerLabel}`} onClick={() => useForAll(entry)}>Use for all on {entry.providerLabel}</Button>
                : null}
            </div>
          </li>
        })}
      </ul> : null}
      {check.vision.length ? <section className="space-y-3">
        <p className="text-small text-muted-foreground">Agents that rate renders need a model that sees pictures.</p>
        {check.vision.map((entry) => <div key={entry.provider} role="group" aria-label={`${entry.providerLabel} reads pictures`} className="flex flex-wrap items-center gap-3 rounded-xl border border-border bg-card p-4">
          <p className="min-w-0 flex-1 text-base">Do {entry.providerLabel}'s models read pictures? <span className="text-small text-muted-foreground">({entry.models.join(', ')})</span></p>
          <div className="flex gap-2">
            {(['yes', 'no'] as const).map((value) => <Button key={value} type="button" variant={images[entry.provider] === value ? 'default' : 'outline'} aria-pressed={images[entry.provider] === value} aria-label={`${entry.providerLabel}: ${value === 'yes' ? 'models read pictures' : 'models do not read pictures'}`} disabled={saving}
              onClick={() => setImages((current) => ({ ...current, [entry.provider]: value }))}>{value === 'yes' ? 'Yes' : 'No'}</Button>)}
          </div>
        </div>)}
      </section> : null}
      {check.unreachable.map((entry) => <p key={entry.provider} className="text-small text-muted-foreground">{entry.providerLabel} could not be reached ({entry.error}); its agents were not checked.</p>)}
      <ErrorLine variant="inline" message={error} />
      <Button type="button" className="h-11 px-5 text-base" disabled={!complete || saving} aria-label="Save agent models" onClick={() => void save()}>{saving ? <LoaderCircle className="size-4 animate-spin" /> : null}Save</Button>
    </div>
  </StartupScreen>
}
