import { Pickaxe } from 'lucide-react'
import { useState } from 'react'
import { useAgentSession } from '~/components/agent-chat/agent-panel'
import { Button } from '~/components/ui/button'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import type { ForgeSession } from '~/plugins/model-studio/contracts/types'
import { FORGE_PROFILE } from '../../agent/profile'

type Source = 'all' | 'matching' | 'rack'

/** Mine LoRAs with Bit: one plain-English request to the agent; the search itself runs on the server. */
export function MineLauncher({ sessionId, session }: { sessionId: string; session: ForgeSession }) {
  const agent = useAgentSession(FORGE_PROFILE, sessionId)
  const [source, setSource] = useState<Source>('all')
  const [words, setWords] = useState('')
  const [forge, setForge] = useState(true)
  const [seeds, setSeeds] = useState(2)
  const [sent, setSent] = useState(false)
  const concept = session.concept.prompt.trim()
  const hint = !concept ? 'Write the concept first.' : source === 'matching' && !words.trim() ? 'Type the words to match.' : source === 'rack' && !session.rack.length ? 'The rack is empty.' : null
  const start = async () => {
    const which = source === 'all' ? 'all shelf LoRAs' : source === 'matching' ? `all shelf LoRAs matching "${words.trim()}"` : `the rack’s LoRAs (${session.rack.map((lora) => lora.name).join(', ')})`
    // the exact explore arguments, so the agent starts the mining run the user picked (a hash's first 12 characters name a LoRA)
    const pool = source === 'all' ? 'all=true' : source === 'matching' ? `query=${JSON.stringify(words.trim())}` : `loras=${JSON.stringify(session.rack.map((lora) => lora.sha256 ? lora.sha256.slice(0, 12) : lora.lora))}`
    const args = [pool, forge ? 'forge=true' : 'forge=false', `seeds=${seeds}`].join(', ')
    setSent(true)
    try { await agent.send(`Mine ${which} for the concept: render and judge each, keep the best${forge ? ', then forge the best rack into a new LoRA' : ''} (explore with ${args}).`) } finally { setSent(false) }
  }
  return <section aria-label="Mine LoRAs" className="max-w-md space-y-3 p-4">
    <h3 className="flex items-center gap-2 text-small font-medium"><Pickaxe className="size-4 text-primary" />Mine LoRAs with Bit</h3>
    <p className="text-small text-muted-foreground">Bit tries each LoRA alone, then strengths, pairs and a hill climb, judges every render and keeps the best.</p>
    <FormField size="sm" label="Source" htmlFor="mine-source">
      <Select id="mine-source" value={source} onChange={(event) => setSource(event.target.value as Source)}>
        <option value="all">All shelf LoRAs</option><option value="matching">Shelf matching words</option><option value="rack">The rack’s LoRAs</option>
      </Select>
    </FormField>
    {source === 'matching' ? <Input value={words} onChange={(event) => setWords(event.target.value)} placeholder="e.g. cyberpunk" aria-label="Words to match" /> : null}
    <label className="flex items-center gap-2 text-small"><input type="checkbox" checked={forge} onChange={(event) => setForge(event.target.checked)} />Forge the best into a LoRA</label>
    <FormField size="sm" inline label="Seeds per trial"><NumberBox ariaLabel="Seeds per trial" min={1} max={4} integer value={seeds} onCommit={setSeeds} className="w-16" /></FormField>
    <div className="flex items-center gap-3">
      <Button size="sm" disabled={Boolean(hint) || sent} onClick={() => void start()}>Start mining</Button>
      {hint ? <span className="text-small text-muted-foreground">{hint}</span> : null}
    </div>
  </section>
}
