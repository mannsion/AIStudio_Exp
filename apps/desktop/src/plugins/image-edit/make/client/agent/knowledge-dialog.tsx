import { type QueryClient, useQueryClient } from '@tanstack/react-query'
import { Brain, LoaderCircle, Undo2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { AgentPanelCommand } from '~/components/agent-chat/agent-panel'
import { LoraChip } from '~/components/models/lora-chip'
import { ErrorLine } from '~/components/ui/alert'
import { Badge, type BadgeTone, StatusBadge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import { Progress } from '~/components/ui/progress'
import { Tabs } from '~/components/ui/tabs'
import { Textarea } from '~/components/ui/textarea'
import { errorMessage, plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import type { KnowledgeEntry, SessionKnowledge } from '~/plugins/image-edit/make/contracts/types'
import { clearSessionKnowledge, saveSessionKnowledge, undoSessionKnowledge } from '~/plugins/image-edit/make/client/api'
import { useImageSession } from '~/plugins/image-edit/make/client/state/session-context'

/**
 * /memory: the session-only knowledge the image agent learned (tool `learn`). Each entry is a skill ("realistic
 * skin") with the setup and prompt phrases that caused the improvement, shown as a card; a Raw tab edits the whole
 * JSON directly. `/memory clear` forgets everything; the dialog's Undo restores the version before the last change.
 */

const TABS = [{ id: 'cards', label: 'Cards' }, { id: 'raw', label: 'Raw JSON' }] as const
const EMPTY: SessionKnowledge = { entries: [], revision: 0, alignedAt: null, previous: null }

function useKnowledge() {
  const { session } = useImageSession()
  const queryClient = useQueryClient()
  const { run: runAction, busy: saving, error } = useAction()
  const knowledge = session?.knowledge ?? EMPTY
  function run(action: () => Promise<typeof session>) {
    if (!session) return
    return runAction(async () => { queryClient.setQueryData(['image-session', session.id], await action()) })
  }
  return {
    knowledge, saving, error,
    save: (next: SessionKnowledge) => run(() => saveSessionKnowledge({ data: { sessionId: session!.id, knowledge: next } })),
    undo: () => run(() => undoSessionKnowledge({ data: { sessionId: session!.id } })),
    clear: () => run(() => clearSessionKnowledge({ data: { sessionId: session!.id } })),
  }
}

const STATUS_TONES: Record<KnowledgeEntry['status'], BadgeTone> = { learned: 'good', learning: 'warn', untested: 'muted' }

function EvidenceBar({ evidence }: { evidence: KnowledgeEntry['evidence'] }) {
  const target = evidence.target ?? 10
  return <div className="flex items-center gap-2">
    <Progress fraction={evidence.score / Math.max(target, 1)} size="sm" label="Score against the target" className="min-w-0 flex-1" />
    <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">{evidence.score}{evidence.target !== null ? ` / ${evidence.target}` : ''} · {plural(evidence.attempts, 'attempt')}</span>
  </div>
}

/** Causes a card shows before "show all": the newest, which say most about where the skill stands. */
const CAUSES_SHOWN = 4

function KnowledgeCard({ entry, disabled, onChange, onForget }: { entry: KnowledgeEntry; disabled: boolean; onChange: (next: KnowledgeEntry) => void; onForget: () => void }) {
  const [editing, setEditing] = useState(false)
  const [allCauses, setAllCauses] = useState(false)
  const [use, setUse] = useState(entry.prompt.use.join(', '))
  const [avoid, setAvoid] = useState(entry.prompt.avoid.join(', '))
  useEffect(() => { setUse(entry.prompt.use.join(', ')); setAvoid(entry.prompt.avoid.join(', ')) }, [entry.prompt.use, entry.prompt.avoid])
  const scope = entry.scope
  const chips = [scope.engine, ...scope.families, ...scope.subjects].filter((value): value is string => Boolean(value))
  return <section className="rounded-md border border-border p-3">
    <div className="flex items-start gap-2">
      <h3 className="min-w-0 flex-1 text-ui font-medium">{entry.skill}</h3>
      <StatusBadge state={entry.status} tones={STATUS_TONES} />
      <Button size="xs" variant="ghost" onClick={() => setEditing((value) => !value)}>{editing ? 'Done' : 'Edit'}</Button>
      <Button size="xs" variant="ghost" className="text-muted-foreground hover:text-destructive" disabled={disabled} onClick={onForget}>Forget</Button>
    </div>
    {chips.length ? <div className="mt-1.5 flex flex-wrap gap-1">{chips.map((chip) => <Badge key={chip}>{chip}</Badge>)}</div> : <p className="mt-1.5 text-[10px] text-muted-foreground">Applies to any engine, family or subject.</p>}
    {entry.setup ? <div className="mt-2 flex flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
      {entry.setup.model ? <span className="text-foreground">{entry.setup.model}</span> : null}
      {entry.setup.loras.map((step, index) => step.kind === 'base'
        ? <LoraChip key={`${step.name}-${index}`} name={step.name} strength={step.strength ?? undefined} />
        : <Badge key={`group-${index}`} title={step.members.map((member) => `${member.name} ${Math.round(member.share * 100)}%`).join(' + ')}>{`group of ${plural(step.members.length, 'LoRA')} @${step.strength ?? 'page'}`}</Badge>)}
    </div> : null}
    <div className="mt-2.5"><EvidenceBar evidence={entry.evidence} /></div>
    {entry.causes.length ? <ul className="mt-2 list-disc space-y-0.5 pl-4 text-[11px] text-muted-foreground">{(allCauses ? entry.causes : entry.causes.slice(0, CAUSES_SHOWN)).map((cause, index) => <li key={index}>{cause}</li>)}</ul> : null}
    {entry.causes.length > CAUSES_SHOWN ? <button type="button" onClick={() => setAllCauses(!allCauses)} className="mt-1 text-[10px] text-primary underline-offset-2 hover:underline">{allCauses ? 'Show fewer' : `Show all ${entry.causes.length} causes`}</button> : null}
    {entry.prompt.use.length || entry.prompt.avoid.length ? <p className="mt-2 text-[11px] text-muted-foreground">{entry.prompt.use.length ? <><span className="text-foreground">Use:</span> {entry.prompt.use.join(', ')}</> : null}{entry.prompt.use.length && entry.prompt.avoid.length ? ' · ' : ''}{entry.prompt.avoid.length ? <><span className="text-foreground">Avoid:</span> {entry.prompt.avoid.join(', ')}</> : null}</p> : null}
    {editing ? <div className="mt-2.5 space-y-2 border-t border-border pt-2.5">
      <div><p className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Use phrases</p>
        <Textarea value={use} onChange={(event) => setUse(event.target.value)} rows={2} placeholder="comma-separated phrases that helped" className="mt-1 min-h-10 resize-y text-small" /></div>
      <div><p className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Avoid phrases</p>
        <Textarea value={avoid} onChange={(event) => setAvoid(event.target.value)} rows={2} placeholder="comma-separated phrases that hurt" className="mt-1 min-h-10 resize-y text-small" /></div>
      <div className="flex justify-end gap-1.5">
        <Button size="xs" disabled={disabled} onClick={() => onChange({
          ...entry, prompt: { use: use.split(',').map((item) => item.trim()).filter(Boolean), avoid: avoid.split(',').map((item) => item.trim()).filter(Boolean) }, updatedAt: Date.now(),
        })}>Save phrases</Button>
      </div>
    </div> : null}
  </section>
}

function RawTab({ knowledge, disabled, onSave }: { knowledge: SessionKnowledge; disabled: boolean; onSave: (next: SessionKnowledge) => void }) {
  const [text, setText] = useState(() => JSON.stringify(knowledge, null, 2))
  const [error, setError] = useState<string | null>(null)
  useEffect(() => setText(JSON.stringify(knowledge, null, 2)), [knowledge])
  function save() {
    try {
      const parsed = JSON.parse(text) as SessionKnowledge
      setError(null)
      onSave(parsed)
    } catch (cause) {
      setError(errorMessage(cause))
    }
  }
  return <div className="space-y-2">
    <Textarea value={text} onChange={(event) => setText(event.target.value)} rows={16} className="min-h-64 resize-y font-mono text-[11px]" />
    <ErrorLine variant="inline" message={error} />
    <div className="flex justify-end"><Button size="xs" disabled={disabled} onClick={save}>Save raw JSON</Button></div>
  </div>
}

function KnowledgeDialog({ open, onOpenChange }: { profileId: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  const { knowledge, saving, error, save, undo, clear } = useKnowledge()
  const [tab, setTab] = useState<'cards' | 'raw'>('cards')
  // an edit here is a change like any other: the set before it stays for Undo
  const edited = (entries: KnowledgeEntry[]) => save({ ...knowledge, entries, revision: knowledge.revision + 1, previous: knowledge.entries })
  const entries = [...knowledge.entries].sort((a, b) => b.updatedAt - a.updatedAt)
  return <Modal open={open} onOpenChange={onOpenChange} icon={Brain} title="Session memory" width="lg" bodyClassName="flex flex-col overflow-hidden"
    titleExtra={saving ? <LoaderCircle className="size-3.5 animate-spin text-muted-foreground" /> : null}
    description="What the agent learned this session (learn tasks and learning loops): skills, the setup and prompt phrases that caused each improvement. Session-only; it never bubbles into workspace rules or presets.">
    <div className="flex shrink-0 items-center border-b border-border">
      <Tabs ariaLabel="Memory view" variant="underline" value={tab} onChange={setTab} items={TABS} className="flex-1 border-b-0" />
      <div className="flex items-center gap-1.5 px-5">
        <Button size="xs" variant="ghost" disabled={saving || !knowledge.previous} onClick={undo} title="Restore the version before the last change"><Undo2 className="size-3" />Undo</Button>
        <Button size="xs" variant="ghost" className="text-destructive hover:bg-destructive/10 hover:text-destructive" disabled={saving || !knowledge.entries.length} onClick={clear}>Clear</Button>
      </div>
    </div>
    <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-5 py-4">
      <ErrorLine variant="inline" message={error} />
      {tab === 'cards'
        ? entries.length
          ? entries.map((entry) => <KnowledgeCard key={entry.id} entry={entry} disabled={saving}
              onChange={(next) => void edited(knowledge.entries.map((item) => item.id === entry.id ? next : item))}
              onForget={() => void edited(knowledge.entries.filter((item) => item.id !== entry.id))} />)
          : <EmptyState variant="inline" title="Nothing learned yet.">Ask the agent to learn a skill ("learn how to make really realistic skin, target 8"), or to keep generating and learn from each image.</EmptyState>
        : <RawTab knowledge={knowledge} disabled={saving} onSave={(next) => void save({ ...next, revision: knowledge.revision + 1, previous: knowledge.entries })} />}
    </div>
  </Modal>
}

/** Under the model chip: how much the agent has learned this session; clicking opens /memory. */
function KnowledgeStatus({ onOpen }: { profileId: string; onOpen: () => void }) {
  const { knowledge } = useKnowledge()
  const text = knowledge.entries.length ? plural(knowledge.entries.length, 'learned skill') : 'Nothing learned yet'
  return <button type="button" onClick={onOpen} title="What the agent learned in this session. Type /memory to open." className="flex w-full items-center gap-2 border-b border-border px-3 py-1.5 text-left text-small hover:bg-muted/50">
    <Brain className="size-3.5 shrink-0 text-muted-foreground" />
    <span className="min-w-0 flex-1 truncate text-muted-foreground">Memory · {text}</span>
    <span className="shrink-0 font-mono text-[10px] text-primary">/memory</span>
  </button>
}

/** `/memory` opens the dialog; `/memory clear` forgets everything instead (built with the session's id and query
 * client in scope so it can save without a dialog open). */
export function createMemoryCommand(sessionId: string, queryClient: QueryClient): AgentPanelCommand {
  return {
    name: 'memory',
    description: 'What the agent learned this session (skills, setup, prompt phrases); "/memory clear" forgets it all',
    aliases: ['learned'],
    Dialog: KnowledgeDialog,
    Status: KnowledgeStatus,
    run: (args) => {
      if (args.trim().toLowerCase() !== 'clear') return 'dialog'
      return clearSessionKnowledge({ data: { sessionId } }).then((next) => { queryClient.setQueryData(['image-session', sessionId], next) })
    },
  }
}
