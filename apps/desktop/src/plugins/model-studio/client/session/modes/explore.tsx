import { useQuery } from '@tanstack/react-query'
import { Binoculars, Hammer, Pickaxe, Star } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useAgentSession } from '~/components/agent-chat/agent-panel'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Progress } from '~/components/ui/progress'
import { Tip } from '~/components/ui/tooltip'
import type { ExploreTrial, ForgeTask, RackLora } from '~/plugins/model-studio/contracts/types'
import { FORGE_PROFILE } from '../../agent/profile'
import { forgeRenderUrl } from '../../api'
import { phaseOf } from '~/plugins/model-studio/domain/explore'
import { usePolicies } from '~/lib/policies/context'
import type { ModeProps } from '../actions'
import { loraColor } from '../colors'
import { rackEntry } from '../rack'
import { RackChip } from '../rack-chip'
import { forgeShelfQuery, type ShelfLora } from '../shelf-api'
import { MineLauncher } from './mine-launcher'

type ExploreTask = Extract<ForgeTask, { kind: 'explore' }>

/** A mining run goes to the end of its pool: the count of trials done is shown, not a fraction of the budget. */
const openEnded = (task: ExploreTask) => Boolean(task.mine)

/** The best render so far: the most prominent thing of a search; it glows briefly when a better one arrives. */
function BestCard({ sessionId, best, shelf, concept, actions, live, task }: { sessionId: string; best: ExploreTask['best']; task: ExploreTask; shelf: ShelfLora[]; concept: string } & Pick<ModeProps, 'actions'> & { live: boolean }) {
  const agent = useAgentSession(FORGE_PROFILE, sessionId)
  const [glow, setGlow] = useState(false)
  const seen = useRef(best?.render)
  useEffect(() => {
    if (!best || seen.current === best.render) return
    seen.current = best.render
    setGlow(true)
    const timer = setTimeout(() => setGlow(false), 1600)
    return () => clearTimeout(timer)
  }, [best])
  if (!best) return <EmptyState variant="inline" title={live ? 'No trial has been rated yet. The best image so far appears here.' : 'This search kept no best image.'} />
  const found = best.rack.map((item) => shelf.find((entry) => entry.sha256 === item.sha256))
  const missing = found.some((item) => !item)
  const useRack = () => {
    const rack: RackLora[] = best.rack.flatMap((item, index) => found[index] ? [{ ...rackEntry(found[index]!), strength: item.strength }] : [])
    void actions.patch({ rack })
  }
  // a draft is made or on its way; a forge that failed can be tried again; the base model's own render has nothing to mine
  const mined = (task.mine?.forged !== undefined && task.mine.forged.state !== 'failed') || !best.rack.length
  return <section aria-label="Best so far" className={`grid grid-cols-[repeat(auto-fit,minmax(min(100%,14rem),1fr))] gap-3 rounded-lg border bg-card p-3 transition-shadow duration-700 ${glow ? 'border-amber-400 shadow-[0_0_0_3px_rgba(251,191,36,0.35)] motion-reduce:shadow-none' : 'border-border'}`}>
    <button type="button" onClick={() => actions.select(best.render)} aria-label="Select the best render" className="block overflow-hidden rounded-md bg-muted outline-none focus-visible:ring-2 focus-visible:ring-ring/40">
      <img src={forgeRenderUrl(sessionId, best.render, 768)} alt="Best render so far" className="max-h-96 w-full object-contain" />
    </button>
    <div className="min-w-0 space-y-2">
      <div className="flex items-baseline gap-2"><Star className="size-4 self-center fill-amber-400 text-amber-400" /><span className="text-3xl font-semibold tabular-nums">{best.score.toFixed(1)}</span><span className="text-small text-muted-foreground">/ 10 · best so far</span></div>
      <div className="flex flex-wrap gap-1">{best.rack.length ? best.rack.map((item) => <RackChip key={item.sha256} sha={item.sha256} name={item.name} strength={item.strength} />) : <span className="text-small text-muted-foreground">base model</span>}</div>
      <p className="text-small text-muted-foreground">seed {best.seed}</p>
      {concept ? <p className="line-clamp-3 text-small" title={concept}>{concept}</p> : null}
      <div className="flex flex-wrap gap-2">
        <Tip label={missing ? 'A LoRA of this rack is no longer on the shelf' : 'Put this rack on the session'}><span><Button size="sm" variant="outline" disabled={missing} onClick={useRack}>Use this rack</Button></span></Tip>
        {mined ? null : <Button size="sm" disabled={live} onClick={() => void actions.guard(() => agent.send('Forge the best rack of the search into a new LoRA (explore with forge=true).'))}><Pickaxe className="size-3.5" />Mine into a LoRA</Button>}
      </div>
    </div>
  </section>
}

/** Progress of the search: what it is doing, how far, and whether it still runs. */
function SearchProgress({ task, live }: { task: ExploreTask; live: boolean }) {
  const strengths = usePolicies().studio.explore.strengths
  const done = task.trials.length
  const open = openEnded(task)
  const last = task.trials.at(-1)
  const phase = last ? phaseOf(last, strengths) : null
  return <div className="space-y-1.5">
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-small">
      {task.mine ? <Pickaxe className="size-4 text-primary" /> : <Binoculars className="size-4 text-primary" />}
      <span className="font-medium">{task.mine ? `Mining ${task.mine.source}` : 'Exploring'}</span>
      <span className="text-muted-foreground">{open ? `${done} trials · pool ${task.pool.length}` : `${done} of ${task.budget} trials`}</span>
      {phase && live ? <span className="rounded bg-primary/10 px-1.5 text-primary">{phase}</span> : null}
      <span className="text-muted-foreground">{live ? 'running' : 'finished'}</span>
    </div>
    <Progress size="sm" label="Search progress" fraction={open ? (live ? null : 1) : done / Math.max(1, task.budget)} />
  </div>
}

function Leaderboard({ sessionId, task, name, actions }: { sessionId: string; task: ExploreTask; name: (sha: string) => string } & Pick<ModeProps, 'actions'>) {
  const top = task.trials.filter((trial) => trial.score !== null).sort((a, b) => b.score! - a.score!).slice(0, 5)
  return <div className="space-y-1.5">
    <h3 className="text-small font-medium">Leaderboard</h3>
    {top.length ? <ol className="space-y-1.5">{top.map((trial, index) => <li key={trial.key} className="flex items-center gap-2 rounded-md border border-border bg-card p-1.5">
      <span className="w-4 text-center text-small tabular-nums text-muted-foreground">{index + 1}</span>
      {trial.renders[0] ? <button type="button" onClick={() => actions.select(trial.renders[0]!)} aria-label="Select this render"><img src={forgeRenderUrl(sessionId, trial.renders[0], 96)} alt="" className="size-10 rounded object-cover" /></button> : <span className="size-10 rounded bg-muted" />}
      <div className="flex min-w-0 flex-1 flex-wrap gap-1">{trial.rack.length ? trial.rack.map((item) => <RackChip key={item.sha256} sha={item.sha256} name={name(item.sha256)} strength={item.strength} />) : <span className="text-small text-muted-foreground">base model</span>}</div>
      <span className="shrink-0 text-small font-medium tabular-nums">{trial.score!.toFixed(1)}</span>
    </li>)}</ol> : <EmptyState variant="inline" title="No trial has been rated yet." />}
  </div>
}

function Pool({ task, name }: { task: ExploreTask; name: (sha: string) => string }) {
  const [filter, setFilter] = useState('')
  // a LoRA's solo result: its best score among the trials that used it alone
  const solo = (sha: string) => {
    const trials = task.trials.filter((trial) => trial.rack.length === 1 && trial.rack[0]!.sha256 === sha)
    if (!trials.length) return { text: 'pending', score: null }
    const scores = trials.flatMap((trial) => trial.score === null ? [] : [trial.score])
    // rendered but unscored: its pictures were byte for byte those without it (the search marks such a LoRA inert)
    if (!scores.length) return trials.some((trial) => trial.renders.length) ? { text: 'does nothing', score: null } : { text: 'pending', score: null }
    const top = Math.max(...scores)
    return { text: top.toFixed(1), score: top }
  }
  const items = task.pool.map((sha) => ({ sha, label: name(sha) })).filter((item) => item.label.toLowerCase().includes(filter.trim().toLowerCase()))
  return <div className="space-y-1.5">
    <div className="flex items-center gap-2"><h3 className="flex-1 text-small font-medium">Pool <span className="font-normal text-muted-foreground">{task.pool.length}</span></h3>
      <Input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Filter" aria-label="Filter the pool" className="h-7 w-32 text-small" /></div>
    <ul className="max-h-48 divide-y divide-border overflow-y-auto rounded-md border border-border">{items.map((item) => {
      const result = solo(item.sha)
      return <li key={item.sha} className="flex items-center gap-2 px-2 py-1 text-small"><i className="size-2 shrink-0 rounded-full" style={{ background: loraColor(item.sha) }} /><span className="min-w-0 flex-1 truncate" title={item.label}>{item.label}</span>
        <span className={result.score !== null && result.text !== 'does nothing' ? 'font-medium tabular-nums' : 'text-muted-foreground'}>{result.text}</span></li>
    })}{items.length ? null : <li className="px-2 py-1 text-small text-muted-foreground">Nothing matches.</li>}</ul>
  </div>
}

function Mined({ sessionId, task, live, actions, saveDraft }: { sessionId: string; task: ExploreTask; live: boolean } & Pick<ModeProps, 'actions' | 'saveDraft'>) {
  const forged = task.mine?.forged
  if (!forged && task.mine?.forge && task.best && !task.best.rack.length && !live) return <p className="text-small text-muted-foreground">No LoRA beat the base model ({task.best.score.toFixed(1)}/10), so there is nothing to forge.</p>
  if (!forged) return task.mine?.forge && !task.best ? null : task.mine?.forge ? <p className="text-small text-muted-foreground">The best rack is forged into a LoRA when the search ends.</p> : null
  if (forged.state === 'running') return <p className="flex items-center gap-2 text-small text-muted-foreground"><Hammer className="size-4" />Forging the best rack into a LoRA…</p>
  if (forged.state === 'failed') return <p className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-small text-muted-foreground">Forging did not finish{forged.error ? `: ${forged.error}` : '.'}</p>
  return <section aria-label="Mined LoRA" className="space-y-2 rounded-lg border border-border bg-card p-3">
    <h3 className="flex items-center gap-2 text-small font-medium"><Hammer className="size-4 text-primary" />Mined LoRA · keeps {Math.round(forged.coverage * 100)}% of the best rack’s push</h3>
    <div className="grid grid-cols-2 gap-3">
      {[{ label: 'Best rack', id: task.best?.render ?? null, score: task.best?.score ?? null }, { label: 'Draft LoRA', id: forged.preview, score: forged.previewScore }].map((side) => <figure key={side.label} className="space-y-1">
        {side.id ? <button type="button" onClick={() => actions.select(side.id)} className="block w-full overflow-hidden rounded-md bg-muted"><img src={forgeRenderUrl(sessionId, side.id, 384)} alt={side.label} className="w-full object-contain" /></button> : <div className="grid aspect-square place-items-center rounded-md bg-muted text-small text-muted-foreground">no preview</div>}
        <figcaption className="flex justify-between text-small"><span>{side.label}</span><span className="font-medium tabular-nums">{side.score === null ? '–' : side.score.toFixed(1)}</span></figcaption>
      </figure>)}
    </div>
    <div className="flex flex-wrap gap-2">
      <Button size="sm" variant="outline" onClick={() => void actions.patch({ mode: 'forge' })}>Open in Forge</Button>
      <Button size="sm" disabled={!forged.draft} onClick={() => forged.draft && saveDraft(forged.draft)}>Save LoRA…</Button>
    </div>
  </section>
}

/** Explore: a search (plain explore or mining) at a glance — the best image so far, progress, the leaderboard, the pool and the mined LoRA; a launcher while there is none. */
export function ExploreMode({ sessionId, session, bestId, actions, saveDraft }: ModeProps) {
  const shelf = useQuery(forgeShelfQuery).data ?? []
  const task = session.task?.kind === 'explore' ? session.task : session.lastTask?.kind === 'explore' ? session.lastTask : null
  const live = session.task?.kind === 'explore'
  // after a search: the launcher opens again on request, and closes once the next search runs
  const [again, setAgain] = useState(false)
  useEffect(() => { if (live) setAgain(false) }, [live])
  // Bit's staging may hold a new best back until he cheers for it: the card keeps the last best that was shown.
  const shownBest = useRef(task?.best ?? null)
  const current = task?.best && (bestId === undefined || task.best.render === bestId) ? task.best : undefined
  if (current) shownBest.current = current
  else if (!task?.best) shownBest.current = null
  if (!task) return <MineLauncher sessionId={sessionId} session={session} />
  const best = current ?? (bestId === undefined ? null : shownBest.current)
  const name = (sha: string) => shelf.find((item) => item.sha256 === sha)?.name ?? task.best?.rack.find((item) => item.sha256 === sha)?.name ?? sha.slice(0, 8)
  return <section aria-label="Explore" className="space-y-4 p-3">
    <div className="flex items-start gap-3">
      <div className="min-w-0 flex-1"><SearchProgress task={task} live={live} /></div>
      {live ? null : <Button size="sm" variant={again ? 'secondary' : 'outline'} aria-expanded={again} onClick={() => setAgain((open) => !open)}><Pickaxe className="size-3.5" />Mine again</Button>}
    </div>
    {again && !live ? <div className="rounded-lg border border-border bg-card"><MineLauncher sessionId={sessionId} session={session} /></div> : null}
    <BestCard sessionId={sessionId} best={best} task={task} shelf={shelf} concept={session.concept.prompt} actions={actions} live={live} />
    <Mined sessionId={sessionId} task={task} live={live} actions={actions} saveDraft={saveDraft} />
    <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,16rem),1fr))] gap-4">
      <Leaderboard sessionId={sessionId} task={task} name={name} actions={actions} />
      <Pool task={task} name={name} />
    </div>
  </section>
}
