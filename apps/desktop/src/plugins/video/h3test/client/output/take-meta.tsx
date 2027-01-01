import { Copy } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { clock, dateTime, duration } from '~/lib/format'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { H3_TEST_RECIPES } from '~/plugins/video/scratch/domain/recipes'

const DASH = '—'

/** The file name of a path, without its folder and extension. */
export const shortName = (name: string | null | undefined) => name ? name.split(/[\\/]/).pop()!.replace(/\.(safetensors|gguf|ckpt|pt)$/i, '') : DASH

/** The recipe a take was rendered with: its label (never shortened), color classes and one line. */
const COLORS: Record<string, string> = {
  fastest: 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/40',
  turbo: 'bg-violet-500/15 text-violet-700 dark:text-violet-300 border-violet-500/40',
  'turbo-nsfw': 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/40',
  fasth3: 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/40',
  quality: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/40',
  'quality-fp8': 'bg-teal-500/15 text-teal-700 dark:text-teal-300 border-teal-500/40',
}
const NEUTRAL = 'bg-muted text-muted-foreground border-border'

export function recipeInfo(lane: string | null | undefined) {
  const recipe = H3_TEST_RECIPES.find((entry) => entry.id === lane)
  return { id: recipe?.id ?? 'other', label: recipe?.label ?? 'Other', line: recipe?.line ?? '', color: recipe ? COLORS[recipe.id] ?? NEUTRAL : NEUTRAL }
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return <>
    <dt className="text-muted-foreground">{label}</dt>
    <dd className="min-w-0 break-words select-text">{children}</dd>
  </>
}

/** Everything a take was made with, as a two-column list. */
export function TakeMeta({ take, source = null }: { take: ScratchTake; source?: number | null }) {
  const [copied, setCopied] = useState(false)
  const recipe = take.recipe
  const info = recipeInfo(take.lane)
  const { startedAt, finishedAt, queuedAt } = take.timings
  const sound = take.tuning.sound
  const loras = recipe?.loras.length ? recipe.loras : null
  const copySeed = () => {
    void navigator.clipboard?.writeText(String(take.tuning.seed)).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1200) }).catch(() => {})
  }
  return <dl className="grid grid-cols-[96px_minmax(0,1fr)] gap-x-4 gap-y-2 text-sm">
    <Row label="Take">#{take.number}</Row>
    {take.soundFrom
      ? <Row label="Made from">{source ? `Take #${source}` : 'A take since deleted'}<span className="block text-xs text-muted-foreground">The same picture with its sound cleaned (Clean sound)</span></Row>
      : null}
    <Row label="Recipe">{info.label}{info.line ? <span className="block text-xs text-muted-foreground">{info.line}</span> : null}</Row>
    <Row label="Mode">{recipe?.mode ?? take.tuning.mode ?? DASH}</Row>
    <Row label="Model">{shortName(recipe?.model)}</Row>
    <Row label="Task">{take.clip.task === 'frames' ? 'Frames' : 'References'}</Row>
    <Row label="Steps">{recipe?.steps ?? DASH}</Row>
    <Row label="Sampler · Scheduler">{recipe ? `${recipe.sampler} · ${recipe.scheduler}` : DASH}</Row>
    <Row label="Shift">{recipe?.shift ? `video ${recipe.shift.video} · audio ${recipe.shift.audio}` : DASH}</Row>
    <Row label="LoRAs">{loras ? <ul className="space-y-0.5">{loras.map((lora) => <li key={lora.name}>{shortName(lora.name)} <span className="text-muted-foreground">· {lora.strength}</span></li>)}</ul> : DASH}</Row>
    <Row label="Sound pass">{sound ? `${sound.pass} (${sound.steps} steps, ${sound.denoise})` : DASH}{recipe?.sound === undefined ? '' : recipe.sound ? ' · ran' : ' · skipped'}</Row>
    <Row label="Seed"><span className="inline-flex items-center gap-2 tabular-nums">{take.tuning.seed}
      <button type="button" onClick={copySeed} aria-label="Copy the seed" title={copied ? 'Copied' : 'Copy the seed'} className="grid size-6 place-items-center rounded-md text-muted-foreground hover:bg-accent hover:text-foreground"><Copy className="size-3.5" /></button>
      {copied ? <span className="text-xs text-muted-foreground">Copied</span> : null}</span></Row>
    <Row label="Canvas">{take.clip.width}×{take.clip.height}</Row>
    <Row label="Length">{take.seconds ? clock(take.seconds) : `${take.clip.seconds}s`}</Row>
    <Row label="Render time">{startedAt && finishedAt ? duration(finishedAt - startedAt) : DASH}{startedAt ? <span className="text-muted-foreground"> · waited {duration(startedAt - queuedAt)}</span> : null}</Row>
    <Row label="Made at">{dateTime(take.createdAt)}</Row>
  </dl>
}
