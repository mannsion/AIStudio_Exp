import * as Popover from '@radix-ui/react-popover'
import { useQuery } from '@tanstack/react-query'
import { ChevronDown, Plus, RotateCcw, X } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import { scratchVideoOptionsQuery } from '~/plugins/video/scratch/client/api'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'
import { rowOf, useScratchActions, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'
import { H3_RECIPE_IDS, type H3RecipeChoice, type H3RecipeId } from '~/plugins/video/scratch/contracts/types'
import { H3_TEST_RECIPES, recipeOf } from '~/plugins/video/scratch/domain/recipes'
import { rowTask } from '~/plugins/video/scratch/domain/rows'
import { Button } from '~/components/ui/button'
import { Picker, type PickerOption, SEGMENT } from './picker'

/** The recipe the page renders with, remembered per test. */
/**
 * The session's recipe: the loop's (saved on its run: what the Send dialog, Auto or a pick here set last), else the one remembered
 * here. Picking one saves it on the run too, so Render, Auto and Bit's loop all use the same recipe.
 */
export function useRecipe(sessionId: string): [H3RecipeId, (id: H3RecipeId) => void] {
  const [stored, remember] = usePluginRemembered(`h3test.recipe.${sessionId}`, 'fastest')
  const runRecipe = useScratchSelect((data) => data.run?.recipe ?? null)
  const hasRun = useScratchSelect((data) => Boolean(data.run))
  const mine = (H3_RECIPE_IDS as readonly string[]).includes(stored) ? stored as H3RecipeId : 'fastest'
  const recipe = runRecipe ?? mine
  // a session with no run yet takes the remembered recipe onto one, so Bit's loop starts with it
  useEffect(() => { if (!hasRun) void scratchCalls.setRunRecipe(sessionId, mine).catch(() => {}) }, [hasRun, mine, sessionId])
  const set = useCallback((id: H3RecipeId) => { remember(id); void scratchCalls.setRunRecipe(sessionId, id).catch(() => {}) }, [remember, sessionId])
  return [recipe, set]
}

/** A model or LoRA file as a person reads it: its file name without the folder and `.safetensors`. */
export const fileTitle = (name: string) => name.split('/').pop()!.replace(/\.safetensors$/i, '')

/** The H3 task the shot's inputs pick (references: the reference model), so the model list is the one it runs. */
export function useShotTask(rowId: string) {
  return useScratchSelect((data) => { const row = rowOf(data, rowId); return row ? rowTask(data.session, row) : 'frames' })
}

/** A recipe's choice and its setter (null: back to the recipe as it comes). */
function useChoice(recipe: H3RecipeId) {
  const choice = useScratchSelect((data) => data.session.recipes?.[recipe])
  const { change } = useScratchActions()
  return [choice, (next: H3RecipeChoice | null) => void change({ kind: 'recipe', recipe, choice: next })] as const
}

/** Which recipe renders: every MiniMax H3 mode, one each; closed, just its name. */
export function RecipeSelect({ recipe, onRecipe }: { recipe: H3RecipeId; onRecipe: (id: H3RecipeId) => void }) {
  return <Picker ariaLabel="Recipe" value={recipe} onChange={onRecipe} options={H3_TEST_RECIPES.map((one) => ({ value: one.id, label: one.label, detail: one.hint }))} />
}

/** The recipe's model for the task the shot runs: its default, or an installed checkpoint made for that task. */
export function ModelSelect({ rowId, recipe }: { rowId: string; recipe: H3RecipeId }) {
  const options = useQuery(scratchVideoOptionsQuery())
  const task = useShotTask(rowId)
  const [choice, set] = useChoice(recipe)
  const checkpoints = (options.data?.checkpoints ?? []).filter((one) => one.task === task || one.task === null)
  const model = choice?.checkpoints?.[task] ?? ''
  const meta = recipeOf(recipe)
  const list: PickerOption<string>[] = [
    { value: '', label: 'Default', detail: `The model ${meta.label} comes with, for ${task === 'references' ? 'shots with references' : 'start and end frames'}.` },
    ...model && !checkpoints.some((one) => one.name === model) ? [{ value: model, label: fileTitle(model), detail: 'Not installed any more.' }] : [],
    ...checkpoints.map((one) => ({ value: one.name, label: one.title || fileTitle(one.name), detail: [one.task === 'references' ? 'Made for references' : one.task === 'frames' ? 'Made for start and end frames' : null, one.turbo ? 'turbo merge' : null, one.format].filter(Boolean).join(' · ') })),
  ]
  return <Picker ariaLabel="Model" value={model} options={list}
    onChange={(name) => set({ ...choice, checkpoints: { frames: choice?.checkpoints?.frames ?? null, references: choice?.checkpoints?.references ?? null, [task]: name || null } })} />
}

/** The recipe's LoRAs: a dropdown holding each one with its strength, and the installed ones to add. */
export function LoraMenu({ recipe }: { recipe: H3RecipeId }) {
  const options = useQuery(scratchVideoOptionsQuery())
  const [choice, set] = useChoice(recipe)
  const [query, setQuery] = useState('')
  const meta = recipeOf(recipe)
  const installed = options.data?.loras ?? []
  const loras = choice?.loras ?? []
  const titleOf = (name: string) => installed.find((one) => one.name === name)?.title || fileTitle(name)
  const setLoras = (next: { name: string; strength: number | null }[]) => set({ ...choice, loras: next })
  const auto = meta.nsfw && !choice?.loras
  const label = loras.length ? `${titleOf(loras[0]!.name)}${loras.length > 1 ? ` +${loras.length - 1}` : ''}` : auto ? 'Auto NSFW LoRA' : 'No LoRA'
  const needle = query.trim().toLowerCase()
  const addable = installed.filter((one) => !loras.some((own) => own.name === one.name) && (!needle || `${one.name} ${one.title}`.toLowerCase().includes(needle))).slice(0, 40)
  return <Popover.Root>
    <Popover.Trigger asChild>
      <Button variant="ghost" aria-label="LoRAs" title={loras.map((one) => titleOf(one.name)).join(', ') || label} className={SEGMENT}>
        {label}<ChevronDown className="size-4 opacity-50" />
      </Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content align="start" sideOffset={6} collisionPadding={12} className="z-50 w-[26rem] space-y-3 rounded-lg border border-border bg-popover p-3 text-popover-foreground shadow-xl outline-none">
        <div className="flex items-center justify-between"><span className="text-sm font-medium">LoRAs on {meta.label}</span>
          {choice?.loras ? <button type="button" onClick={() => set({ ...choice, loras: undefined })} className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"><RotateCcw className="size-3" />As it comes</button> : null}
        </div>
        {auto ? <p className="text-xs text-muted-foreground">The first installed NSFW video LoRA is used. Add one to pick your own.</p> : null}
        {loras.length
          ? <ul className="space-y-2">{loras.map((lora, index) => {
            const page = (installed.find((one) => one.name === lora.name) as { strength?: { recommended?: number | null } | null } | undefined)?.strength?.recommended
            const shown = lora.strength ?? (typeof page === 'number' ? page : 1)
            const put = (strength: number | null) => setLoras(loras.map((one, at) => at === index ? { ...one, strength } : one))
            return <li key={lora.name} className="space-y-1 rounded-md border border-border px-2.5 py-2">
              <div className="flex items-start gap-2"><span className="min-w-0 flex-1 text-sm break-words">{titleOf(lora.name)}</span>
                <button type="button" aria-label={`Remove ${titleOf(lora.name)}`} onClick={() => setLoras(loras.filter((_, at) => at !== index))} className="grid size-6 shrink-0 place-items-center rounded text-muted-foreground hover:bg-muted hover:text-destructive"><X className="size-3.5" /></button>
              </div>
              <div className="flex items-center gap-2">
                <input type="range" min={-2} max={2} step={0.05} value={shown} aria-label={`${titleOf(lora.name)} strength`} onChange={(event) => put(Number(event.target.value))} className={cn('flex-1 accent-primary', lora.strength === null && 'opacity-60')} />
                <span className="w-10 text-right text-sm tabular-nums">{shown.toFixed(2)}</span>
                {lora.strength === null ? <span className="w-12 text-xs text-muted-foreground">page</span> : <button type="button" onClick={() => put(null)} className="w-12 text-left text-xs text-primary hover:underline" title="Follow the strength its page recommends">page</button>}
              </div>
            </li>
          })}</ul>
          : null}
        <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Find a LoRA to add" aria-label="Find a LoRA"
          className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring" />
        <ul className="max-h-64 space-y-0.5 overflow-y-auto">
          {addable.map((one) => <li key={one.name}><button type="button" onClick={() => { setLoras([...loras, { name: one.name, strength: null }]); setQuery('') }}
            className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm hover:bg-muted"><Plus className="size-3.5 shrink-0 text-primary" /><span className="min-w-0 break-words">{one.title || fileTitle(one.name)}</span></button></li>)}
          {!addable.length ? <li className="px-2 py-1.5 text-sm text-muted-foreground">{installed.length ? 'No match.' : 'No H3 LoRAs installed.'}</li> : null}
        </ul>
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
