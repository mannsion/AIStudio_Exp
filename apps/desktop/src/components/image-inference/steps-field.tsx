import { useQuery } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { FormField } from '~/components/forms/field'
import { NumberBox } from '~/components/ui/number-input'
import { useEngines } from '~/lib/catalog/context'
import { recipeInfoQuery } from '~/lib/image-inference/api'
import { predictionFactsOf, presetSteps } from '~/lib/image-inference/config'
import type { ImageModelOption } from '~/lib/image-inference/catalog'
import { type ImagePrompting, presetFor } from '~/lib/image-inference/prompting'
import { profileWarnings, resolveRecipe } from '~/lib/image-inference/recipe'
import { type LoraStep, loraNames } from '~/lib/image-inference/loras'
import { usePolicies } from '~/lib/policies/context'
import { groupedSources, useImageCatalog } from './pieces'

/**
 * The Steps of one engine choice: an empty box runs the model's recipe, else the preset's steps, else the engine workflow's own
 * default (`role` picks its generate or its edit workflow); a value is the one step count the choice runs with. Says what runs
 * and from where, with the model's recipe and its warnings when Weightroom has them. `owner` names an owner's own Steps
 * setting (a hero's) that generations use before the engine's default.
 */
export function StepsField({ id, engineId, prompting, model, loras, role, value, owner, mark, onChange }: {
  id: string; engineId: string; prompting: ImagePrompting | undefined; model: ImageModelOption | null; loras: LoraStep[]
  role: 'generate' | 'edit'
  value: number | null
  owner?: string
  mark?: ReactNode
  onChange: (steps: number | null) => void
}) {
  const policies = usePolicies()
  const engine = useEngines().imageEngine(engineId)
  const data = useImageCatalog(engineId).data
  const presets = prompting?.[engineId]?.presets ?? []
  const preset = presets.length ? presetFor(presets, model?.lineage ?? []) : null

  // the sampling recipe the choice resolves to (without the Steps below): the model's and any fixed-recipe LoRA's, from Weightroom
  const loraOptions = loraNames(loras).map((loraName) => (data?.loras ?? []).find((option) => option.name === loraName)).filter((option): option is NonNullable<typeof option> => !!option)
  const recipeInfo = useQuery(recipeInfoQuery(model?.id, loraOptions.map((option) => option.id))).data
  // an owner's own Steps setting (a hero's) comes before the engine's default for generations; otherwise the engine
  // workflow's own default (generate or edit) is what an empty box runs after the model's recipe and the preset
  const ownerSteps = role === 'generate' ? owner ?? null : null
  const engineSteps = ownerSteps ? null : (role === 'edit' ? data?.editSteps : data?.defaultSteps) ?? null
  const recipeInput = recipeInfo && preset ? {
    modelSampling: recipeInfo.model?.sampling ?? null, profile: recipeInfo.model?.profile ?? null, configSteps: null, preset, sampling: {}, workflowSteps: engineSteps, engine: engineId, model: model ? predictionFactsOf(model) : undefined,
    loras: loraOptions.map((option, index) => ({ name: option.name, title: option.title, sampling: recipeInfo.loras[index]?.sampling ?? null, profile: recipeInfo.loras[index]?.profile ?? null })),
  } : null
  const recipe = recipeInput ? resolveRecipe(recipeInput) : null
  // a recipe of the model's own (or a turbo LoRA's), as opposed to the preset's or the engine's default steps
  const modelRecipe = recipe && (recipe.basis === 'model' || recipe.basis === 'turbo-lora') ? recipe : null
  const presetStepCount = preset ? presetSteps(preset) : null
  // what an empty box runs, and from where (null while it depends on the owner's own setting or is not known yet)
  const emptySteps = recipe ? recipe.steps : presetStepCount ?? engineSteps
  const emptyFrom = modelRecipe?.steps != null ? 'the model\'s recipe' : presetStepCount != null ? `the ${preset!.label} preset` : `${engine.label}'s default`
  // only the model assistant's findings, quoted from the models' own pages
  const recipeWarnings = recipeInput ? profileWarnings(recipeInput) : []

  return <FormField size="sm" label="Steps" htmlFor={`${id}-steps`} mark={mark}>
    <NumberBox id={`${id}-steps`} ariaLabel="Steps" allowEmpty integer value={value} min={policies.images.steps.min} max={policies.images.steps.max} className="h-7 w-28"
      placeholder={emptySteps == null ? 'Default' : modelRecipe?.steps != null ? `Recipe: ${emptySteps}` : presetStepCount != null ? `Model: ${emptySteps}` : `Default: ${emptySteps}`}
      onCommit={(next) => onChange(next)} />
    {/* the one step count the next image runs with, and why */}
    {value != null
      ? <p className="text-small text-foreground">Runs {value} steps, set here.{modelRecipe?.steps != null && modelRecipe.steps !== value ? ` The model's recipe says ${modelRecipe.steps}: empty the box to use it.` : ''}</p>
      : emptySteps != null
        ? <p className="text-small text-foreground">Runs {emptySteps} steps, {emptyFrom}.</p>
        : <p className="text-small text-muted-foreground">Leave empty for the model's own steps{ownerSteps ? `, else ${ownerSteps}` : ''}.</p>}
    {modelRecipe && modelRecipe.steps != null
      ? <div className="space-y-1 rounded-md border border-border px-3 py-2 text-small text-muted-foreground">
          <p>Model's recipe: {modelRecipe.steps} steps{modelRecipe.sampler ? `, ${modelRecipe.sampler}` : ''}{modelRecipe.cfg != null ? `, cfg ${modelRecipe.cfg}` : ''}{modelRecipe.schedule ? modelRecipe.schedule.kind === 'scheduler' ? `, "${modelRecipe.schedule.scheduler}" scheduler` : ', its own step pattern' : ''} — from {modelRecipe.basisLabel}.</p>
          {modelRecipe.sources.length ? <p>Source: {groupedSources(modelRecipe.sources)}</p> : null}
        </div>
      : null}
    {recipe && (recipe.sampler || recipe.cfg != null || recipe.scheduler)
      ? <p className="text-small text-muted-foreground">Recipe samples with {[recipe.sampler, recipe.scheduler, recipe.cfg != null ? `cfg ${recipe.cfg}` : null].filter(Boolean).join(', ')}.</p>
      : null}
    {(recipe?.warnings ?? []).filter((warning) => !recipeWarnings.includes(warning)).map((warning) => <p key={warning} role="alert" className="text-small text-amber-700 dark:text-amber-300">{warning}</p>)}
    {recipeWarnings.map((warning) => <p key={warning} role="alert" className="text-small text-amber-700 dark:text-amber-300">{warning}</p>)}
  </FormField>
}
