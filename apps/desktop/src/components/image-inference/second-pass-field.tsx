import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useMemo } from 'react'
import { FormField } from '~/components/forms/field'
import { NumberBox } from '~/components/ui/number-input'
import { Segmented } from '~/components/ui/segmented'
import { errorMessage } from '~/lib/format'
import { imageModelCatalogQuery, modelSizesQuery, recipeInfoQuery } from '~/lib/image-inference/api'
import { type ModelLook, outputSize, refineChoiceOf, type RefineChoice, type RefineSettings, type RefineUpscaler, resolveRefine, resolveUpscaler } from '~/lib/image-inference/refine'
import { usePolicies } from '~/lib/policies/context'

type Size = { width: number; height: number }

/** The second pass's ways to enlarge a picture, as the dialogs word them; Auto says which model it picks for the checkpoint once that is known. */
const upscalerOptions = (look: ModelLook | undefined): { value: RefineUpscaler; label: string }[] => [
  { value: 'auto', label: look ? `Auto (${resolveUpscaler('auto', look)} for this model)` : 'Auto' },
  { value: 'latent', label: 'Latent' }, { value: 'photo', label: 'Photo model' }, { value: 'art', label: 'Art model' },
]

/**
 * What decides an automatic upscaler for a checkpoint, as the server decides it (`modelLookOf`): the tags of its source page (the
 * installed catalog) and the model assistant's summary of it (Weightroom); the checkpoint is the one named by its id, else its
 * name, else the engine's default. undefined until they are read.
 */
export function useModelLook(engineId: string, model: { id?: string; name?: string | null }): ModelLook | undefined {
  const policies = usePolicies()
  const catalog = useQuery(imageModelCatalogQuery(engineId, policies)).data
  const option = catalog?.models.find((item) => model.id ? item.id === model.id : item.name === (model.name || catalog.defaultModel))
  const profile = useQuery(recipeInfoQuery(option?.id, [])).data?.model?.profile
  return option ? { tags: option.tags ?? null, summary: profile?.summary ?? null } : undefined
}

const same = (a: RefineSettings, b: RefineSettings) => a.scale === b.scale && a.strength === b.strength && a.upscaler === b.upscaler && (a.steps ?? null) === (b.steps ?? null)

/**
 * The Second pass row of an engine that has one (`engine.refine`, which is `declared`): Off, or On with its Scale, Strength,
 * Upscaler and optional Steps, and the size it makes. The picture is drawn at the size chosen, enlarged and redrawn lightly with
 * the same prompt, LoRAs and seed. On with the engine's own default is stored as none (it keeps following the default); Off is
 * stored as off. `size` is the draft's drawing size: null Auto (the model's native size), `undefined` where the size is not
 * known here (a hero's is chosen elsewhere), which leaves the size line out. The shared /config dialog and the video looks use it.
 */
export function SecondPassField({ id, declared, value, modelId, modelName, engineId, size, mark, onChange }: {
  id: string; declared: RefineSettings; value: RefineChoice | null | undefined; modelId?: string; modelName?: string | null; engineId: string
  size: Size | null | undefined; mark?: ReactNode; onChange: (next: RefineChoice | null) => void
}) {
  const policies = usePolicies()
  const bounds = policies.images.refine
  const active = resolveRefine(declared, value)
  const look = useModelLook(engineId, { id: modelId, name: modelName })
  const native = useQuery({ ...modelSizesQuery(modelId, engineId), enabled: size === null }).data?.native
  const drawn = size === undefined ? null : size ?? (native ? { width: native[0], height: native[1] } : null)
  const choose = (next: RefineSettings | null) => onChange(next === null ? { mode: 'off' } : same(next, declared) ? null : refineChoiceOf(next))
  const set = (patch: Partial<RefineSettings>) => { if (active) choose({ ...active, ...patch }) }
  // the size the second pass makes of the drawn one, or why it cannot (past the largest image)
  const result = useMemo((): { size: Size | null; error: string | null } | null => {
    if (!active || !drawn) return null
    try { return { size: outputSize(drawn, active, policies.images.dimensions), error: null } } catch (error) { return { size: null, error: errorMessage(error) } }
  }, [active, drawn, policies.images.dimensions])
  const round = (number: number) => Math.round(number * 100) / 100
  return <FormField size="sm" label="Second pass" mark={mark}>
    <Segmented label="Second pass" value={active ? 'on' : 'off'} onChange={(next) => choose(next === 'on' ? declared : null)} options={[{ value: 'off', label: 'Off' }, { value: 'on', label: 'On' }]} />
    {active
      ? <>
          <div className="flex flex-wrap items-end gap-4">
            <FormField size="sm" label="Scale" htmlFor={`${id}-refine-scale`}>
              <NumberBox id={`${id}-refine-scale`} ariaLabel="Second pass scale" value={active.scale} min={bounds.scale.min} max={bounds.scale.max} step={0.05} unit="×" className="h-7 w-20"
                onCommit={(scale) => set({ scale: round(scale) })} />
            </FormField>
            <FormField size="sm" label="Strength" htmlFor={`${id}-refine-strength`}>
              <NumberBox id={`${id}-refine-strength`} ariaLabel="Second pass strength" value={active.strength} min={bounds.strength.min} max={bounds.strength.max} step={0.01} className="h-7 w-20"
                onCommit={(strength) => set({ strength: round(strength) })} />
            </FormField>
            <FormField size="sm" label="Steps" htmlFor={`${id}-refine-steps`}>
              <NumberBox id={`${id}-refine-steps`} ariaLabel="Second pass steps" allowEmpty integer value={active.steps} min={policies.images.steps.min} max={policies.images.steps.max} placeholder="Same" className="h-7 w-20"
                onCommit={(steps) => set({ steps })} />
            </FormField>
          </div>
          <FormField size="sm" label="Upscaler">
            <Segmented label="Second pass upscaler" value={active.upscaler} options={upscalerOptions(look)} onChange={(upscaler) => set({ upscaler })} />
          </FormField>
          {result?.error ? <p role="alert" className="text-small text-amber-700 dark:text-amber-300">{result.error}</p>
            : result?.size && drawn ? <p className="text-small text-foreground">Draws at {drawn.width}×{drawn.height}, comes out at {result.size.width}×{result.size.height}.</p>
            : <p className="text-small text-foreground">Enlarges the drawn picture ×{active.scale}.</p>}
        </>
      : <p className="text-small text-muted-foreground">Pictures come out at the size drawn.</p>}
    <p className="text-small text-muted-foreground">
      Draws at the size above, enlarges it and redraws it lightly with the same prompt, LoRAs and seed, so faces and small details get the pixels the model's own size cannot give them; it takes about twice as long. Strength is how much the redraw changes (0.3–0.45 keeps the picture). Latent enlarges inside the model; the photo and art models are 4× upscalers (the ones Image Edit's enhance uses, fetched on first use) that give the redraw a cleaner start, art for anime, illustrations and renders, photo for realistic pictures (the art model smooths skin to wax). Auto picks the photo model for a checkpoint tagged realistic and the art model for the rest. Steps empty: the first pass's.
    </p>
  </FormField>
}
