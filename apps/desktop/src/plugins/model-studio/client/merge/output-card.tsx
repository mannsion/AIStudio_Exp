import { FormField } from '~/components/forms/field'
import { NumberBox } from '~/components/ui/number-input'
import { Segmented } from '~/components/ui/segmented'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import type { MergeArchitectureId, MergeOutput, MergeRecipe } from '~/plugins/model-studio/contracts/merge'
import { PanelHead } from './components-card'

/** Architectures whose layers Weightroom knows how to quantize to INT8 ConvRot, which the fast preview needs. */
const FAST_PREVIEW: MergeArchitectureId[] = ['krea2', 'qwen-image-2.1', 'flux3-klein']

/** The output in a few words, for the chip that opens this panel. */
export function outputSummary(recipe: MergeRecipe | null): string {
  if (!recipe) return 'Precision'
  return `Saved as ${recipe.output.dtype}${recipe.output.preview === 'int8' ? ' · fast INT8 tests' : ''}${recipe.output.clamp ? ' · clamped' : ''}`
}

/**
 * Output: the precision merged weights are held and saved at, the fast preview, the device and the random seed some
 * methods use. Saving always merges again at the full precision chosen here, whatever the preview was. Hosted in the
 * bottom bar's popover.
 */
export function OutputCard({ recipe, architecture, onChange }: {
  recipe: MergeRecipe | null
  architecture: MergeArchitectureId | null
  onChange: (update: (recipe: MergeRecipe) => MergeRecipe, label?: string) => void
}) {
  if (!recipe) return <div className="space-y-3"><PanelHead title="Output" /><p className="text-small text-muted-foreground">Available once the experiment has a model.</p></div>
  const output = recipe.output
  const set = (change: Partial<MergeOutput>) => onChange((current) => ({ ...current, output: { ...current.output, ...change } }), 'output')
  const fast = architecture !== null && FAST_PREVIEW.includes(architecture)
  return <div className="space-y-3" data-merge="output-card">
    <PanelHead title="Output" hint="How the merged weights are held, saved and combined." />
    <FormField size="sm" label="Precision" hint="What the merged weights are held and saved as. bf16 is the usual choice; fp32 doubles the size.">
      <Segmented label="Precision" value={output.dtype} onChange={(dtype) => set({ dtype })} options={[{ value: 'bf16', label: 'bf16' }, { value: 'fp16', label: 'fp16' }, { value: 'fp32', label: 'fp32' }]} />
    </FormField>
    <label className="flex items-start justify-between gap-3">
      <span className="min-w-0">
        <span className="block text-small font-medium">Fast preview (INT8)</span>
        <span className="block text-[10px] text-muted-foreground">{fast ? 'Keeps the candidate in RAM as a quantized copy: half the memory and faster test renders. Saving still merges at full precision.' : 'Not available for this architecture: it has no INT8 recipe.'}</span>
      </span>
      <Switch checked={output.preview === 'int8' && fast} disabled={!fast} onCheckedChange={(on) => set({ preview: on ? 'int8' : 'full' })} aria-label="Fast preview" />
    </label>
    <div className="grid gap-3 sm:grid-cols-2">
      <FormField size="sm" label="Device" hint="Where tensors are combined. Auto uses the GPU when there is one.">
        <Select aria-label="Device" value={output.device} onChange={(event) => set({ device: event.target.value as MergeOutput['device'] })} className="h-8">
          <option value="auto">Auto</option><option value="cuda">GPU</option><option value="cpu">CPU (slow, needs no VRAM)</option>
        </Select>
      </FormField>
      <FormField size="sm" label="Seed" hint="Random methods (DARE, DELLA) drop the same weights for the same seed.">
        <NumberBox value={output.seed} integer min={0} max={2147483647} ariaLabel="Seed" className="w-full" onCommit={(seed) => set({ seed })} />
      </FormField>
    </div>
    <label className="flex items-start justify-between gap-3">
      <span className="min-w-0">
        <span className="block text-small font-medium">Clamp</span>
        <span className="block text-[10px] text-muted-foreground">Keeps every merged weight within the range of the weights it was made from. Guards against outliers; usually off.</span>
      </span>
      <Switch checked={output.clamp} onCheckedChange={(clamp) => set({ clamp })} aria-label="Clamp" />
    </label>
  </div>
}
