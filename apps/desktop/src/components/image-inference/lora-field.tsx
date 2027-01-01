import type { ReactNode } from 'react'
import { FormField } from '~/components/forms/field'
import { useEngines } from '~/lib/catalog/context'
import type { ImageModelOption } from '~/lib/image-inference/catalog'
import type { LoraStep } from '~/lib/image-inference/loras'
import { usePolicies } from '~/lib/policies/context'
import { LoraTreeEditor } from './lora-tree-editor'
import { findFor, NoneInstalled, useImageCatalog } from './pieces'

/**
 * The LoRA tree of one engine choice: the installed LoRAs of the engine (the model's family first), the chain's steps and
 * their strengths. Says so when weightroom has no LoRA for the engine.
 */
export function LoraField({ id, engineId, model, value, hidden, mark, onChange, onClose }: {
  id: string; engineId: string; model: ImageModelOption | null; value: LoraStep[]; hidden: Set<string>
  mark?: ReactNode
  onChange: (loras: LoraStep[]) => void
  onClose?: () => void
}) {
  const policies = usePolicies()
  const engine = useEngines().imageEngine(engineId)
  const catalog = useImageCatalog(engineId)
  const data = catalog.data
  const loras = data?.loras ?? []
  return <FormField size="sm" label="LoRA tree" htmlFor={`${id}-lora`} mark={mark}>
    {catalog.isPending
      ? null
      : loras.length || value.length
        ? <LoraTreeEditor id={id} policies={policies} model={model} loras={loras} hidden={hidden} value={value} onChange={onChange} />
        : !data?.error ? <NoneInstalled find={findFor(engine, 'lora')} onClose={onClose} action={`Find ${engine.label} LoRAs in Weightroom`}>No {engine.label} LoRA is in Weightroom yet.</NoneInstalled> : null}
  </FormField>
}
