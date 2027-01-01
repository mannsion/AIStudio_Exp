import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useCallback, useMemo } from 'react'
import { FormField } from '~/components/forms/field'
import { type EngineSizes } from '~/lib/image-inference/config'
import { modelSizesQuery } from '~/lib/image-inference/api'
import { parseSizeText, sizeText } from '~/lib/image-inference/size-text'
import { modelSizeOptions, SizePicker } from './size-picker'

type Size = { width: number; height: number }

/**
 * The Size row: Auto (the engine's default for the model, from Weightroom), the model's other listed sizes (`modelSizeOptions`), or
 * a custom one snapped to its `multipleOf`. Shared by /config and the picture-setup editor; `value` null is Auto.
 */
export function SizeField({ modelId, engineId, value, note, mark, onChange }: {
  modelId?: string; engineId: string; value: Size | null; note?: string; mark?: ReactNode; onChange: (size: Size | null) => void
}) {
  const query = useQuery(modelSizesQuery(modelId, engineId))
  const sizes = query.data
  const isPending = query.isPending && Boolean(modelId)
  const native = sizes?.native
  const options = useMemo(() => modelSizeOptions(sizes as EngineSizes | null | undefined), [sizes])
  const auto = native ? `Auto — ${native[0]}×${native[1]} (${sizes?.basis})` : isPending ? 'Auto — reading the model\'s sizes…' : 'Auto — no size known for this model'
  const pick = useCallback((text: string | null) => {
    const parsed = parseSizeText(text)
    onChange(parsed?.kind === 'size' ? { width: parsed.width, height: parsed.height } : null)
  }, [onChange])
  return <FormField size="sm" label="Size" mark={mark}>
    <SizePicker ariaLabel="Size" value={sizeText(value)} onChange={pick} options={options} auto={auto} allowCustom multiple={sizes?.multipleOf ?? 8} />
    {sizes?.note ? <p className="text-small text-muted-foreground">{sizes.note}</p> : null}
    {!native && !isPending ? <p className="text-small text-muted-foreground">Weightroom knows no size for this model: choose Custom, or set one on the model in Weightroom, before generating.</p> : null}
    {note ? <p className="text-small text-muted-foreground">{note}</p> : null}
  </FormField>
}
