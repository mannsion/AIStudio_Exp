import { TriangleAlert } from 'lucide-react'
import { memo, useCallback, useMemo, useState } from 'react'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import type { EngineSizes } from '~/lib/image-inference/config'
import { areaOf, megapixels, parseSizeText, sizeText, snapSide } from '~/lib/image-inference/size-text'

/**
 * One size chooser for every place a size is picked. It replaces `SizeField` in the image-inference dialog,
 * the clip canvas in Video › Scratch's config dialog, the hero prompt panel's
 * size select with `snapDimension`, the forge panel's `parseSize` and the Image › Edit instruction bar's Size select.
 *
 * Swap in: `<SizePicker value={sizeText(size)} onChange={(text) => save(parseSizeText(text))} options={...} ariaLabel="Size" />`.
 * The value is "WxH", "a:b" or null (auto). `options` are the listed choices (a model's native sizes, H3's shapes, aspects);
 * `auto` is the label of the null choice ("Auto — 2688×1536"; leave it out for no Auto). `allowCustom` adds a Custom choice
 * with width and height boxes snapped to `multiple` within `min`/`max`; `areaLimit` (pixels) shows the area and a warning
 * past it. An option's `group` puts it under a heading in the list (options of one group are listed together, ungrouped first);
 * `current` is the size now in use when `value` is Auto or an aspect: Custom starts from it. Keep `options` and `onChange` stable (memoize them) so the picker does not render again for nothing.
 */
export type SizeOption = { label: string; value: string; detail?: string; group?: string }

export type SizePickerProps = {
  value: string | null
  onChange: (value: string | null) => void
  options: readonly SizeOption[]
  allowCustom?: boolean
  /** Custom sides snap to a multiple of this (default 8). */
  multiple?: number
  min?: number
  max?: number
  /** The most pixels a size should have; a custom size past it shows a warning. */
  areaLimit?: number
  /** The label of the null choice; no Auto choice when absent. */
  auto?: string
  /** The size in use when `value` is null or an aspect: choosing Custom starts from it. */
  current?: { width: number; height: number }
  ariaLabel: string
  disabled?: boolean
  className?: string
}

const ASPECTS = ['1:1', '5:4', '4:5', '4:3', '3:4', '3:2', '2:3', '7:4', '4:7', '16:9', '9:16', '2:1', '1:2', '12:5', '5:12', '21:9', '9:21', '4:1', '1:4']

/** The common ratio a size is (within 3%: model cards round, 2400×1792 is their "4:3"), else a decimal ("1.31:1"). */
export function aspectOf(width: number, height: number): string {
  const ratio = width / height
  const off = (aspect: string) => { const [w, h] = aspect.split(':').map(Number); return Math.abs(ratio / (w / h) - 1) }
  // the closest one (2752×1536 is 16:9, though 7:4 is within 3% too)
  const near = ASPECTS.reduce((best, aspect) => off(aspect) < off(best) ? aspect : best)
  return off(near) <= 0.03 ? near : `${ratio.toFixed(2)}:1`
}

/**
 * A model's sizes as picker options, for every place a model's size is chosen (the image-inference dialog, the hero prompt
 * panel). MiniMax H3's shapes at the model's own size come first, all of them, each named by H3's shape: a picture drawn at
 * one becomes a video's first frame unstretched. On SDXL the 16:9 one, 1344×768, is also one of the model's own sizes; it is
 * listed once, as H3's 16:9. Then the model's own sizes not already listed, by their ratio: an engine's default size class
 * first, past it (`quick`) the full sizes. `portraitFirst` lists portrait sizes first in each group (a hero is a full-body
 * reference).
 */
export function modelSizeOptions(sizes: EngineSizes | null | undefined, { portraitFirst = false }: { portraitFirst?: boolean } = {}): SizeOption[] {
  if (!sizes) return []
  const portrait = (width: number, height: number) => Number(height > width)
  const order = <T,>(items: T[], side: (item: T) => [number, number]) =>
    portraitFirst ? [...items].sort((a, b) => portrait(...side(b)) - portrait(...side(a))) : items
  // H3's sizes in tiers (its standard canvas, 1.5× and 2×), each shape together; then H3's shapes at the model's own size not among them
  const tiers = order(sizes.h3 ?? [], (size) => [size.width, size.height])
  const tierTexts = new Set(tiers.map((size) => sizeText(size)))
  const video = order(sizes.video ?? [], (size) => [size.width, size.height]).filter((size) => !tierTexts.has(sizeText(size)))
  const taken = new Set([...tierTexts, ...video.map((size) => sizeText(size))])
  const own = order(sizes.sizes.map(([width, height], index) => ({ width, height, full: sizes.quick !== undefined && index >= sizes.quick })), (size) => [size.width, size.height])
    .filter((size) => !taken.has(sizeText(size)))
  return [
    ...tiers.map((size): SizeOption => ({ value: sizeText(size)!, label: `${size.width}×${size.height}`, detail: `${size.aspect} · ${size.scale === 1 ? 'H3 standard' : `${size.scale}× H3`}`, group: 'MiniMax H3 sizes' })),
    ...video.map((size): SizeOption => ({ value: sizeText(size)!, label: `${size.width}×${size.height}`, detail: `${size.aspect} · H3 shape at the model's size`, group: 'MiniMax H3 sizes' })),
    ...own.map((size): SizeOption => ({ value: sizeText(size)!, label: `${size.width}×${size.height}`, detail: `${aspectOf(size.width, size.height)}${size.full ? ' · full size' : ''}`, group: 'Model sizes' })),
  ]
}

const AUTO = '\u0000auto'
const CUSTOM = '\u0000custom'

export const SizePicker = memo(function SizePicker({ value, onChange, options, allowCustom = false, multiple = 8, min, max, areaLimit, auto, current, ariaLabel, disabled, className }: SizePickerProps) {
  const listed = options.some((option) => option.value === value)
  const [custom, setCustom] = useState(false)
  // a size that is none of the listed ones is a custom one, whether or not Custom was chosen here
  const isCustom = allowCustom && value !== null && (custom || !listed)
  const parsed = parseSizeText(value)
  const size = parsed?.kind === 'size' ? parsed : null
  const lowest = snapSide(min ?? multiple, multiple, min)
  const fallback = current ?? options.map((option) => parseSizeText(option.value)).find((item) => item?.kind === 'size') ?? { width: lowest, height: lowest }

  const grouped = useMemo(() => {
    const heads: string[] = []
    for (const option of options) if (option.group && !heads.includes(option.group)) heads.push(option.group)
    return { plain: options.filter((option) => !option.group), heads: heads.map((head) => ({ head, items: options.filter((option) => option.group === head) })) }
  }, [options])
  const choose = useCallback((next: string) => {
    if (next === CUSTOM) {
      setCustom(true)
      onChange(sizeText(size ?? { width: fallback.width, height: fallback.height }))
      return
    }
    setCustom(false)
    onChange(next === AUTO ? null : next)
  }, [onChange, size, fallback.width, fallback.height])

  const commit = (side: 'width' | 'height', next: number) => {
    const current = size ?? fallback
    onChange(sizeText({ width: current.width, height: current.height, [side]: snapSide(next, multiple, min, max) }))
  }
  const shown = isCustom ? CUSTOM : value === null ? AUTO : listed ? value : AUTO
  const area = size ? areaOf(size) : 0
  const over = areaLimit !== undefined && area > areaLimit

  return <div className={className ? `space-y-1.5 ${className}` : 'space-y-1.5'}>
    <Select aria-label={ariaLabel} disabled={disabled} className="h-7 text-small" value={shown} onChange={(event) => choose(event.target.value)}>
      {auto !== undefined ? <option value={AUTO}>{auto}</option> : null}
      {grouped.plain.map((option) => <option key={option.value} value={option.value}>{option.label}{option.detail ? ` (${option.detail})` : ''}</option>)}
      {grouped.heads.map(({ head, items }) => <optgroup key={head} label={head}>
        {items.map((option) => <option key={option.value} value={option.value}>{option.label}{option.detail ? ` (${option.detail})` : ''}</option>)}
      </optgroup>)}
      {allowCustom ? <option value={CUSTOM}>Custom…</option> : null}
    </Select>
    {isCustom ? <div className="flex flex-wrap items-center gap-1.5">
      <NumberBox ariaLabel={`${ariaLabel} width`} value={(size ?? fallback).width} min={lowest} max={max} step={multiple} snap={multiple} integer disabled={disabled} className="w-24" onCommit={(next) => commit('width', next)} />
      <span className="text-muted-foreground">×</span>
      <NumberBox ariaLabel={`${ariaLabel} height`} value={(size ?? fallback).height} min={lowest} max={max} step={multiple} snap={multiple} integer disabled={disabled} className="w-24" onCommit={(next) => commit('height', next)} />
      <span className="text-small text-muted-foreground">multiples of {multiple}</span>
    </div> : null}
    {size && (isCustom || areaLimit !== undefined) ? <p className={over ? 'flex items-center gap-1 text-small text-destructive' : 'text-small text-muted-foreground'}>
      {over ? <TriangleAlert className="size-3 shrink-0" /> : null}
      {megapixels(size)}{over && areaLimit !== undefined ? ` — over the ${megapixels({ width: areaLimit, height: 1 }).replace(/ MP$/, '')} MP limit; it may shrink or fail` : ''}
    </p> : null}
  </div>
})
