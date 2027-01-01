import type { ReactNode } from 'react'
import { FormField } from '~/components/forms/field'
import { ErrorLine } from '~/components/ui/alert'
import { Combobox, type ComboboxOption } from '~/components/ui/combobox'
import { Select } from '~/components/ui/select'
import { LoadingLine } from '~/components/ui/empty-state'
import { useEngines } from '~/lib/catalog/context'
import { HIDDEN_BY_NSFW_REASON } from '~/lib/models-policy/policy'
import { lineDefaultModel, lineModels } from '~/lib/image-inference/lines'
import { type ImagePrompting, presetFor } from '~/lib/image-inference/prompting'
import { useRemembered } from '~/store/app-store'
import { FindInWeightroom, fileName, findFor, NoneInstalled, useImageCatalog } from './pieces'

/** A pinned engine line: its engine, its preset (null: the engine's own line) and its title. */
export type PinnedLine = { engine: string; preset: string | null; title: string }

/** The pinned line as a line id's engine and preset, or null while the prompting docs are not read. */
export function pinnedLine(line: PinnedLine | undefined, prompting: ImagePrompting | undefined): { engine: string; preset: string } | null {
  if (!line || !prompting) return null
  const preset = line.preset ?? prompting[line.engine]?.presets[0]?.id
  return preset ? { engine: line.engine, preset } : null
}

/**
 * The model of one engine choice, chosen by family from what weightroom has installed. A pinned line lists only its own
 * models: an installed model of another line that the choice holds is shown as off the line, to be changed. An empty choice
 * says which model it runs (the line's or the engine's default). Shared by /config and the picture-setup editor.
 */
export function ModelField({ id, engineId, prompting, line, value, hidden, mark, onChange, onClose }: {
  id: string; engineId: string; prompting: ImagePrompting | undefined; line?: PinnedLine; value: string; hidden: Set<string>
  /** What the row says about where its value comes from (the mark at the label's right end). */
  mark?: ReactNode
  onChange: (name: string) => void
  /** Closes the dialog around the field before a Weightroom link opens. */
  onClose?: () => void
}) {
  const engine = useEngines().imageEngine(engineId)
  const [modelSearch, setModelSearch] = useRemembered(`image-inference.${id}.model-search`)
  // how the list is sorted (shared by every model picker): by name, or by when the model entered the library
  const [sort, setSort] = useRemembered('image-inference.model-sort', 'name')
  const catalog = useImageCatalog(engineId)
  const data = catalog.data
  const installed = data?.models ?? []
  const onLine = pinnedLine(line, prompting)
  const models = onLine && prompting ? lineModels(prompting, onLine, data) : installed
  const pending = catalog.isPending || (line !== undefined && !onLine)

  const model = installed.find((option) => option.name === value) ?? null
  const offLine = Boolean(onLine && model && !models.includes(model))
  const presets = prompting?.[engineId]?.presets ?? []
  const preset = presets.length ? presetFor(presets, model?.lineage ?? []) : null
  const modelLabel = engine.model.label.toLowerCase()
  const findModels = findFor(engine, 'model')
  // what an empty choice runs: the line's default model, else the engine's
  const runs = line ? (onLine && prompting ? lineDefaultModel(prompting, onLine, data) : null) : data?.defaultModel ?? null
  const standardModel = data?.standardModel ?? null
  // the engine's own model is missing and this is the installed one standing in for it
  const standsIn = Boolean(model && standardModel && !standardModel.installed && value === data?.defaultModel)
  const unavailable = (name: string) => hidden.has(name) ? HIDDEN_BY_NSFW_REASON : 'Not installed'

  const byDate = sort === 'acquired-desc' || sort === 'acquired-asc'
  const sorted = [...models].sort((a, b) => {
    if (byDate) { const order = (b.acquiredAt ?? '').localeCompare(a.acquiredAt ?? ''); return sort === 'acquired-desc' ? order : -order }
    const order = a.title.localeCompare(b.title, undefined, { sensitivity: 'base' })
    return sort === 'name-desc' ? -order : order
  })
  // sorted by date the list is one run, newest (or oldest) first; by name it stays grouped by family
  const modelOptions: ComboboxOption[] = sorted.map((option) => ({
    value: option.name, label: option.title, ...(byDate ? {} : { group: option.familyLabel ?? 'Other' }),
    detail: `${fileName(option.name)}${option.acquiredAt ? ` · ${option.acquiredAt.slice(0, 10)}` : ''}${option.name === standardModel?.name ? ` · ${engine.label}'s standard model` : ''}`,
  }))
  const sortBox = <Select aria-label="Sort models" value={sort} onChange={(event) => setSort(event.target.value)} containerClassName="w-auto shrink-0" className="h-7 text-small">
    <option value="name">Name A→Z</option>
    <option value="name-desc">Name Z→A</option>
    <option value="acquired-desc">Newest</option>
    <option value="acquired-asc">Oldest</option>
  </Select>
  if (value && (!model || offLine) && !pending) modelOptions.unshift({
    value, label: fileName(value), detail: value,
    group: offLine && !hidden.has(value) ? `Not on ${line?.title ?? engine.label}` : unavailable(value),
  })

  return <FormField size="sm" label={engine.model.label} htmlFor={`${id}-model`} mark={mark}>
    {pending
      ? <LoadingLine what="installed models" className="text-small" />
      : modelOptions.length
        ? <Combobox id={`${id}-model`} aria-label={engine.model.label} value={value} options={modelOptions}
            placeholder={runs ? `Default: ${fileName(runs)}` : `Choose a ${modelLabel}`}
            searchPlaceholder="Filter by name, family or file" emptyText={`No ${modelLabel} matches`} search={modelSearch} onSearchChange={setModelSearch}
            header={sortBox} onChange={onChange} />
        : null}
    {pending || data?.error ? null
      : !models.length ? <NoneInstalled find={findModels} onClose={onClose} action={`Find ${engine.label} models in Weightroom`}>{line ? `No ${line.title} ${modelLabel} is in Weightroom yet.` : `No ${engine.label} ${modelLabel} is in Weightroom yet.`}</NoneInstalled>
      : value && hidden.has(value) ? <ErrorLine variant="inline" message={`${HIDDEN_BY_NSFW_REASON}: choose another ${modelLabel}.`} />
      : value && offLine && line ? <p role="alert" className="text-small text-amber-700 dark:text-amber-300">{fileName(value)} is not a {line.title} model. Choose one of the {line.title} models above, or <FindInWeightroom find={findModels} onClose={onClose}>find more</FindInWeightroom>.</p>
      : value && !model ? <p role="alert" className="text-small text-amber-700 dark:text-amber-300">{fileName(value)} isn't in Weightroom. Choose one of the installed models above, or <FindInWeightroom find={findModels} onClose={onClose}>find more</FindInWeightroom>.</p>
      : null}
    {standsIn && standardModel ? <p className="text-small text-muted-foreground">{engine.label}'s standard model ({fileName(standardModel.name)}) isn't installed, so it uses this one.</p> : null}
    {model && preset
      ? <p className="text-small text-muted-foreground">Prompts: {preset.label} ({preset.style === 'tags' ? 'tags' : preset.style === 'phrases' ? 'short phrases' : 'descriptive paragraph'}){preset.qualityTags.length ? `; "${preset.qualityTags.join(', ')}" is added in front` : ''}.</p>
      : null}
  </FormField>
}
