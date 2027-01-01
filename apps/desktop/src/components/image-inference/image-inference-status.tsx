import { ImageIcon } from 'lucide-react'
import type { ActiveImageInference } from '~/lib/image-inference/config'
import { editsSeparately, engineSummary } from '~/lib/image-inference/instructions'
import { treeLabel, type LoraStep } from '~/lib/image-inference/loras'
import { cn } from '~/lib/utils'

/** The tree's shape inline for a short tree, else a flattened LoRA count. */
const loraSuffix = (tree: readonly LoraStep[], flatCount: number) =>
  flatCount === 0 ? '' : tree.length <= 2 ? ` + ${treeLabel(tree)}` : ` + ${flatCount} LoRAs`

/**
 * The image engine and model, compact, under a model chip; clicking opens /config. `error` is truthy when the settings or
 * the docs could not be read (the query's error). `pinnedTitle` names the engine line a session is pinned to, in place of
 * the engine label ("SDXL › Illustrious · novaAnimeXL + 2 LoRAs"); `noLineModel` names that line (its short name) when it
 * has no model installed, which its runs need.
 */
export function ImageInferenceStatusView({ active, loading, error, pinnedTitle, noLineModel, onOpen }: {
  active: ActiveImageInference | null; loading: boolean; error: unknown; pinnedTitle?: string; noLineModel?: string; onOpen: () => void
}) {
  const engine = active ? active.definition : null
  const missing = Boolean(noLineModel) || Boolean(active && engine && !active.model.name && engine.model.required)
  const model = active?.model.title ?? active?.model.name?.split('/').pop() ?? 'default model'
  const text = !active || !engine
    ? error && !loading ? 'Image engine unavailable' : 'Reading the image engine…'
    : noLineModel
      ? `${pinnedTitle ?? engine.label} · no ${noLineModel} ${engine.model.label.toLowerCase()} installed`
      : `${pinnedTitle ?? engine.label} · ${missing ? `no ${engine.model.label.toLowerCase()} chosen` : model}${loraSuffix(active.loraTree, active.loras.length)}${editsSeparately(active) ? ` · edits: ${active.edit.definition.label}` : ''}`
  const title = active && engine
    ? noLineModel
      ? `Nothing runs until a ${noLineModel} ${engine.model.label.toLowerCase()} is installed: download one in Models, or ask the agent to find one. Type /config to change.`
      : `${engineSummary(active)}. Prompts: ${active.preset.label}.${editsSeparately(active) ? ` Edits: ${engineSummary(active.edit)}.` : ''} Type /config to change.`
    : undefined
  return <button type="button" onClick={onOpen} title={title} className="flex w-full items-center gap-2 border-b border-border px-3 py-1.5 text-left text-small hover:bg-muted/50">
    <ImageIcon className={cn('size-3.5 shrink-0', missing ? 'text-amber-500' : 'text-muted-foreground')} />
    <span className="min-w-0 flex-1 truncate text-muted-foreground">{text}</span>
    <span className="shrink-0 font-mono text-[10px] text-primary">/config</span>
  </button>
}
