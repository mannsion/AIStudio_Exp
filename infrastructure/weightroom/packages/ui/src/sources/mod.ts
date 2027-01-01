import type { SourceId } from '../../../core/src/types.ts'
import { civitaiSource } from './civitai/mod.ts'
import { huggingFaceSource } from './huggingface/mod.ts'
import { modelScopeSource } from './modelscope/mod.ts'
import type { SourceModule } from './shared.tsx'

/**
 * The Browse section's sources, one module each (its filters, cards and detail over the shared
 * pieces in `shared.tsx`). Adding a source is a module here plus its `Source` and query builder on
 * the server.
 */
export const SOURCE_MODULES: Record<SourceId, SourceModule> = {
  civitai: civitaiSource,
  hf: huggingFaceSource,
  modelscope: modelScopeSource,
}

export { civitaiSource, huggingFaceSource, modelScopeSource }
export * from './civitai/mod.ts'
export * from './huggingface/mod.ts'
export * from './modelscope/mod.ts'
export { BrowseResults, FitsPanel, PreflightPanel, type SourceBrowserProps, type SourceModule, useVersionDownload } from './shared.tsx'
