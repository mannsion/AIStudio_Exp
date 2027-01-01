import type { SourceModule } from '../shared.tsx'
import { HfBrowser } from './browser.tsx'

/** Hugging Face's browser: its filters (`filters.tsx`), text-first cards (`card.tsx`), the repo detail with variants (`detail.tsx`). */
export const huggingFaceSource: SourceModule = { id: 'hf', label: 'Hugging Face', Browser: HfBrowser }

export { HfBrowser }
export { formatParameters, HfFactBadges, HfModelCard } from './card.tsx'
export { HfDetail } from './detail.tsx'
export { HF_FILTERS, HfFilterBar, type HfFilters } from './filters.tsx'
