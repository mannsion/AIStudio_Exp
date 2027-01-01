import type { SourceModule } from '../shared.tsx'
import { CivitaiBrowser } from './browser.tsx'

/** Civitai's browser: its filters (`filters.tsx`), image-first cards (`card.tsx`), results and detail (`browser.tsx`). */
export const civitaiSource: SourceModule = { id: 'civitai', label: 'Civitai', Browser: CivitaiBrowser }

export { CivitaiBrowser }
export { AccessBadge, BaseModelBadge, CivitaiModelCard, civitaiTypeLabel } from './card.tsx'
export { CIVITAI_FILTERS, CivitaiFilterBar, type CivitaiFilters } from './filters.tsx'
