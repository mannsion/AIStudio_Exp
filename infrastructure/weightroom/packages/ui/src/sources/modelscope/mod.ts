import type { SourceModule } from '../shared.tsx'
import { ModelScopeBrowser } from './browser.tsx'

export const modelScopeSource: SourceModule = { id: 'modelscope', label: 'ModelScope', Browser: ModelScopeBrowser }

export { ModelScopeBrowser }
export { ModelScopeCardSkeleton, ModelScopeFactBadges, ModelScopeModelCard } from './card.tsx'
export { ModelScopeDetail } from './detail.tsx'
export { MODELSCOPE_FILTERS, ModelScopeFilterBar, type ModelScopeFilters } from './filters.tsx'
