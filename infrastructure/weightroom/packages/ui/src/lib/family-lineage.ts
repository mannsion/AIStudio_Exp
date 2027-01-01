import type { Family } from '../../../core/src/types.ts'
import type { FamilyLineageEntry } from '../components/family-badge.tsx'

/** Walks `Family.parent` (root-first) for `FamilyBadge`'s lineage tooltip — no family names hard-coded. */
export function buildFamilyLineage(familyId: string, families: readonly Family[]): FamilyLineageEntry[] {
  const byId = new Map(families.map((family) => [family.id, family]))
  const chain: FamilyLineageEntry[] = []
  let current = byId.get(familyId)
  const seen = new Set<string>()
  while (current && !seen.has(current.id)) {
    seen.add(current.id)
    chain.unshift({ id: current.id, label: current.label })
    current = current.parent ? byId.get(current.parent) : undefined
  }
  return chain
}
