import type { ScriptsItem, ScriptsSession } from '../../contracts/types'
import { type DerivedInput, dressedOf } from '../../domain/derive'
import { nameOf } from '../../domain/state'

/**
 * How a dressed look is called on the page: the person and what they wear, by name ("Mia in dress, stockings, boots"); null for
 * an item that is no dressed look.
 */
export function lookLabel(session: ScriptsSession, item: Pick<ScriptsItem, 'recipe'>): string | null {
  const dressed = dressedOf(item)
  if (!dressed) return null
  const person = nameOf(session, dressed.entity)
  const worn = (dressed.wearing ?? []).map((id) => nameOf(session, id).toLowerCase()).filter(Boolean)
  return worn.length ? `${person} in ${worn.join(', ')}` : person
}

/** A shot input's name: a dressed look's person and what they wear, else the input's own label. */
export const inputLabel = (session: ScriptsSession | null, input: Pick<DerivedInput, 'label'>, item: ScriptsItem | null): string =>
  (session && item ? lookLabel(session, item) : null) ?? input.label
