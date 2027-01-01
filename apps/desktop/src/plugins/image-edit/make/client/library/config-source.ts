import type { PictureSetup } from '~/lib/picture-setup'
import type { ResolvedScopeConfig, ScopeKey, ScopeSetup } from '~/plugins/image-edit/make/contracts/types'
import { SETUP_FIELDS } from '~/plugins/image-edit/make/domain/scopes'

/** What a scope's setup applies to, said in the /config dialog under its title. */
export const SCOPE_DESCRIPTIONS: Record<ScopeKey['kind'], string> = {
  folder: 'Everything inside this folder uses these. Fields left alone inherit from the folder above and the workspace’s setup for the engine.',
  session: 'This session’s images use these. Fields left alone inherit from its folder and the workspace’s setup for the engine.',
}

/** The fields of a picture setup a Make scope keeps: its engine included; the prompting preset follows the model, so it is never a scope field. */
export function scopeFieldsOf(setup: PictureSetup | null | undefined): Partial<ResolvedScopeConfig> {
  const fields: Record<string, unknown> = {}
  for (const field of SETUP_FIELDS) {
    const value = setup?.[field]
    if (value !== undefined) fields[field] = value
  }
  return fields as Partial<ResolvedScopeConfig>
}

/**
 * A complete draft for `saveScopeConfig`: what the scope inherits, with what it sets itself on top. The server keeps only
 * what differs from the inherited values (`ownOverrides`), so a field left alone keeps following the levels above it.
 */
export function scopeDraftOf(setup: ScopeSetup, own: PictureSetup | null | undefined): ResolvedScopeConfig {
  return { ...setup.inherited, engine: setup.engine, ...scopeFieldsOf(own) }
}

