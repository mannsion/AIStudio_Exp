import type { ComponentType } from 'react'
import { createCapability } from '../host/capabilities'

/** Models of some families and kinds, in Weightroom's vocabulary (an engine role's: `src/lib/engines`), for Browse to find. */
export type ModelLibraryFind = { families: readonly string[]; kinds: readonly string[] }

/**
 * `open('browse', find)` opens Browse already filtered to what fits there; `openRoute` opens one Browse location (a model
 * page `civitai/376130`, or `civitai?family=krea2&kind=lora`); `Frame` is the library itself, signed in, showing a
 * Browse location and following it as it changes (an agent's model scout, watched live).
 */
export type ModelLibraryNavigation = {
  open(page: string, find?: ModelLibraryFind): Promise<void>
  openRoute(route: string): Promise<void>
  Frame: ComponentType<{ route: string | null }>
}
export const modelLibraryNavigation = createCapability<ModelLibraryNavigation>('model-library-navigation', 3)
