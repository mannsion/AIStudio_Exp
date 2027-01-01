import { type ReactNode, useContext } from 'react'
import type { AppCatalog } from './schema'
import { stableContext } from '~/lib/stable-context'
import { engineRegistry, type EngineRegistry } from '~/lib/engines'

const Catalog = stableContext<AppCatalog | null>('catalog', null)
export function CatalogProvider({ catalog, children }: { catalog: AppCatalog; children: ReactNode }) {
  return <Catalog.Provider value={catalog}>{children}</Catalog.Provider>
}
export function useCatalog(): AppCatalog {
  const catalog = useContext(Catalog)
  if (!catalog) throw new Error('The application catalog is unavailable until storage is ready.')
  return catalog
}

/** The engine registry for the current catalog: app/catalog's `engines` plus the engines of its enabled plugins. */
export function useEngines(): EngineRegistry {
  return engineRegistry(useCatalog())
}
