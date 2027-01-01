import { useQuery } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import type { ImageEngine } from '~/lib/engines'
import { imagePromptingQuery } from '~/lib/agent-docs/api'
import { imageModelCatalogQuery } from '~/lib/image-inference/api'
import type { ImagePrompting } from '~/lib/image-inference/prompting'
import { usePolicies } from '~/lib/policies/context'
import { usePluginHost } from '~/lib/plugins/host/context'
import { modelLibraryNavigation, type ModelLibraryFind } from '~/lib/plugins/capabilities/model-library'
import { capabilityProvider } from '~/plugins/registry/manifests'
import { workspaceSessionQuery } from '~/lib/workspaces/api'

/*
 * The pieces every image-making form shares: the engine's model catalog, the prompting docs, the Weightroom links and the
 * small texts. The /config dialog (image-inference-dialog.tsx), the picture-setup editor (components/picture-setup) and the
 * field components beside this file all read them from here.
 */

export const fileName = (name: string) => name.split('/').pop() ?? name

/** An engine's installed models, LoRAs and VAEs from weightroom, read again on each mount. */
export function useImageCatalog(engineId: string) {
  const policies = usePolicies()
  return useQuery({ ...imageModelCatalogQuery(engineId, policies), refetchOnMount: 'always' })
}

/** The prompting docs (each engine's presets) of the open workspace, or undefined until they are read. */
export function usePromptingDocs(): ImagePrompting | undefined {
  const storeId = useQuery(workspaceSessionQuery).data?.active?.storeId
  return useQuery(imagePromptingQuery(storeId)).data
}

/** What each role of an engine takes, in Weightroom's vocabulary (families with their descendants, kinds). */
export function findFor(engine: ImageEngine, role: string): ModelLibraryFind {
  const found = engine.roles.find((item) => item.role === role)
  return { families: [...new Set(found?.families.map((family) => 'within' in family ? family.within : family.is) ?? [])], kinds: found?.kinds ?? [] }
}

/** A link that opens weightroom's Browse filtered to what fits `find` (a target's model or LoRA role); `onClose` runs first when the link sits in a dialog. */
export function FindInWeightroom({ find, onClose, children }: { find: ModelLibraryFind; onClose?: () => void; children: ReactNode }) {
  const host = usePluginHost()
  const open = () => {
    onClose?.()
    const library = host.capabilities.get(modelLibraryNavigation)
    if (library) void library.open('browse', find)
    else {
      const provider = capabilityProvider(modelLibraryNavigation.id, modelLibraryNavigation.version)
      if (provider) void host.navigation.openPlugin(provider.id)
    }
  }
  return <button type="button" onClick={open} className="text-primary underline-offset-2 hover:underline">{children}</button>
}

/** Nothing of a kind is installed for the engine: say so, with the way to get some. */
export function NoneInstalled({ find, onClose, children, action }: { find: ModelLibraryFind; onClose?: () => void; children: ReactNode; action: string }) {
  return <p className="rounded-md border border-dashed border-border bg-muted/30 px-3 py-2 text-small text-muted-foreground">
    {children} <FindInWeightroom find={find} onClose={onClose}>{action}</FindInWeightroom>
  </p>
}

/** Sources named once each, with how many there are ("image.civitai.com (13 example images)"), the first linked. */
export function groupedSources(sources: readonly { label: string; url?: string; quote?: string }[]): ReactNode {
  const groups = new Map<string, { url?: string; count: number }>()
  for (const source of sources) {
    const group = groups.get(source.label)
    if (group) group.count++
    else groups.set(source.label, { url: source.url, count: 1 })
  }
  return [...groups].map(([label, group], index) => <span key={label}>{index ? ', ' : ''}{group.url ? <a href={group.url} target="_blank" rel="noreferrer" className="underline">{label}</a> : label}{group.count > 1 ? ` (${group.count})` : ''}</span>)
}

/** How an engine edits, in a few words. */
export const editingSummary = (engine: ImageEngine) => engine.editing.mode === 'instruction'
  ? 'follows written instructions: pose, angle, framing, local fixes' + (engine.editing.references ? ', reference images' : '')
  : 're-draws the image from a full prompt with a denoise strength (img2img)'
