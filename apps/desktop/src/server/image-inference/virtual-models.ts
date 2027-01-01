import type { ImageModelOption } from '../../lib/image-inference/catalog'
import type { ModelDocs } from '../../lib/image-inference/config'
import { processSingleton } from '../process-singleton'

/**
 * Models an image engine can run that are not files in Weightroom: a Merge Exp candidate living in the merge engine's RAM
 * (`merge:<experiment>:<candidate>`). A plugin registers a provider for a name prefix; the engine catalogs list its models
 * after the installed ones and a name with the prefix resolves through it to the real model the run loads (`base`, whose
 * sizes, sampling and preset the run uses) plus the workflow parameters that make it the virtual one. With no provider
 * registered, or a name without a registered prefix, nothing here changes anything.
 */
export type VirtualModelOption = ImageModelOption

/** What a virtual model name runs as. `base` is a loader name in the engine's model folder; `parameters` are added to the workflow's (the `merge` recipe). */
export type VirtualModelResolution = {
  base: string
  parameters: Record<string, string>
  worker: 'comfyui' | 'comfyui-video'
  title: string
  /** The model's own page (its lineage, trigger words, card) for agents; null reads the base model's. */
  docs: ModelDocs | null
}

export type VirtualModelProvider = {
  /** The names it owns start with this ("merge:"). */
  prefix: string
  /** The options it adds to an engine's catalog (`name` is the full virtual name, starting with the prefix); an engine it has none for gets an empty list. */
  list(engine: string): Promise<VirtualModelOption[]>
  /** The name's resolution, or null when it no longer exists (a dropped or deleted candidate). */
  resolve(name: string): Promise<VirtualModelResolution | null>
}

const providers = processSingleton('image-inference.virtual-models', () => new Map<string, VirtualModelProvider>())

/** Register a provider for its prefix (a later one replaces an earlier one, so a hot reload takes over); returns the function that removes it. */
export function registerVirtualModels(provider: VirtualModelProvider): () => void {
  providers.set(provider.prefix, provider)
  return () => { if (providers.get(provider.prefix) === provider) providers.delete(provider.prefix) }
}

/** The provider that owns a model name, or null for an ordinary one. */
export function virtualProviderFor(name: string | null | undefined): VirtualModelProvider | null {
  if (!name) return null
  for (const provider of providers.values()) if (name.startsWith(provider.prefix)) return provider
  return null
}

/** Whether the name belongs to a registered provider. */
export const isVirtualModelName = (name: string | null | undefined) => virtualProviderFor(name) !== null

/** Every provider's models for an engine; a provider that fails adds none (the installed models still list). */
export async function listVirtualModels(engine: string): Promise<VirtualModelOption[]> {
  if (!providers.size) return []
  const lists = await Promise.all([...providers.values()].map((provider) => provider.list(engine).catch(() => [] as VirtualModelOption[])))
  return lists.flat()
}

/** A virtual name's resolution; null for an ordinary name, a name whose model is gone or a provider that cannot answer. */
export async function resolveVirtualModel(name: string | null | undefined): Promise<VirtualModelResolution | null> {
  const provider = virtualProviderFor(name)
  if (!provider || !name) return null
  return await provider.resolve(name).catch(() => null)
}
