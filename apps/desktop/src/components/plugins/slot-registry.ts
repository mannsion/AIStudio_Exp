import type { ReactNode } from 'react'

export type PluginSlotKind = 'tab-label' | 'route' | 'persistent' | 'content'
export type PluginSlotTarget = {
  id: string
  pluginId: string
  kind: PluginSlotKind
  element: HTMLElement
  path?: string
  route?: string
  params?: Record<string, string>
  /** A `content` slot's children, delivered to the owner's portal without re-registering the slot. */
  content?: SlotContentBox
}

/**
 * What a `content` slot shows. Its parent re-renders with new children all the time; registering those
 * would republish every slot and re-render every plugin, so the slot registers once and passes its
 * children through this box, which only the one portal rendering them subscribes to.
 */
export type SlotContentBox = { get(): ReactNode; set(content: ReactNode): void; subscribe(listener: () => void): () => void }

export function createSlotContentBox(initial: ReactNode = null): SlotContentBox {
  let content: ReactNode = initial
  const listeners = new Set<() => void>()
  return {
    get: () => content,
    set(next) { if (next === content) return; content = next; for (const listener of [...listeners]) listener() },
    subscribe(listener) { listeners.add(listener); return () => { listeners.delete(listener) } },
  }
}

/** Portal ownership lets a plugin share one provider across regions without wrapping unrelated plugins. */
export function createPluginSlots() {
  const entries = new Map<string, { token: symbol; target: PluginSlotTarget }>()
  const listeners = new Set<() => void>()
  let snapshot: readonly PluginSlotTarget[] = []
  const publish = () => { snapshot = [...entries.values()].map((entry) => entry.target); for (const listener of listeners) listener() }
  return {
    snapshot: () => snapshot,
    subscribe: (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } },
    register(target: PluginSlotTarget) {
      const token = Symbol(target.id)
      entries.set(target.id, { token, target }); publish()
      return () => { if (entries.get(target.id)?.token === token) { entries.delete(target.id); publish() } }
    },
    clear() { entries.clear(); publish() },
  }
}
export type PluginSlots = ReturnType<typeof createPluginSlots>
