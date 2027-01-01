import { useSyncExternalStore } from 'react'

/**
 * Which row of the string is selected, shared by the rows view, the toolbar and the string timeline at the bottom without
 * either importing the other: the timeline selects and reveals a row (the rows view scrolls it into view), the rows view
 * selects as the user moves through it (the timeline highlights its segment). One store per page; plain module state is
 * enough, since one Scratch page is open per tab session at a time and a session change resets it.
 */
type Listener = () => void

let selected: string | null = null
const listeners = new Set<Listener>()
const revealers = new Set<(rowId: string) => void>()

export function selectRow(rowId: string | null): void {
  if (selected === rowId) return
  selected = rowId
  for (const listener of listeners) listener()
}

/** Selects the row and asks the rows view to scroll it into view (a timeline click, a keyboard jump). */
export function revealRow(rowId: string): void {
  selectRow(rowId)
  for (const reveal of revealers) reveal(rowId)
}

/** The rows view registers how it scrolls a row into view; returns the unregister. */
export function onRevealRow(reveal: (rowId: string) => void): () => void {
  revealers.add(reveal)
  return () => { revealers.delete(reveal) }
}

const subscribe = (listener: Listener) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
const snapshot = () => selected

/** The selected row's id (re-renders only when it changes). */
export function useSelectedRow(): string | null {
  return useSyncExternalStore(subscribe, snapshot, snapshot)
}

/** Whether `rowId` is the selected row (a row re-renders only when its own selection changes). */
export function useRowSelected(rowId: string): boolean {
  return useSyncExternalStore(subscribe, () => selected === rowId, () => false)
}
