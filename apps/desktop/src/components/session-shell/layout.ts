/**
 * The pure parts of the session shell (session-shell.tsx): how a page's width falls into a layout, how areas group, how the
 * toolbar's tab row runs between its dividers, which key switches to which area, the rail's remembered size, and the event that
 * asks a shell to show its rail. No React, so they are tested alone.
 */

/**
 * The shell's own width (not the window's) decides its layout:
 * - `wide`: the areas as one row of tabs in the toolbar, the rail beside the area
 * - `medium`: the tabs fold into one menu, the rail stays beside the area
 * - `narrow`: the menu, and the rail folds to an edge that opens it over the area
 * The shell's root carries its tier (`data-tier`), so the toolbar's labels can follow it (`group-data-[tier=…]/shell`).
 */
export type ShellTier = 'wide' | 'medium' | 'narrow'

/** The narrowest shell that shows every area as a tab (back, the name, the tab row and the toolbar's icons side by side). */
export const SHELL_WIDE = 1180
/** The narrowest shell that keeps the rail beside the area. */
export const SHELL_MEDIUM = 900

export function tierOf(width: number): ShellTier {
  return width >= SHELL_WIDE ? 'wide' : width >= SHELL_MEDIUM ? 'medium' : 'narrow'
}

/** The areas of one group, each with its place in the whole list (the number of its shortcut). */
export type AreaGroup<A extends { group: string }> = { group: string; areas: { area: A; index: number }[] }

/** Runs of areas with the same group label, in order (a group that comes back later is a group of its own). */
export function groupAreas<A extends { group: string }>(areas: readonly A[]): AreaGroup<A>[] {
  const groups: AreaGroup<A>[] = []
  areas.forEach((area, index) => {
    const last = groups[groups.length - 1]
    if (last && last.group === area.group) last.areas.push({ area, index })
    else groups.push({ group: area.group, areas: [{ area, index }] })
  })
  return groups
}

/**
 * The groups without the areas in `hidden` (areas the page opens from its own button, not a tab). A group left empty goes;
 * every area keeps its index in the whole list, so its shortcut stays.
 */
export function shownGroups<A extends { id: string; group: string }>(groups: readonly AreaGroup<A>[], hidden: ReadonlySet<string>): AreaGroup<A>[] {
  return groups
    .map((group) => ({ group: group.group, areas: group.areas.filter(({ area }) => !hidden.has(area.id)) }))
    .filter((group) => group.areas.length > 0)
}

/**
 * The toolbar's tab row as runs drawn between thin dividers: one run per group, except that neighbouring groups of a single
 * area share one (Review's Takes and Finish's Stitch read "Takes · Stitch"), so a lone tab never stands between two dividers.
 */
export function tabRuns<A extends { group: string }>(groups: readonly AreaGroup<A>[]): AreaGroup<A>[] {
  const runs: AreaGroup<A>[] = []
  let lone = false
  for (const group of groups) {
    const single = group.areas.length === 1
    const last = runs[runs.length - 1]
    if (single && lone && last) runs[runs.length - 1] = { group: `${last.group} · ${group.group}`, areas: [...last.areas, ...group.areas] }
    else runs.push({ group: group.group, areas: [...group.areas] })
    lone = single
  }
  return runs
}

/** The digit that switches to the area at `index`: Ctrl+1…9 for the first nine, Ctrl+0 for the tenth; none after. */
export function areaKey(index: number): string | null {
  if (!Number.isInteger(index) || index < 0 || index > 9) return null
  return index === 9 ? '0' : String(index + 1)
}

/** The shortcut as it is shown ("Ctrl+3"), or null. */
export function areaShortcut(index: number): string | null {
  const key = areaKey(index)
  return key === null ? null : `Ctrl+${key}`
}

/** The hotkey map for `useHotkeys`: `Mod+<digit>` calls `choose` with that area's id. */
export function areaHotkeys(areas: readonly { id: string }[], choose: (id: string, event: KeyboardEvent) => void): Record<string, (event: KeyboardEvent) => void> {
  const map: Record<string, (event: KeyboardEvent) => void> = {}
  areas.forEach((area, index) => {
    const key = areaKey(index)
    if (key !== null) map[`Mod+${key}`] = (event) => choose(area.id, event)
  })
  return map
}

// ---- The rail ----------------------------------------------------------------------------------------------

/** The rail's remembered state: its width in pixels and whether it is shown (wide shells; a narrow one always folds it). */
export type RailState = { w: number; open: boolean }

export const RAIL_FALLBACK: RailState = { w: 280, open: true }
/** The widest the rail drags to, and the most of the shell it may take. */
export const RAIL_MAX = 560
export const RAIL_SHARE = 0.45

/** A remembered rail, or a throw (what `useRememberedJson` takes as "keep the fallback"). */
export function parseRail(raw: unknown): RailState {
  const value = raw as Partial<RailState> | null
  if (!value || typeof value !== 'object' || typeof value.w !== 'number' || !Number.isFinite(value.w) || typeof value.open !== 'boolean') throw new Error('Not a rail state.')
  return { w: Math.round(value.w), open: value.open }
}

/** The widest the rail may be in a shell of this width. */
export function railMax(shellWidth: number): number {
  return Math.max(0, Math.min(RAIL_MAX, Math.floor(shellWidth * RAIL_SHARE)))
}

/** A dragged width kept within `min` and `max` (the minimum wins when the shell is too small for both). */
export function clampRail(width: number, min: number, max: number): number {
  return Math.round(Math.max(min, Math.min(max, width)))
}

/** The event `revealRail` sends; its detail is the rail's `railKey`. */
export const SHELL_REVEAL_RAIL = 'session-shell:reveal-rail'

/** Asks the shell whose rail is remembered under `railKey` to show it: unfolded beside the area, or (narrow) open over it. */
export function revealRail(railKey: string): void {
  window.dispatchEvent(new CustomEvent<string>(SHELL_REVEAL_RAIL, { detail: railKey }))
}
