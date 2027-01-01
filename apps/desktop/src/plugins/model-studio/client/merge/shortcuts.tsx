import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import { Modal } from '~/components/ui/modal'
import type { MergeTab } from '~/plugins/model-studio/contracts/merge'

const MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent)

const SYMBOL: Record<string, string> = { Mod: MAC ? '⌘' : 'Ctrl', Shift: MAC ? '⇧' : 'Shift', Alt: MAC ? '⌥' : 'Alt', Enter: MAC ? '↵' : 'Enter', Delete: MAC ? '⌫' : 'Del', Escape: 'Esc' }

/** A key combination as the keyboard labels it ("Mod+Shift+Z" → "⇧⌘Z" on a Mac, "Ctrl+Shift+Z" elsewhere). */
export function formatKeys(combo: string): string {
  const parts = combo.split('+').map((part) => SYMBOL[part] ?? (part.length === 1 ? part.toUpperCase() : part))
  return MAC ? parts.join('') : parts.join('+')
}

export type Shortcut = { keys: string; label: string }
export const SHORTCUT_GROUPS: { title: string; items: Shortcut[] }[] = [
  { title: 'Go', items: [
    { keys: 'Mod+k', label: 'Command palette: every action and place' },
    { keys: '1 – 6', label: 'Build, Analyze, Test, XY Plot, Optimize, Candidates' },
    { keys: '[ ]', label: 'Previous and next candidate' },
    { keys: '/', label: 'Search the list in view' },
    { keys: 'Escape', label: 'Close a panel, then clear the selection' },
    { keys: '?', label: 'This list' },
  ] },
  { title: 'Build', items: [
    { keys: 'Mod+Enter', label: 'Merge the working recipe into a candidate' },
    { keys: 'Mod+z', label: 'Undo a recipe edit' },
    { keys: 'Mod+Shift+z', label: 'Redo' },
    { keys: 'a', label: 'Add a model' },
    { keys: 'o', label: 'Add an operation (opens the palette on the methods)' },
    { keys: 'Delete', label: 'Remove the selected operation or edge' },
    { keys: 'f', label: 'Fit the canvas to the graph' },
  ] },
  { title: 'Test and keep', items: [
    { keys: 'r', label: 'Render the missing test pictures' },
    { keys: 't', label: 'Trace the newest render of the candidate in view' },
    { keys: 'c', label: 'Compare the two ticked columns' },
    { keys: 's', label: 'Save the selected candidate to the library' },
  ] },
]

export type ShortcutActions = {
  tab: (tab: MergeTab) => void
  palette: (query?: string) => void
  shortcuts: () => void
  merge: () => void
  undo: () => void
  redo: () => void
  addModel: () => void
  addOperation: () => void
  remove: () => void
  candidate: (step: -1 | 1) => void
  renderMissing: () => void
  trace: () => void
  compare: () => void
  save: () => void
  fit: () => void
  focusSearch: () => void
  escape: () => void
}

const TABS: MergeTab[] = ['build', 'analyze', 'test', 'plot', 'optimize', 'candidates']

/** Keys typed in a dialog, a slider or a list belong to it. */
/** The element a key event came from (null for the document or window itself). */
const targetOf = (event: KeyboardEvent): Element | null => event.target instanceof Element ? event.target : null
const inWidget = (event: KeyboardEvent) => Boolean(targetOf(event)?.closest('[role="dialog"], [role="slider"], [role="listbox"], [role="menu"]'))

/**
 * The page's keys. None fires while typing in a field or inside a dialog; Ctrl/⌘+K and Ctrl/⌘+Enter work everywhere (a prompt
 * box included). `enabled` is false while a panel that owns the keyboard is open or the agent holds the view.
 */
export function useMergeShortcuts(actions: ShortcutActions, enabled = true): void {
  const act = (run: () => void) => (event: KeyboardEvent) => { if (inWidget(event)) return; event.preventDefault(); run() }
  useHotkeys({
    'Mod+k': (event) => { event.preventDefault(); actions.palette() },
    // a popover of the bottom bar (data-merge-popover) lets Merge through; a dialog keeps its own Ctrl/⌘+Enter
    'Mod+Enter': (event) => { if (targetOf(event)?.closest('[role="dialog"]:not([data-merge-popover])')) return; event.preventDefault(); actions.merge() },
  }, { enabled, ignoreInputs: false })
  useHotkeys({
    ...Object.fromEntries(TABS.map((tab, index) => [String(index + 1), act(() => actions.tab(tab))])),
    'Mod+z': act(actions.undo),
    'Mod+Shift+z': act(actions.redo),
    'Mod+y': act(actions.redo),
    a: act(actions.addModel),
    o: act(actions.addOperation),
    Delete: act(actions.remove),
    Backspace: act(actions.remove),
    '[': act(() => actions.candidate(-1)),
    ']': act(() => actions.candidate(1)),
    r: act(actions.renderMissing),
    t: act(actions.trace),
    c: act(actions.compare),
    s: act(actions.save),
    f: act(actions.fit),
    '/': act(actions.focusSearch),
    '?': act(actions.shortcuts),
    Escape: (event) => { if (!inWidget(event)) actions.escape() },
  }, { enabled })
}

/** The `?` overlay: every shortcut by group, with its keys as the keyboard labels them. */
export function ShortcutsOverlay({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  return <Modal open={open} onOpenChange={onOpenChange} title="Keyboard shortcuts" description="Everything is reachable without a mouse. No key fires while you type in a field or work in a dialog." width="lg">
    <div className="grid gap-5 sm:grid-cols-2">
      {SHORTCUT_GROUPS.map((group) => <section key={group.title} className="space-y-1.5">
        <h3 className="font-serif text-ui font-semibold">{group.title}</h3>
        <ul className="space-y-1">
          {group.items.map((item) => <li key={item.keys} className="flex items-baseline gap-3">
            <kbd className="min-w-14 shrink-0 rounded border border-border bg-muted/50 px-1.5 py-0.5 text-center font-sans text-[11px] tabular-nums">{item.keys.includes(' ') ? item.keys : formatKeys(item.keys)}</kbd>
            <span className="text-small text-muted-foreground">{item.label}</span>
          </li>)}
        </ul>
      </section>)}
    </div>
  </Modal>
}
