import * as Menu from '@radix-ui/react-context-menu'
import { ChevronRight, type LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'

/**
 * Right-click menus. Wrap what is right-clicked in <ContextMenu items={…}>; items are plain data,
 * so any part of the app adds one the same way. A null item draws a separator.
 *
 * The menu is not modal: it never locks the page's pointer or scroll, so nothing is left behind when it closes, when what it was
 * opened on goes away while it is open, or when an item opens a dialog. An item runs a moment after the menu has closed, so a
 * dialog it opens never fights the menu for the focus.
 */
export type ContextMenuItem = {
  label: string
  icon?: LucideIcon
  /** A key hint shown on the right, e.g. "Middle click". */
  hint?: string
  disabled?: boolean
  destructive?: boolean
  /** Items that open beside this one as a submenu (then `onSelect` is not needed). */
  children?: ContextMenuItem[]
  onSelect?: () => void
} | null

const ITEM = 'flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-highlighted:bg-accent data-disabled:pointer-events-none data-disabled:opacity-45 data-[state=open]:bg-accent'
const PANEL = 'z-50 min-w-52 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg'

function Entries({ items }: { items: ContextMenuItem[] }) {
  return items.map((item, index) => {
    if (!item) return <Menu.Separator key={`separator-${index}`} className="my-1 h-px bg-border" />
    const body = <>
      {item.icon ? <item.icon className="size-3.5 shrink-0" /> : <span className="size-3.5 shrink-0" />}
      <span className="flex-1">{item.label}</span>
      {item.hint ? <span className="text-[10px] text-muted-foreground">{item.hint}</span> : null}
    </>
    if (item.children) {
      return <Menu.Sub key={item.label}>
        <Menu.SubTrigger disabled={item.disabled} className={ITEM}>{body}<ChevronRight className="size-3.5 shrink-0 text-muted-foreground" /></Menu.SubTrigger>
        <Menu.Portal>
          <Menu.SubContent sideOffset={4} className={PANEL}><Entries items={item.children} /></Menu.SubContent>
        </Menu.Portal>
      </Menu.Sub>
    }
    const select = item.onSelect
    return <Menu.Item key={item.label} disabled={item.disabled} onSelect={() => { if (select) window.setTimeout(select, 0) }} className={cn(ITEM, item.destructive && 'text-destructive data-highlighted:bg-destructive/10')}>
      {body}
    </Menu.Item>
  })
}

export function ContextMenu({ items, children }: { items: ContextMenuItem[]; children: ReactNode }) {
  return <Menu.Root modal={false}>
    <Menu.Trigger asChild>{children}</Menu.Trigger>
    <Menu.Portal>
      <Menu.Content className={PANEL}><Entries items={items} /></Menu.Content>
    </Menu.Portal>
  </Menu.Root>
}
