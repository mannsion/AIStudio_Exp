/*
 * ActionMenu: a "…" button that opens a menu of actions (the click counterpart of the right-click menus).
 *
 * Replaces any hand-made "more" dropdown:
 *   <ActionMenu label="Item actions" items={[{ label: 'Rename', icon: Pencil, onSelect: rename }, null, { label: 'Delete', destructive: true, onSelect: remove }]} />
 * A `null` entry is a separator. Clicks on the button do not reach the row or card around it. Keep `items` memoized when the
 * parent renders often.
 */
import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { Ellipsis, type LucideIcon } from 'lucide-react'
import { cn } from '~/lib/utils'
import { Tip } from './tooltip'

export type MenuEntry = { label: string; icon?: LucideIcon; disabled?: boolean; destructive?: boolean; onSelect: () => void } | null

export function ActionMenu({ label, items, className, icon: Icon = Ellipsis }: { label: string; items: MenuEntry[]; className?: string; icon?: LucideIcon }) {
  // not modal, and items run once it has closed: see ui/context-menu.tsx (a lock left behind stops every click and right-click)
  return <DropdownMenu.Root modal={false}>
    <Tip label={label}>
      <DropdownMenu.Trigger asChild>
        <button type="button" aria-label={label} onClick={(event) => event.stopPropagation()}
          className={cn('grid size-7 place-items-center rounded text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50', className)}><Icon className="size-4" /></button>
      </DropdownMenu.Trigger>
    </Tip>
    <DropdownMenu.Portal>
      <DropdownMenu.Content align="end" className="z-50 min-w-48 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg">
        {items.map((item, index) => item
          ? <DropdownMenu.Item key={item.label} disabled={item.disabled} onSelect={() => { window.setTimeout(item.onSelect, 0) }}
            className={cn('flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-highlighted:bg-accent data-disabled:pointer-events-none data-disabled:opacity-45', item.destructive && 'text-destructive data-highlighted:bg-destructive/10')}>
            {item.icon ? <item.icon className="size-3.5 shrink-0" /> : <span className="size-3.5 shrink-0" />}<span className="flex-1">{item.label}</span>
          </DropdownMenu.Item>
          : <DropdownMenu.Separator key={`separator-${index}`} className="my-1 h-px bg-border" />)}
      </DropdownMenu.Content>
    </DropdownMenu.Portal>
  </DropdownMenu.Root>
}
