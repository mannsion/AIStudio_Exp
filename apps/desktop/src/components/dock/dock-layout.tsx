import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'
import {
  resizeBottom,
  resizeLeft,
  useApp,
} from '~/store/app-store'
import { Resizer } from './resizer'
import { usePolicies } from '~/lib/policies/context'

export type DockLayoutProps = {
  left: ReactNode
  center: ReactNode
  bottom: ReactNode
}

/** Left panel, center and bottom dock. A view's own side panel lives inside the center, under its tab (ViewPanel). */
export function DockLayout({ left, center, bottom }: DockLayoutProps) {
  const policy = usePolicies().ui.dock
  const leftState = useApp((state) => state.left)
  const bottomState = useApp((state) => state.bottom)

  const showLeft = leftState.open && Boolean(left)
  // A dock with nothing to show stays hidden, whatever the toggle says.
  const showBottom = bottomState.open && bottom != null
  const maximized = showBottom && bottomState.maximized

  const leftRegion = showLeft
    ? (
      <>
        <div
          className='inset-3d flex min-h-0 shrink-0 flex-col overflow-hidden'
          style={{ width: leftState.width }}
        >
          {left}
        </div>
        <Resizer orientation='x' onDelta={(delta) => resizeLeft(delta, policy)} />
      </>
    )
    : null

  const centerRegion = (
    <div className='flex min-h-0 min-w-0 flex-1 flex-col'>{center}</div>
  )

  const bottomRegion = showBottom
    ? (
      <>
        {!maximized
          ? (
            <Resizer
              orientation='y'
              onDelta={(delta) => resizeBottom(-delta, policy)}
            />
          )
          : null}
        <div
          className={cn(
            'flex min-h-0 min-w-0 flex-col border-t border-border',
            maximized ? 'flex-1' : 'shrink-0',
          )}
          style={maximized ? undefined : { height: bottomState.height }}
        >
          {bottom}
        </div>
      </>
    )
    : null

  if (bottomState.scope === 'center') {
    return (
      <div className='flex min-h-0 min-w-0 flex-1'>
        {leftRegion}
        <div className='flex min-h-0 min-w-0 flex-1 flex-col'>
          {!maximized ? centerRegion : null}
          {bottomRegion}
        </div>
      </div>
    )
  }

  return (
    <div className='flex min-h-0 min-w-0 flex-1 flex-col'>
      {!maximized
        ? (
          <div className='flex min-h-0 min-w-0 flex-1'>
            {leftRegion}
            {centerRegion}
          </div>
        )
        : null}
      {bottomRegion}
    </div>
  )
}
