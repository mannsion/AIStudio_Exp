import { useQuery } from '@tanstack/react-query'
import { Columns3, Maximize2, Minimize2, Rows3, X } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import { workspaceSessionQuery } from '~/lib/workspaces/api'
import {
  toggleBottom,
  toggleBottomMaximized,
  toggleBottomScope,
  useApp,
} from '~/store/app-store'
import { DockPanel } from './dock-panel'

const tabs = ['Output', 'Problems'] as const

export function OutputPanel() {
  const [active, setActive] = useState<(typeof tabs)[number]>('Output')
  const scope = useApp((state) => state.bottom.scope)
  const maximized = useApp((state) => state.bottom.maximized)
  const session = useQuery(workspaceSessionQuery).data
  const open = session?.active ?? null

  return (
    <DockPanel
      title='Panel'
      className='border-t border-border'
      actions={
        <>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant='ghost'
                size='icon-sm'
                aria-label={scope === 'all'
                  ? 'Dock under center only'
                  : 'Dock under all panels'}
                onClick={toggleBottomScope}
              >
                {scope === 'all'
                  ? <Columns3 className='size-4' />
                  : <Rows3 className='size-4' />}
              </Button>
            </TooltipTrigger>
            <TooltipContent>
              {scope === 'all' ? 'Under all panels' : 'Under center only'}
            </TooltipContent>
          </Tooltip>

          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant='ghost'
                size='icon-sm'
                aria-label={maximized ? 'Restore panel' : 'Maximize panel'}
                onClick={toggleBottomMaximized}
              >
                {maximized
                  ? <Minimize2 className='size-4' />
                  : <Maximize2 className='size-4' />}
              </Button>
            </TooltipTrigger>
            <TooltipContent>
              {maximized ? 'Restore' : 'Maximize'}
            </TooltipContent>
          </Tooltip>

          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant='ghost'
                size='icon-sm'
                aria-label='Close panel'
                onClick={toggleBottom}
              >
                <X className='size-4' />
              </Button>
            </TooltipTrigger>
            <TooltipContent>Close</TooltipContent>
          </Tooltip>
        </>
      }
    >
      <div className='flex h-8 shrink-0 items-center gap-0.5 border-b border-border px-1.5'>
        {tabs.map((tab) => (
          <button
            key={tab}
            type='button'
            onClick={() => setActive(tab)}
            className={cn(
              'rounded px-2 py-1 text-ui transition-colors',
              active === tab
                ? 'bg-accent text-accent-foreground'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {tab}
          </button>
        ))}
      </div>
      <div className='p-3 font-mono text-tree leading-relaxed text-muted-foreground'>
        <p>aistudio engine ready</p>
        {open && <p>workspace {open.name}</p>}
      </div>
    </DockPanel>
  )
}
