import * as Popover from '@radix-ui/react-popover'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { Settings } from 'lucide-react'
import { Fragment } from 'react'
import { settingsSections } from '~/settings/registry'
import { workspaceSessionQuery } from '~/lib/workspaces/api'

/**
 * The settings gear at the top bar's right end (where the signed-in user's avatar will sit). Its menu slides down and
 * to the left from the gear, in registry order with a divider between groups. Workspace-only sections ("Workspace
 * settings") show only while a workspace is open.
 */
export function SettingsMenu() {
  const navigate = useNavigate()
  const session = useQuery(workspaceSessionQuery)
  const hasWorkspace = Boolean(session.data?.active)
  const sections = settingsSections.filter((section) => !section.workspaceOnly || hasWorkspace)
  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <button type="button" aria-label="Settings" title="Settings"
          className="grid size-8 shrink-0 place-items-center rounded-md text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40 data-[state=open]:bg-accent data-[state=open]:text-foreground">
          <Settings className="size-4" />
        </button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content side="bottom" align="end" sideOffset={6} collisionPadding={8}
          className="z-50 min-w-[14rem] origin-top-right rounded-md border border-border bg-popover py-1 text-popover-foreground shadow-[0_18px_50px_-12px_rgba(0,0,0,0.55),0_8px_20px_-8px_rgba(0,0,0,0.45)] outline-none duration-200 ease-out data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[state=closed]:slide-out-to-top-2 data-[state=closed]:slide-out-to-right-2 data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95 data-[state=open]:slide-in-from-top-2 data-[state=open]:slide-in-from-right-2">
          {sections.map((section, index) => (
            <Fragment key={section.id}>
              {index > 0 && sections[index - 1].group !== section.group ? <div role="separator" className="my-1 h-px bg-border" /> : null}
              <Popover.Close asChild>
                <button type="button" onClick={() => navigate({ to: '/settings/$section', params: { section: section.id } })}
                  className="flex h-8 w-full cursor-pointer items-center gap-2.5 px-3 text-left text-ui outline-none hover:bg-accent hover:text-accent-foreground focus-visible:bg-accent focus-visible:text-accent-foreground">
                  <section.icon className="size-4 shrink-0 text-muted-foreground" />
                  <span className="flex-1">{section.label}</span>
                </button>
              </Popover.Close>
            </Fragment>
          ))}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}
