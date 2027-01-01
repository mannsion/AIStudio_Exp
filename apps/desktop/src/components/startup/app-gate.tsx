import type { ReactNode } from 'react'
import { EventHub } from '~/hooks/use-event-hub'
import { BootCover } from './boot-cover'
import { StartupBootstrapGate } from './bootstrap-gate'
import { StorageGate } from '~/components/storage/storage-gate'
import { RuntimeSetupGate } from '~/components/runtime-setup/runtime-setup-gate'
import { AgentModelsGate } from '~/components/agents/agent-models-gate'
import { VisionGate } from '~/components/vision/vision-gate'
import { PluginRuntimeProvider } from '~/components/plugins/runtime-provider'
import { PluginAccessGate } from '~/components/plugins/slots'
import { WorkspaceGate } from '~/components/workspaces/workspace-gate'

/**
 * The one gate in front of the app. It decides, in order: foundation up, storage usable, runtime ready,
 * agent models valid, vision ready, plugin readiness known, workspace open. Once the foundation is up the tab's event hub keeps every later step current. Every step that is still waiting holds the single boot cover and draws
 * nothing; a step shows its own screen only for a definite answer (storage unavailable, needs setup, pick a workspace). A passed
 * step stays passed. The cover lifts once, onto the finished app.
 */
export function AppGate({ pluginId, workspaceOptional, children }: { pluginId?: string; workspaceOptional: boolean; children: ReactNode }) {
  return <BootCover>
    <StartupBootstrapGate>
      <EventHub>
        <StorageGate>
          <RuntimeSetupGate>
            <AgentModelsGate>
              <VisionGate>
                <PluginRuntimeProvider>
                  <PluginAccessGate pluginId={pluginId}>
                    <WorkspaceGate optional={workspaceOptional}>{children}</WorkspaceGate>
                  </PluginAccessGate>
                </PluginRuntimeProvider>
              </VisionGate>
            </AgentModelsGate>
          </RuntimeSetupGate>
        </StorageGate>
      </EventHub>
    </StartupBootstrapGate>
  </BootCover>
}
