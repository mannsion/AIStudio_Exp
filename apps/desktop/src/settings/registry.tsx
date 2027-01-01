import {
  Bot,
  Info,
  FolderCog,
  Palette,
  PanelsTopLeft,
  SlidersHorizontal,
  Sparkles,
  Type,
  Puzzle,
  Server,
  Settings2,
  HardDrive,
  HardDriveDownload,
  Workflow,
  type LucideIcon,
} from 'lucide-react'
import type { ComponentType } from 'react'
import { AboutPage } from './pages/about'
import { AppearancePage } from './pages/appearance'
import { AgentsPage } from './pages/agents'
import { ComfyPage } from './pages/comfyui'
import { EditorPage } from './pages/editor'
import { GeneralPage } from './pages/general'
import { ProvidersPage } from './pages/providers'
import { TabsPage } from './pages/tabs'
import { GlobalSettingsPage, WorkspaceSettingsPage } from './pages/global-settings'
import { StoragePage } from './pages/storage'
import { DiskUsePage } from './pages/disk-use'
import { SetupPage } from './pages/setup'
import { PluginsPage } from './pages/plugins'

export type SettingsSectionDef = {
  id: string
  label: string
  icon: LucideIcon
  Page: ComponentType
  workspaceOnly?: boolean
  /** `fill`: the page takes the whole settings area and scrolls inside itself (no centered column). */
  layout?: 'fill'
  /** Menu section; consecutive sections of one group share a block between dividers. */
  group: 'about' | 'preferences' | 'ai' | 'system' | 'global'
}

/** In menu order, top to bottom: the settings menu drops down from the gear at the top right. A divider separates each `group`. */
export const settingsSections: SettingsSectionDef[] = [
  { id: 'workspace', label: 'Workspace settings', icon: FolderCog, Page: WorkspaceSettingsPage, layout: 'fill', workspaceOnly: true, group: 'global' },
  { id: 'global', label: 'Global settings', icon: Settings2, Page: GlobalSettingsPage, layout: 'fill', group: 'global' },
  { id: 'setup', label: 'Setup and services', icon: Server, Page: SetupPage, group: 'system' },
  { id: 'plugins', label: 'Plugins', icon: Puzzle, Page: PluginsPage, group: 'system' },
  { id: 'storage', label: 'Storage', icon: HardDrive, Page: StoragePage, group: 'system' },
  { id: 'disk', label: 'Disk use', icon: HardDriveDownload, Page: DiskUsePage, layout: 'fill', group: 'system' },
  { id: 'providers', label: 'AI Providers', icon: Sparkles, Page: ProvidersPage, group: 'ai' },
  { id: 'agents', label: 'Agents', icon: Bot, Page: AgentsPage, group: 'ai' },
  { id: 'comfyui', label: 'ComfyUI', icon: Workflow, Page: ComfyPage, group: 'ai' },
  { id: 'general', label: 'General', icon: SlidersHorizontal, Page: GeneralPage, group: 'preferences' },
  { id: 'appearance', label: 'Appearance', icon: Palette, Page: AppearancePage, group: 'preferences' },
  { id: 'editor', label: 'Editor', icon: Type, Page: EditorPage, group: 'preferences' },
  { id: 'tabs', label: 'Tabs', icon: PanelsTopLeft, Page: TabsPage, group: 'preferences' },
  { id: 'about', label: 'About', icon: Info, Page: AboutPage, group: 'about' },
]

export function getSettingsSection(id: string) {
  return settingsSections.find((section) => section.id === id)
}
