import type { GateModel } from '../models-gate/types'
import type { ControlService } from '../../../../../infrastructure/conductor/server/control/types'
import type { EngineDeclaration } from '../engines/registry'

export type PluginModelGroup = 'image' | 'video'
export type PluginManifest = {
  id: string
  contractVersion: 1
  version: number
  label: string
  /** The name in the workspace tree and its tabs (defaults to `label`). */
  navigationLabel?: string
  description: string
  /** The plugin's identity color (#rrggbb) for each theme: its workspace node, tab bar and icons. */
  colors: { light: string; dark: string }
  sectionId: string
  basePath: string
  workspace: 'required' | 'optional'
  /** Always enabled and set up by runtime setup: no switch and no confirmation step. */
  required?: boolean
  /**
   * Remembered view choices from before: `legacyKeys` are global keys read as the plugin's own, `legacyPlugins` the ids of plugins
   * merged into this one, whose remembered values (`plugin:<id>:state:<key>`) it reads until it remembers that key itself.
   */
  state?: { legacyKeys: readonly string[]; legacyPlugins?: readonly string[] }
  /**
   * Routes from before that now live here (a merged plugin's, an older shape of this one's): `from` may lie outside `basePath`
   * and `to` inside it; `$name` segments carry over. A saved tab or link on an old route opens the new one.
   */
  legacyRoutes?: readonly { from: string; to: string }[]
  /**
   * The agents the plugin owns, each with the subject kind it talks about and the workspace document
   * that holds a subject's conversation (`{subject}` stands for its id), which the agent panel reads.
   */
  agents: readonly { id: string; subject: string; document: string }[]
  /**
   * The plugin's Conductor half: the agent profiles whose turns Conductor runs (their workspace tools stay
   * in this plugin's server half behind the tool provider RPC) and the AI-only toolsets those turns use,
   * which Conductor's agent plugins execute (infrastructure/conductor/server/agents/). ABI version 1.
   */
  conductor?: { contractVersion: 1; agents: readonly string[]; toolsets: readonly string[] }
  requirements: {
    services: readonly string[]
    /** Services the plugin uses when they are set up (local) and does without otherwise (Video's video engine). */
    optionalServices?: readonly string[]
    modelGroups: readonly PluginModelGroup[]
    proxyAgents: readonly { id: string; whenToolsets: readonly string[] }[]
  }
  capabilities: {
    provides: readonly { id: string; version: number }[]
    requires: readonly { id: string; version: number; whenToolsets?: readonly string[]; optional?: boolean }[]
  }
  api: { modules: readonly string[]; paths: readonly string[]; cleanup?: readonly string[] }
  /** Engines this plugin adds (validated with the same schema as app/catalog's `engines`); origin is set by the registry. */
  engines?: readonly EngineDeclaration[]
  /**
   * Where its workspace files live: paths under each `prefix` go to the workspace's `area` folder
   * (images or videos). Prefixes end with `/`, never overlap another plugin's, and everything else stays in the workspace folder.
   */
  storage?: { roots: readonly import('../storage/types').StorageRoot[] }
}

/** Something a plugin needs that is missing: what (`label`), in plain words (`message`), and the fix (`action`, at `href`). */
export type PluginSetupIssue = { id: string; label: string; message: string; action: string; href: string }
export type PluginSetupStatus = {
  id: string
  label: string
  enabled: boolean
  required: boolean
  /** enabled, and nothing it needs is missing (`issues` is empty): it opens */
  configured: boolean
  /** configured and, where its services and models were checked (`runtime`), they are ready */
  ready: boolean
  /** what its configuration is missing; empty once it is configured */
  issues: PluginSetupIssue[]
  requiredAgents: string[]
  requiredProxyAgents: string[]
  requiredServices: string[]
  requiredModelGroups: PluginModelGroup[]
  /** its services and models as they run now (the plugin's own settings page checks them); `issues` say what is not ready */
  runtime?: { issues: PluginSetupIssue[]; models: GateModel[]; services: ControlService[] }
}
