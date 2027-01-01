import type { PluginManifest } from '~/lib/plugins/contracts'
import { conversationFile } from './storage'

/**
 * Model Studio. `image-analysis` (the SAM 3 stage that dissect fetches) is not a plugin model group yet
 * (`PluginModelGroup` in src/lib/plugins/contracts.ts): the stage goes through `ensureSupportStage` before the first dissect.
 */
export const modelStudioManifest = {
  id: 'model-studio', contractVersion: 1, version: 1, label: 'Model Studio', navigationLabel: 'Model Studio', colors: { light: '#be185d', dark: '#f472b6' },
  description: 'Throw LoRAs at a concept, find exactly which weights made each feature, and forge those weights into new LoRAs; merge models in ComfyUI and test the blends against their sources.',
  sectionId: 'model-studio', basePath: '/studio',
  // the Armory is gone (Weightroom's Library shows forged and merged models with their lineage): its page opens the home
  legacyRoutes: [{ from: '/studio/armory', to: '/studio' }],
  workspace: 'required',
  agents: [
    { id: 'lora-forge', subject: 'forge-session', document: conversationFile('{subject}') },
    { id: 'merge-exp', subject: 'merge-experiment', document: 'studio/merge/{subject}/conversation.json' },
  ],
  conductor: { contractVersion: 1, agents: ['lora-forge', 'merge-exp'], toolsets: [] },
  requirements: { services: ['weightroom', 'comfyui'], modelGroups: ['image'], proxyAgents: [] },
  capabilities: { provides: [{ id: 'model-studio', version: 1 }], requires: [{ id: 'image-library', version: 1, optional: true }] },
  storage: { roots: [{ prefix: 'studio/', area: 'images' }] },
  api: {
    modules: [
      'src/plugins/model-studio/client/api.ts', 'src/plugins/model-studio/client/merge/api.ts', 'src/plugins/model-studio/client/merge/api-runs.ts',
      'src/plugins/model-studio/client/merge/api-trace.ts',
    ],
    paths: ['/api/studio/'], cleanup: ['cancelForgeWork', 'cancelMergeWork'],
  },
} as const satisfies PluginManifest
