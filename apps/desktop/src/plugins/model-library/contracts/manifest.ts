import type { PluginManifest } from '~/lib/plugins/contracts'

export const modelLibraryManifest = {
  id: 'model-library', contractVersion: 1, version: 1, label: 'Model Library', navigationLabel: 'Models', colors: { light: '#0f8f74', dark: '#2fc6a7' },
  description: 'Browse, download, and manage local AI models directly inside AIStudio.',
  sectionId: 'weightroom', basePath: '/models', agents: [],
  workspace: 'optional', required: true,
  state: { legacyKeys: ['models.page'] },
  requirements: { services: ['weightroom'], modelGroups: [], proxyAgents: [] },
  capabilities: { provides: [{ id: 'model-library-navigation', version: 3 }], requires: [] },
  api: { modules: ['src/plugins/model-library/client/api.ts'], paths: [] },
} as const satisfies PluginManifest
