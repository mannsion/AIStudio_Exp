import type { PluginManifest } from '~/lib/plugins/contracts'
import { CHARACTERS_PROFILE, LIBRARY_SUBJECT, libraryConversationFile } from './targets'

/**
 * Characters: one character is designed, drawn from known cameras, sculpted, and then grown inside its sculpt: skeleton, skin,
 * muscle and fat, paint, hair (drawn by the hair model), rig (infrastructure/anatomy/docs/grow.md). Home `/characters`, a character's studio `/characters/<id>`
 * (`?stage=<StageId>`). One character is one folder under `characters/` in the workspace's images area. Bit (profile `characters`)
 * is one agent for the whole plugin, one conversation per workspace in the same dock on the home page and in every studio: he makes a new
 * character from the user's words and follows its stages, and works on the character in front. It replaced 3D People (`/people`) and 3D Humans (`/modeling`): their old links open Characters.
 */
export const charactersManifest = {
  id: 'characters', contractVersion: 1, version: 4, label: 'Characters', navigationLabel: 'Characters', colors: { light: '#4d7c0f', dark: '#a3e635' },
  description: 'Characters made from a picture: designed, sculpted, then grown with a skeleton, muscle and fat, the skin over them, paint, hair and a rig.',
  sectionId: 'characters', basePath: '/characters',
  workspace: 'required',
  state: { legacyKeys: [], legacyPlugins: [] },
  legacyRoutes: [
    { from: '/people', to: '/characters' },
    { from: '/people/$personId', to: '/characters' },
    { from: '/people/$personId/motion', to: '/characters' },
    { from: '/modeling', to: '/characters' },
    { from: '/modeling/poses', to: '/characters' },
    { from: '/modeling/poses/$sessionId', to: '/characters' },
    { from: '/modeling/meshes', to: '/characters' },
    { from: '/modeling/meshes/$sessionId', to: '/characters' },
    { from: '/modeling/human', to: '/characters' },
    { from: '/modeling/human/$humanId', to: '/characters' },
    { from: '/modeling/models', to: '/characters' },
    { from: '/modeling/models/$sessionId', to: '/characters' },
  ],
  agents: [
    { id: CHARACTERS_PROFILE, subject: LIBRARY_SUBJECT, document: libraryConversationFile('{subject}') },
  ],
  conductor: { contractVersion: 1, agents: [CHARACTERS_PROFILE], toolsets: ['research'] },
  requirements: {
    services: ['comfyui', 'weightroom', 'anatomy'], optionalServices: ['comfyui-video'], modelGroups: ['image'],
    proxyAgents: [{ id: 'research', whenToolsets: ['research'] }],
  },
  capabilities: { provides: [], requires: [] },
  storage: { roots: [{ prefix: 'characters/', area: 'images' }] },
  api: { modules: ['src/plugins/characters/client/api.ts'], paths: ['/api/characters/'], cleanup: ['cancelCharacterWork', 'stopAllCharacterWork'] },
} as const satisfies PluginManifest
