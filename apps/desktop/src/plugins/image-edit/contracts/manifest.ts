import type { PluginManifest } from '~/lib/plugins/contracts'
import { EDIT_BOARDS } from './storage'
import { SCRATCH_IMAGES, SESSIONS_AGENT } from '../make/contracts/storage'

/**
 * Image: pictures made, brought in and edited, one node in the workspace tree (`./paths.ts`):
 * - Make (`/image/make`, a session at `/image/make/<id>`): sessions pinned to an engine line, in folders, with the image agent
 *   and the sessions agent (`make/`). Sessions live under `scratch/`. Image Scratchpad was a plugin of its own: its old routes and
 *   remembered view choices carry over.
 * - Edit › Bulk (boards of many pictures) and Edit › Detail (one main picture with named references), under `edit/`.
 * - Import (`/image/import`): pictures from outside, read by vision and the picture judge, under `import/`.
 */
export const imageEditManifest = {
  id: 'image-edit', contractVersion: 1, version: 2, label: 'Image', navigationLabel: 'Image', colors: { light: '#2563c9', dark: '#6ea8fe' },
  description: 'Make pictures in sessions pinned to an engine line, bring pictures in (Import: files and folders, read by vision and the picture judge), then edit them with Qwen-Image 2.1: Bulk boards of many pictures, and Detail sessions with one main picture and named references; every picture keeps its whole edit history.',
  sectionId: 'edit', basePath: '/image',
  workspace: 'required',
  state: { legacyKeys: ['images.sessions.search'], legacyPlugins: ['image-scratchpad'] },
  legacyRoutes: [
    { from: '/edit', to: '/image/edit/bulk' },
    { from: '/edit/$boardId', to: '/image/edit/bulk/$boardId' },
    { from: '/images', to: '/image/make' },
    { from: '/images/lines/$lineId', to: '/image/make' },
    { from: '/images/folders/$folderId', to: '/image/make/folders/$folderId' },
    { from: '/images/$sessionId', to: '/image/make/$sessionId' },
  ],
  agents: [
    { id: 'image-scratchpad', subject: 'image-session', document: `${SCRATCH_IMAGES}/{subject}/session.json` },
    { id: 'image-sessions', subject: 'image-library', document: `${SESSIONS_AGENT}/{subject}/conversation.json` },
    { id: 'image-edit', subject: 'image-edit-board', document: `${EDIT_BOARDS}/{subject}/conversation.json` },
    { id: 'image-detail', subject: 'image-detail-session', document: 'edit/detail/{subject}/conversation.json' },
  ],
  conductor: { contractVersion: 1, agents: ['image-scratchpad', 'image-sessions', 'image-edit', 'image-detail'], toolsets: ['research'] },
  requirements: { services: ['weightroom', 'comfyui'], modelGroups: ['image'], proxyAgents: [{ id: 'research', whenToolsets: ['research'] }] },
  capabilities: {
    provides: [{ id: 'image-library', version: 1 }, { id: 'image-edit', version: 1 }, { id: 'image-detail', version: 1 }, { id: 'image-import', version: 1 }],
    requires: [{ id: 'model-library-navigation', version: 3, optional: true }, { id: 'video-h3test', version: 1, optional: true }],
  },
  storage: { roots: [{ prefix: 'scratch/', area: 'images' }, { prefix: 'edit/', area: 'images' }, { prefix: 'import/', area: 'images' }] },
  api: {
    modules: ['src/plugins/image-edit/make/client/api.ts', 'src/plugins/image-edit/client/api.ts', 'src/plugins/image-edit/client/detail-api.ts', 'src/plugins/image-edit/client/import/api.ts'],
    paths: ['/api/images/', '/api/edit/', '/api/detail/', '/api/import/'],
    cleanup: ['cancelScratchJob', 'cancelEditWork', 'cancelDetailWork', 'cancelImportWork'],
  },
} as const satisfies PluginManifest
