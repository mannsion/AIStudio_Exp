import type { PluginManifest } from '~/lib/plugins/contracts'

/**
 * Video: everything made with MiniMax H3, one node in the workspace tree holding four places (`./paths.ts`):
 * - Scratch (`/video/scratch`, a session at `/video/scratch/<id>`): one H3 clip at a time from any mix of words, pictures, videos,
 *   audio, a pose rig or a control video, with Bit (`video-scratch`) working it in front of you. Sessions live under `video/scratch/`.
 * - H3Test (`/video/h3test`, a session at `/video/h3test/<id>`): a Scratch session of kind 'test' to try one shot at a time (Fastest, Turbo NSFW
 *   and Quality in one click), with the same Bit. Sessions live under `video/scratch/`.
 * - Scripts (`/video/scripts`, a session at `/video/scripts/<id>`): a story written as scenes and shots, with Bit (`video-scripts`).
 *   Sessions live under `video/scripts/`.
 * - Library (`/video/library`): every finished take and stitched string of Scratch and Scripts.
 */
export const videoManifest = {
  id: 'video', contractVersion: 1, version: 4, label: 'Video', navigationLabel: 'Video', colors: { light: '#0e7c86', dark: '#5fd3dc' },
  description: 'Make videos with MiniMax H3: one clip at a time in Scratch; one shot tried three ways in H3Test; whole stories in Scripts; everything finished in the Library.',
  sectionId: 'video', basePath: '/video',
  workspace: 'required',
  state: { legacyKeys: [], legacyPlugins: [] },
  legacyRoutes: [
    { from: '/video/$sessionId', to: '/video/scratch/$sessionId' },
  ],
  agents: [
    { id: 'video-scratch', subject: 'video-session', document: 'video/scratch/{subject}/conversation.json' },
    { id: 'video-scripts', subject: 'scripts-session', document: 'video/scripts/{subject}/conversation.json' },
  ],
  conductor: { contractVersion: 1, agents: ['video-scratch', 'video-scripts'], toolsets: ['research'] },
  requirements: {
    services: ['comfyui', 'media', 'weightroom'], optionalServices: ['comfyui-video'], modelGroups: ['image', 'video'],
    proxyAgents: [{ id: 'research', whenToolsets: ['research'] }],
  },
  capabilities: { provides: [{ id: 'video-h3test', version: 1 }], requires: [{ id: 'image-library', version: 1, optional: true }, { id: 'image-import', version: 1, optional: true }, { id: 'image-detail', version: 1, optional: true }, { id: 'model-library-navigation', version: 3, optional: true }] },
  storage: { roots: [{ prefix: 'video/', area: 'videos' }] },
  api: {
    modules: ['src/plugins/video/scratch/client/api.ts', 'src/plugins/video/scripts/client/api.ts'],
    paths: ['/api/video/', '/api/scripts/'],
    cleanup: ['cancelVideoWork', 'cancelScriptsWork'],
  },
} as const satisfies PluginManifest
