import type { PluginManifest } from '~/lib/plugins/contracts'
import { QWEN3_TTS_ENGINE } from './engines'
import { SOUND_HOME } from './paths'
import { SOUND_ROOT } from './storage'
import {
  SOUND_LIBRARY_PROFILE, SOUND_LIBRARY_SUBJECT, SOUND_MAKE_PROFILE, SOUND_SESSION_SUBJECT,
  soundLibraryConversation, soundSessionConversation,
} from './targets'

/**
 * Sound: local open-weight speech, voice design, zero-shot voice cloning, multi-speaker dialogues and
 * audio finishing powered by Qwen3-TTS (and any future sound engines), with models fetched and managed
 * through Weightroom. Tree: Sound › Make (folders and sessions) and Voices (reusable workspace voice bank).
 */
export const soundManifest = {
  id: 'sound',
  contractVersion: 1,
  version: 1,
  label: 'Sound',
  navigationLabel: 'Sound',
  colors: { light: '#c2410c', dark: '#fb923c' },
  description: 'Make speech clips, design original voices from plain English, clone voices from 3-second samples, and direct multi-speaker dialogues with Qwen3-TTS and Weightroom-managed sound engines.',
  sectionId: 'sound',
  basePath: SOUND_HOME,
  workspace: 'required',
  state: { legacyKeys: [], legacyPlugins: [] },
  agents: [
    { id: SOUND_MAKE_PROFILE, subject: SOUND_SESSION_SUBJECT, document: soundSessionConversation('{subject}') },
    { id: SOUND_LIBRARY_PROFILE, subject: SOUND_LIBRARY_SUBJECT, document: soundLibraryConversation('{subject}') },
  ],
  conductor: {
    contractVersion: 1,
    agents: [SOUND_MAKE_PROFILE, SOUND_LIBRARY_PROFILE],
    toolsets: ['research'],
  },
  requirements: {
    services: ['weightroom'],
    optionalServices: ['media'],
    modelGroups: [],
    proxyAgents: [{ id: 'research', whenToolsets: ['research'] }],
  },
  capabilities: {
    provides: [],
    requires: [{ id: 'model-library-navigation', version: 3, optional: true }],
  },
  engines: [QWEN3_TTS_ENGINE],
  storage: { roots: [{ prefix: SOUND_ROOT, area: 'videos' }] },
  api: {
    modules: ['src/plugins/sound/client/api.ts'],
    paths: ['/api/sound/'],
    cleanup: ['cancelSoundRun', 'stopAllSoundRuns'],
  },
} as const satisfies PluginManifest
