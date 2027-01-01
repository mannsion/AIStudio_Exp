import { test } from 'bun:test'
import { assertEquals } from '../support/assert.ts'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { parseCatalog } from '../../src/lib/catalog/schema.ts'
import { parsePolicies } from '../../src/lib/policies/schema.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { QWEN3_TTS_ENGINE } from '../../src/plugins/sound/contracts/engines.ts'
import { encodeWavPcm16 } from '../../src/plugins/sound/domain/wav.ts'
import { createSoundRunner } from '../../src/plugins/sound/server/runner.ts'
import { createSoundService } from '../../src/plugins/sound/server/service.ts'
import { createSoundStore, soundLimitsFromPolicies } from '../../src/plugins/sound/server/store.ts'

async function loadFixtures() {
  const catalogRaw = JSON.parse(await readFile(new URL('../../defaultSettings/app/catalog.json', import.meta.url), 'utf8'))
  const policiesRaw = JSON.parse(await readFile(new URL('../../defaultSettings/app/policies.json', import.meta.url), 'utf8'))
  const parsed = parseCatalog(catalogRaw.value)
  return {
    catalog: { ...parsed, engines: [...parsed.engines, QWEN3_TTS_ENGINE] },
    policies: parsePolicies(policiesRaw.value),
  }
}

function fakeToneWav(seconds = 4): Uint8Array {
  const sr = 24000
  const samples = new Float32Array(sr * seconds)
  for (let i = 0; i < samples.length; i++) samples[i] = 0.4 * Math.sin((2 * Math.PI * 330 * i) / sr)
  return encodeWavPcm16(samples, sr)
}

test('sound service & store: folders, sessions, generate, dialogue, review taste, Voice Bank and WAV upload', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-sound-test-'))
  try {
    const { catalog, policies } = await loadFixtures()
    const fileStore = createDiskFileStore(dir)
    const store = createSoundStore(fileStore, soundLimitsFromPolicies(policies))
    const ensuredStages: string[] = []
    const wav = fakeToneWav(4)

    const runner = createSoundRunner({
      ensureStage: async (_label, stage) => { ensuredStages.push(stage) },
      publishState: () => {},
      reportModelUse: () => {},
      runEngine: async (req) => {
        if (req.tool === 'generate') {
          return {
            result: {
              ok: true,
              takes: [{ index: 0, text: String(req.args.text ?? ''), file: 'take_1.wav', seed: 42, metrics: {} }],
              voiceReference: req.args.mode === 'design-clone'
                ? { file: 'voice_reference.wav', text: String(req.args.refText ?? req.args.text ?? ''), language: 'English', instruct: String(req.args.instruct ?? ''), metrics: {} }
                : null,
              metrics: { vramPeakGb: 6.2 },
            },
            files: { 'take_1.wav': wav, 'voice_reference.wav': wav },
          }
        }
        if (req.tool === 'dialogue') {
          return {
            result: {
              ok: true,
              file: 'scene.wav',
              cues: [
                { index: 0, lineId: 'line-1', speaker: 'Ryan', text: 'Move out!', startSec: 0, endSec: 2, durationSec: 2 },
                { index: 1, lineId: 'line-2', speaker: 'Mira', text: 'Right behind you.', startSec: 2.3, endSec: 4, durationSec: 1.7 },
              ],
              lines: [],
              metrics: {},
            },
            files: { 'scene.wav': wav },
          }
        }
        return { result: { ok: true, file: 'processed.wav', metrics: {} }, files: { 'processed.wav': wav } }
      },
    })

    const service = createSoundService({
      workspace: async () => ({ workspaceId: 'test-ws', store, catalog, policies }),
      runner,
    })

    // Folders & sessions
    const folder = await service.createFolder({ name: 'RPG Cast', rules: ['Warm cinematic narration'] })
    const session = await service.createSession({ name: 'Captain Auditions', folder: folder.id })
    assertEquals((await service.listSessions()).length, 1)

    // Design -> Clone + saveVoice straight to Voice Bank
    const gen = await service.generate({
      sessionId: session.id,
      mode: 'design-clone',
      instruct: 'Confident 40s female captain, resonant alto',
      text: 'Hold steady now, we only get one shot.',
      texts: ['Hold steady now, we only get one shot.'],
      saveVoice: { name: 'Mira' },
    })
    assertEquals(gen.clips.length, 1)
    assertEquals(gen.savedVoice?.name, 'Mira')
    assertEquals(ensuredStages, ['qwen3-tts-1.7b-design', 'qwen3-tts-1.7b-base'])

    // Dialogue mixing CustomVoice + saved Voice Bank clone
    const dlg = await service.dialogue({
      sessionId: session.id,
      lines: [
        { mode: 'custom', speaker: 'Ryan', text: 'Move out!', instruct: 'Urgent' },
        { mode: 'clone', voiceId: gen.savedVoice!.id, text: 'Right behind you.' },
      ],
    })
    assertEquals(dlg.cues.length, 2)
    assertEquals(dlg.clip.operation, 'dialogue')

    // Pure TS WAV upload (no GPU needed)
    const uploaded = await service.uploadSessionAudio({
      sessionId: session.id,
      fileName: 'sample.wav',
      bytes: wav,
      origin: 'upload',
      refText: 'Testing one two three.',
    })
    assertEquals(uploaded.clip.operation, 'upload')
    assertEquals(uploaded.clip.seconds, 4)

    // Keep / Yeet review records taste
    const review = await service.reviewClips({
      sessionId: session.id,
      keep: [gen.clips[0]!.id],
      yeet: [uploaded.clip.id],
    })
    assertEquals(review.kept, 1)
    assertEquals(review.yeeted, 1)
    assertEquals(review.session.taste.kept.length, 1)
    assertEquals(review.session.taste.yeeted.length, 1)

    // Deleting folder moves session back to root safely
    await service.deleteFolder(folder.id)
    const after = await service.getSession(session.id)
    assertEquals(after.session.folder, null)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})
