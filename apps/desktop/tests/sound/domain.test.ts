import { readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assertEquals, assertStringIncludes, assertThrows } from '../support/assert.ts'
import { join } from 'node:path'
import { QWEN3_TTS_ENGINE } from '../../src/plugins/sound/contracts/engines.ts'
import type { SoundEngine } from '../../src/lib/engines/types.ts'
import type { SoundLibrary } from '../../src/plugins/sound/contracts/types.ts'
import { parseAgentDoc, findSection } from '../../src/lib/agent-docs/format.ts'
import { renderSoundEngineGuide } from '../../src/plugins/sound/domain/prompting.ts'
import { ownSoundOverrides, resolveSoundScope, wouldCycleFolder } from '../../src/plugins/sound/domain/scopes.ts'
import { stagesForDialogue, stagesForGenerate, stagesForTokenize } from '../../src/plugins/sound/domain/stages.ts'
import {
  cloneReferenceAdvisories, resolveLanguage, resolveSpeaker, resolveVariant,
  validateDialogueLines, validateGenerationRequest,
} from '../../src/plugins/sound/domain/validation.ts'
import { decodeWav, encodeWavPcm16, measureDecodedWav } from '../../src/plugins/sound/domain/wav.ts'

const ENGINE = QWEN3_TTS_ENGINE as SoundEngine

test('sound scopes: inherits library -> folder -> session and clamps 0.6b modes', () => {
  const library: SoundLibrary = {
    version: 1,
    defaults: { variant: '1.7b', language: 'Japanese', normalize: 'lufs-14' },
    rules: ['Keep broadcast clarity'],
    folders: [
      {
        id: 'f1', name: 'Drafts', description: '', parent: null,
        setup: { variant: '0.6b', mode: 'design' },
        rules: ['Fast turnaround'], hiddenRules: [], createdAt: 1, updatedAt: 1,
      },
    ],
  }
  const resolved = resolveSoundScope({
    engines: [ENGINE],
    library,
    session: { name: 'S1', folder: 'f1', setup: {}, rules: ['No clipping'], hiddenRules: [] },
  })
  assertEquals(resolved.variant.value, '0.6b')
  // 0.6b does not support design -> clamped to custom
  assertEquals(resolved.mode.value, 'custom')
  assertEquals(resolved.language.value, 'Japanese')
  assertEquals(resolved.normalize.value, 'lufs-14')
  assertEquals(resolved.activeRules, ['No clipping', 'Fast turnaround', 'Keep broadcast clarity'])

  const own = ownSoundOverrides({ variant: '0.6b', language: 'English' }, resolved)
  assertEquals(own, { language: 'English' })
})

test('sound scopes: detects folder parent cycles', () => {
  const lib: Pick<SoundLibrary, 'folders'> = {
    folders: [
      { id: 'a', name: 'A', description: '', parent: null, setup: {}, rules: [], hiddenRules: [], createdAt: 1, updatedAt: 1 },
      { id: 'b', name: 'B', description: '', parent: 'a', setup: {}, rules: [], hiddenRules: [], createdAt: 1, updatedAt: 1 },
    ],
  }
  assertEquals(wouldCycleFolder(lib, 'a', 'b'), true)
  assertEquals(wouldCycleFolder(lib, 'a', 'a'), true)
  assertEquals(wouldCycleFolder(lib, 'b', null), false)
})

test('sound validation: enforces 0.6b no-instruct and no-design, ICL refText, speakers and languages', () => {
  const v17 = resolveVariant(ENGINE, '1.7b')
  const v06 = resolveVariant(ENGINE, '0.6b')
  assertEquals(resolveSpeaker(ENGINE, 'uncle fu'), 'Uncle_Fu')
  assertEquals(resolveLanguage(ENGINE, 'jp'), 'Japanese')

  // 0.6b rejects VoiceDesign
  assertThrows(() => validateGenerationRequest({
    engine: ENGINE, variant: v06, mode: 'design', text: 'Hello', instruct: 'Warm voice',
    hasReference: false, maxTakes: 4, maxTextChars: 4000, maxInstructChars: 1200,
  }), Error, 'does not support "design"')

  // 0.6b rejects instruct on CustomVoice
  assertThrows(() => validateGenerationRequest({
    engine: ENGINE, variant: v06, mode: 'custom', text: 'Hello', speaker: 'Ryan', instruct: 'Whisper',
    hasReference: false, maxTakes: 4, maxTextChars: 4000, maxInstructChars: 1200,
  }), Error, 'does not support natural-language instruction')

  // 1.7b allows instruct on CustomVoice
  const ok = validateGenerationRequest({
    engine: ENGINE, variant: v17, mode: 'custom', text: 'Hello', speaker: 'Ryan', instruct: 'Warm whisper',
    hasReference: false, maxTakes: 4, maxTextChars: 4000, maxInstructChars: 1200,
  })
  assertEquals(ok.speaker, 'Ryan')

  // Clone requires refText unless xVectorOnly
  assertThrows(() => validateGenerationRequest({
    engine: ENGINE, variant: v17, mode: 'clone', text: 'New line',
    hasReference: true, refText: '', xVectorOnly: false, maxTakes: 4, maxTextChars: 4000, maxInstructChars: 1200,
  }), Error, 'requires refText')

  validateGenerationRequest({
    engine: ENGINE, variant: v17, mode: 'clone', text: 'New line',
    hasReference: true, refText: '', xVectorOnly: true, maxTakes: 4, maxTextChars: 4000, maxInstructChars: 1200,
  })

  // Dialogue validation
  validateDialogueLines(ENGINE, v17, [
    { mode: 'custom', speaker: 'Ryan', text: 'Ready?', instruct: 'Urgent', pauseAfterMs: 300 },
    { mode: 'design', text: 'Always.', instruct: 'Calm low female alto' },
  ], { maxLines: 40, maxTextChars: 4000, maxInstructChars: 1200 })

  // Reference advisories
  const advisories = cloneReferenceAdvisories({ seconds: 1.2, clippedSamples: 25, peakDbfs: 0, leadingSilenceMs: 0, trailingSilenceMs: 0 })
  assertEquals(advisories.length, 2)
})

test('sound stages: resolves minimal Weightroom stages and skips official stage for community fine-tunes', () => {
  assertEquals(stagesForGenerate({ engine: ENGINE, variantId: '1.7b', mode: 'design' }), ['qwen3-tts-1.7b-design'])
  assertEquals(stagesForGenerate({ engine: ENGINE, variantId: '1.7b', mode: 'design-clone' }), ['qwen3-tts-1.7b-design', 'qwen3-tts-1.7b-base'])
  assertEquals(stagesForGenerate({ engine: ENGINE, variantId: '1.7b', mode: 'custom', modelPath: 'tts/qwen3-tts/my-community-finetune' }), [])
  assertEquals(stagesForDialogue({
    engine: ENGINE, defaultVariantId: '0.6b',
    lines: [{ mode: 'custom', speaker: 'Ryan', text: 'Hi' }, { mode: 'design', instruct: 'Warm', text: 'Hey' }],
  }), ['qwen3-tts-0.6b-custom', 'qwen3-tts-1.7b-design'])
  assertEquals(stagesForTokenize(ENGINE, '1.7b'), ['qwen3-tts-tokenizer-12hz'])
})

test('sound wav: encodes, decodes, and measures deterministic PCM16 acoustics + 128-bin peaks', () => {
  const sr = 24000
  const samples = new Float32Array(sr) // 1 second
  for (let i = 0; i < sr; i++) samples[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / sr)
  const wav = encodeWavPcm16(samples, sr)
  const decoded = decodeWav(wav)
  assertEquals(decoded?.sampleRate, sr)
  assertEquals(decoded?.channels, 1)
  const metrics = measureDecodedWav(decoded!)
  assertEquals(metrics.seconds, 1)
  assertEquals(metrics.clippedSamples, 0)
  assertEquals(metrics.peaks.length, 128)
  assertEquals(metrics.peakDbfs > -7 && metrics.peakDbfs < -5, true)
})

test('sound prompting: renders full Qwen3-TTS master guide including paralinguistics and emotional arcs', async () => {
  const raw = await readFile(join(import.meta.dirname!, '../../defaultSettings/agents/engines/qwen3-tts.md'), 'utf8')
  const stripped = raw.replace(/^<!--[\s\S]*?-->\s*/, '')
  const doc = parseAgentDoc(stripped)
  const guide = renderSoundEngineGuide(ENGINE, {
    text: (_id, section) => findSection(doc, section)?.text ?? '',
  }, [])
  assertStringIncludes(guide, '**Performance & paralinguistics mastery:**')
  assertStringIncludes(guide, '**Emotional arcs, beat-splitting & mixing:**')
  assertStringIncludes(guide, 'normalize: "none"')
  assertStringIncludes(guide, 'pauseAfterMs: 0')
  assertStringIncludes(guide, 'without laughing')
  assertStringIncludes(guide, 'Mood-Variant Voice Bank')
})
