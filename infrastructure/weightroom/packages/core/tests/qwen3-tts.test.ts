import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { claimsFromPath, classify, defaultViewLink, familyFromHf, fitFor, isWithin, kindFromHfTask, TARGETS } from '../mod.ts'

test('qwen3-tts: family tree, Hugging Face mapping, path hints, default links and target fit', () => {
  assertEquals(kindFromHfTask('text-to-speech'), 'tts')
  assertEquals(kindFromHfTask('audio-to-audio'), 'audio-encoder')

  assertEquals(isWithin('qwen3-tts-design', 'qwen3-tts'), true)
  assertEquals(isWithin('qwen3-tts-custom', 'qwen3-tts'), true)
  assertEquals(isWithin('qwen3-tts-base', 'qwen3-tts'), true)
  assertEquals(isWithin('qwen3-tts-tokenizer', 'qwen3-tts'), true)
  assertEquals(isWithin('qwen3-tts', 'qwen3'), false)

  // Official repos map straight to their specific child family
  assertEquals(familyFromHf({ repo: 'Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign', tags: ['qwen3_tts'] }).family, 'qwen3-tts-design')
  assertEquals(familyFromHf({ repo: 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice', tags: ['qwen3_tts'] }).family, 'qwen3-tts-custom')
  assertEquals(familyFromHf({ repo: 'Qwen/Qwen3-TTS-12Hz-1.7B-Base', tags: ['qwen3_tts'] }).family, 'qwen3-tts-base')
  assertEquals(familyFromHf({ repo: 'Qwen/Qwen3-TTS-Tokenizer-12Hz', tags: ['qwen3_tts_tokenizer_12hz'] }).family, 'qwen3-tts-tokenizer')

  // Community fine-tune referencing Base maps via base_model
  assertEquals(familyFromHf({ repo: 'someone/my-anime-voice', baseModel: 'Qwen/Qwen3-TTS-12Hz-1.7B-Base', tags: ['qwen3_tts'] }).family, 'qwen3-tts-base')

  // Path hints shadow `qwen3` so a Qwen3-TTS folder never misclassifies as a text LLM
  const pathClaims = claimsFromPath('tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign/model.safetensors')
  const classified = classify(pathClaims, { format: 'folder' })
  assertEquals(classified.kind, 'tts')
  assertEquals(classified.family, 'qwen3-tts-design')
  assertEquals(classified.modality, 'audio')
  assertEquals(classified.conflicts, [])

  // Default view link places all Qwen3-TTS checkpoints under tts/qwen3-tts/
  assertEquals(defaultViewLink({ kind: 'tts', family: 'qwen3-tts-design', fileName: 'qwen-voicedesign' }), {
    view: 'comfyui', folder: 'tts', name: 'qwen3-tts/qwen-voicedesign',
  })

  const target = TARGETS.find((t) => t.id === 'sound/qwen3-tts')!
  assertEquals(fitFor({ kind: 'tts', family: 'qwen3-tts-design', format: 'folder' }, target).level, 'native')
  assertEquals(fitFor({ kind: 'tts', family: 'qwen3-tts-base', format: 'folder' }, target).level, 'native')
  assertEquals(fitFor({ kind: 'audio-encoder', family: 'qwen3-tts-tokenizer', format: 'folder' }, target).level, 'native')
  assertEquals(fitFor({ kind: 'checkpoint', family: 'sdxl', format: 'safetensors' }, target).level, 'incompatible')
})
