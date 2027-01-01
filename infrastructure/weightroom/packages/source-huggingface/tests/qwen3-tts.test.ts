import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { classify } from '../../core/mod.ts'
import { claimsFromTensorSignatures } from '../../formats/mod.ts'
import { selectHfFiles } from '../src/selection.ts'
import { hfVariants } from '../src/variants.ts'
import { toSearchHit, toModelDetail } from '../src/mapping.ts'

const QWEN3_TTS_TREE = [
  { path: '.gitattributes', size: 1500 },
  { path: 'README.md', size: 12000 },
  { path: 'LICENSE', size: 11357 },
  { path: 'config.json', size: 4421 },
  { path: 'generation_config.json', size: 245 },
  { path: 'merges.txt', size: 1671839 },
  { path: 'model.safetensors', size: 3833402552 },
  { path: 'preprocessor_config.json', size: 127 },
  { path: 'speech_tokenizer/config.json', size: 2336 },
  { path: 'speech_tokenizer/configuration.json', size: 76 },
  { path: 'speech_tokenizer/model.safetensors', size: 682293092 },
  { path: 'speech_tokenizer/preprocessor_config.json', size: 234 },
  { path: 'tokenizer_config.json', size: 7344 },
  { path: 'vocab.json', size: 2776833 },
]

test('selectHfFiles + hfVariants: Qwen3-TTS repo selects whole loadable model folder', () => {
  const selection = selectHfFiles(QWEN3_TTS_TREE)
  assertEquals(selection.kind, 'folder')
  assertEquals(selection.selected.includes('model.safetensors'), true)
  assertEquals(selection.selected.includes('speech_tokenizer/model.safetensors'), true)
  assertEquals(selection.selected.includes('config.json'), true)
  assertEquals(selection.selected.includes('vocab.json'), true)
  assertEquals(selection.selected.includes('README.md'), false)
  assertEquals(selection.selected.includes('.gitattributes'), false)

  const variants = hfVariants(QWEN3_TTS_TREE)
  assertEquals(variants.length, 1)
  assertEquals(variants[0].layout, 'folder')
  assertEquals(variants[0].format, 'folder')
  assertEquals(variants[0].recommended, true)
  assertEquals(variants[0].files.length, 11)
})

test('mapping + signatures: Qwen3-TTS VoiceDesign, Base and Tokenizer classify cleanly', () => {
  const model = {
    id: 'Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign',
    sha: '5ecdb67327fd37bb2e042aab12ff7391903235d3',
    pipeline_tag: 'text-to-speech',
    library_name: 'qwen-tts',
    tags: ['qwen-tts', 'safetensors', 'qwen3_tts', 'text-to-speech'],
    siblings: QWEN3_TTS_TREE.map((e) => ({ rfilename: e.path, size: e.size })),
  }
  const hit = toSearchHit(model)
  assertEquals(hit.kind, 'tts')
  assertEquals(hit.family, 'qwen3-tts-design')
  const detail = toModelDetail(model)
  assertEquals(detail.versions[0]?.variants?.[0]?.layout, 'folder')

  const baseSig = classify(claimsFromTensorSignatures([
    { name: 'talker.code_predictor.lm_head.0.weight', shape: [2048, 1024] },
    { name: 'speaker_encoder.asp.conv.weight', shape: [1536, 3072, 1] },
  ]))
  assertEquals(baseSig.kind, 'tts')
  assertEquals(baseSig.family, 'qwen3-tts-base')

  const customSig = classify(claimsFromTensorSignatures([
    { name: 'talker.code_predictor.lm_head.0.weight', shape: [2048, 1024] },
    { name: 'talker.model.embed_tokens.weight', shape: [3072, 2048] },
  ]))
  assertEquals(customSig.kind, 'tts')
  assertEquals(customSig.family, 'qwen3-tts')

  const tokSig = classify(claimsFromTensorSignatures([
    { name: 'encoder.encoder.layers.0.self_attn.q_proj.weight', shape: [512, 512] },
    { name: 'decoder.decoder.0.conv.weight', shape: [1536, 1024, 7] },
    { name: 'decoder.upsample.0.0.conv.weight', shape: [1024, 1024, 2] },
  ]))
  assertEquals(tokSig.kind, 'audio-encoder')
  assertEquals(tokSig.family, 'qwen3-tts-tokenizer')
})
