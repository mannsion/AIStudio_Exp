import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { comfyFolderFor, kindFromCivitaiType, kindFromComfyFolder } from '../src/kinds.ts'

test('comfyFolderFor / kindFromComfyFolder round trip for every kind with a folder', () => {
  for (
    const kind of [
      'checkpoint', 'diffusion-model', 'lora', 'vae', 'text-encoder', 'clip-vision', 'controlnet', 'embedding',
      'upscaler', 'ipadapter', 'detector', 'segmentation', 'hypernetwork', 'style-model', 'gligen', 'photomaker',
      'motion-module', 'vae-approx', 'face-restore', 'face-analysis', 'background-removal', 'audio-encoder', 'tts',
      'model-patch', 'latent-upscaler',
    ] as const
  ) {
    const folder = comfyFolderFor(kind)
    assertEquals(typeof folder, 'string')
    assertEquals(kindFromComfyFolder(folder!), kind)
  }
  assertEquals(comfyFolderFor('llm'), null)
  assertEquals(comfyFolderFor('llm-projector'), null)
})

test('kindFromComfyFolder: aliases', () => {
  assertEquals(kindFromComfyFolder('unet'), 'diffusion-model')
  assertEquals(kindFromComfyFolder('clip'), 'text-encoder')
  assertEquals(kindFromComfyFolder('animatediff_motion_lora'), 'lora')
  assertEquals(kindFromComfyFolder('sams'), 'segmentation')
  assertEquals(kindFromComfyFolder('ULTRALYTICS'), 'detector')
  assertEquals(kindFromComfyFolder('mvadapter'), null)
  assertEquals(kindFromComfyFolder('unirig'), null)
  assertEquals(kindFromComfyFolder('ultrashape'), null)
  assertEquals(kindFromComfyFolder('skintokens'), null)
  assertEquals(kindFromComfyFolder('diffusers'), null) // format, not a kind folder
})

test('kindFromCivitaiType: confirmed live Civitai type strings', () => {
  assertEquals(kindFromCivitaiType('Checkpoint'), { kind: 'checkpoint' })
  assertEquals(kindFromCivitaiType('LORA'), { kind: 'lora', variant: 'lora' })
  assertEquals(kindFromCivitaiType('LoCon'), { kind: 'lora', variant: 'locon' })
  assertEquals(kindFromCivitaiType('DoRA'), { kind: 'lora', variant: 'dora' })
  assertEquals(kindFromCivitaiType('TextualInversion'), { kind: 'embedding' })
  assertEquals(kindFromCivitaiType('VAE'), { kind: 'vae' })
  assertEquals(kindFromCivitaiType('Controlnet'), { kind: 'controlnet' })
  assertEquals(kindFromCivitaiType('Upscaler'), { kind: 'upscaler' })
  assertEquals(kindFromCivitaiType('MotionModule'), { kind: 'motion-module' })
  assertEquals(kindFromCivitaiType('Hypernetwork'), { kind: 'hypernetwork' })
  assertEquals(kindFromCivitaiType('Poses'), { kind: 'other' })
  assertEquals(kindFromCivitaiType('Wildcards'), { kind: 'other' })
  assertEquals(kindFromCivitaiType('Workflows'), { kind: 'other' })
  assertEquals(kindFromCivitaiType('AestheticGradient'), { kind: 'other' })
  assertEquals(kindFromCivitaiType('Other'), { kind: 'other' })
  assertEquals(kindFromCivitaiType('LyCORIS'), { kind: 'lora', variant: 'unknown' }) // defensive, not a live enum value
  assertEquals(kindFromCivitaiType('NoSuchType'), null)
})

test('a projector is named by its GGUF architecture or its file-name prefix', async () => {
  const { kindFromFileName, kindFromGgufArchitecture } = await import('../src/kinds.ts')
  assertEquals(kindFromGgufArchitecture('clip'), 'llm-projector')
  assertEquals(kindFromGgufArchitecture('qwen3moe'), null)
  assertEquals(kindFromFileName('mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf'), 'llm-projector')
  assertEquals(kindFromFileName('MMPROJ_model.gguf'), 'llm-projector')
  assertEquals(kindFromFileName('mmprojector.gguf'), null)
  assertEquals(kindFromFileName('Qwen3.8-Flash-Next-IQ3_XXS-00001-of-00002.gguf'), null)
})
