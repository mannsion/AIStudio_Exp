import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { defaultViewLink } from '../src/views.ts'

test('defaultViewLink puts LLMs and their projectors in the LLM view by family', () => {
  assertEquals(defaultViewLink({ kind: 'llm', family: 'qwen3.8-flash-next', fileName: 'model-00001-of-00002.gguf' }), { view: 'llm', folder: 'qwen3.8-flash-next', name: 'model-00001-of-00002.gguf' })
  assertEquals(defaultViewLink({ kind: 'llm-projector', family: 'qwen3.8-flash-next', fileName: 'mmproj-F16.gguf' }), { view: 'llm', folder: 'qwen3.8-flash-next', name: 'mmproj-F16.gguf' })
  assertEquals(defaultViewLink({ kind: 'llm-projector', family: null, fileName: 'mmproj-F16.gguf' }), { view: 'llm', folder: 'other', name: 'mmproj-F16.gguf' })
})

test('defaultViewLink keeps ComfyUI kinds in their ComfyUI folder', () => {
  assertEquals(defaultViewLink({ kind: 'vae', family: null, fileName: 'ae.safetensors' }), { view: 'comfyui', folder: 'vae', name: 'ae.safetensors' })
})

test('defaultViewLink: H3 files share one minimax-h3 folder (the audio VAE too); the 32B encoder sits flat', () => {
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'minimax-h3', fileName: 'h3.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'minimax-h3/h3.safetensors' })
  assertEquals(defaultViewLink({ kind: 'lora', family: 'minimax-h3', fileName: 'l.safetensors' }), { view: 'comfyui', folder: 'loras', name: 'minimax-h3/l.safetensors' })
  assertEquals(defaultViewLink({ kind: 'vae', family: 'minimax-h3-audio', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'vae', name: 'minimax-h3/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'text-encoder', family: 'qwen3-vl-32b', fileName: 'q.safetensors' }), { view: 'comfyui', folder: 'text_encoders', name: 'q.safetensors' })
})

test('image engines of 2026-10: the ComfyUI folders the engines load from (checked 2026-10-19)', () => {
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'flux3-klein', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'flux3-klein/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'moss-image', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'moss-image/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'anima', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'anima/a.safetensors' })
  // Z-Image's children share the parent's folder, as Wan's do
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'z-image-turbo', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'z-image/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'z-image-base', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'z-image/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'checkpoint', family: 'hidream-o1', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'checkpoints', name: 'hidream-o1/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'ideogram4', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'ideogram4/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'pony-v7', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'ponyv7/a.safetensors' })
  assertEquals(defaultViewLink({ kind: 'diffusion-model', family: 'chroma', fileName: 'a.safetensors' }), { view: 'comfyui', folder: 'diffusion_models', name: 'chroma/a.safetensors' })
  // encoders sit flat, as every text encoder does; the FLUX.2 VAE lands in its own family folder
  assertEquals(defaultViewLink({ kind: 'text-encoder', family: 'qwen3.5', fileName: 'qwen3.5_9b_w4a8_gptq.safetensors' }), { view: 'comfyui', folder: 'text_encoders', name: 'qwen3.5_9b_w4a8_gptq.safetensors' })
  assertEquals(defaultViewLink({ kind: 'vae', family: 'flux2', fileName: 'flux2-vae.safetensors' }), { view: 'comfyui', folder: 'vae', name: 'flux2/flux2-vae.safetensors' })
  assertEquals(defaultViewLink({ kind: 'model-patch', family: 'z-image', fileName: 'Z-Image-Turbo-Fun-Controlnet-Union.safetensors' }), { view: 'comfyui', folder: 'model_patches', name: 'Z-Image-Turbo-Fun-Controlnet-Union.safetensors' })
})
