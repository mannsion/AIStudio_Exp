export const README_LORA = `---
license: creativeml-openrail-m
base_model: stabilityai/stable-diffusion-xl-base-1.0
instance_prompt: pixel art
tags:
- text-to-image
- stable-diffusion-xl
- lora
- diffusers
widget:
- text: pixel art, a cute corgi
  output:
    url: images/example.png
---

# Pixel Art XL

![Sample](./images/example.png)
`

export const README_SHARDED = `---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- qwen3.8
- qwen3_5
---

# Clef

Sharded test model card.
`

export const README_FIXTURES: Record<string, string> = {
  'readme-lora.md': README_LORA,
  'readme-sharded.md': README_SHARDED,
}
