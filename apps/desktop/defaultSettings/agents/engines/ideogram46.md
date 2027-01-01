<!-- aistudio-settings: {"version":1,"id":"agents/engines/ideogram46","format":1} -->
# Ideogram 4.6 Dev

The Ideogram 4.6 Dev engine's text: how /config describes it and how its edits work. How to write its prompts is in its preset (Ideogram 4.6 Dev › Ideogram 4.6 Dev).

## Description
Ideogram 4.6 Dev (Ideogram, December 2026): a 9.3B single-stream DiT paired with Qwen3-VL-8B and FLUX.2 VAE for text-to-image generation and precise multi-turn, multi-reference editing. With Magic Prompt enabled, plain natural language prompts or edit instructions are expanded into Ideogram 4.6's native JSON caption automatically; Snapback preserves untouched pixels across edits. Licence: Ideogram 4.6 Non-Commercial (allows non-commercial and commercial use under US$1M annual revenue; Hugging Face repo requires accepting terms).

## Settings hint
12 steps, euler sampler, Ideogram4Scheduler (mu 1.25, std 2.25, alpha 0.25), no guidance (CFG disabled), sides in multiples of 32. Enable `magic_prompt` for plain prose prompts; disable it only if providing raw Ideogram JSON captions.

## Prompt rules
- Describe the scene, typography, layout, and materials concretely; literal rendered text stays inside double quotes verbatim.

## Edit usage
Send a clear edit instruction describing what changes and what stays the same. The source image is the first reference and up to seven additional reference images are passed alongside it. Snapback keeps unedited regions aligned across chained edits.

## Edit rules
- State exact edits clearly; describe what stays unchanged rather than using negative constraints.
- Put rendered text changes in double quotes verbatim in the target language.
- Do not write pixel sizes or aspect ratios in the prompt: the app sets the output frame.

## Edit extend
Extend the source image naturally into the new frame area with matching perspective, lighting, colour palette, and detail so there is no visible seam.

## Extract
A single {{what}}, isolated cleanly on a neutral flat background, preserving its exact shape, materials, colours, and details from image 1.
