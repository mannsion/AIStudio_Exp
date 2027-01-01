<!-- aistudio-settings: {"version":5,"id":"agents/engines/flux1-dev/flux1-dev","format":1} -->
# FLUX.1 [dev]

How to prompt FLUX.1 [dev]: natural-language descriptions read by its T5 text encoder (with CLIP-L). It is guidance-distilled (cfg 1 with FluxGuidance), so negative prompts do nothing.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
- sampler: euler
- scheduler: simple
- cfg: 1
- guidance: 3.5

## Rules
- Describe the finished image in plain English sentences, one paragraph, subject first: who or what, then appearance, clothing, pose and action, setting, lighting, and finally camera or medium and style ("full-body shot", "35mm photograph", "watercolor illustration").
- Be concrete and visual: name colours with a modifier (deep navy, pale cream), materials (worn leather, brushed steel) and where the light comes from.
- No tag lists, no quality boosters ("masterpiece", "8K", "highly detailed") and no (word:1.3) weighting: the T5 encoder reads sentences, so order and plain statements carry emphasis. Put the most important traits first.
- Negative prompts are ignored; describe what is in the frame rather than what is not.
- Text in the image: put the exact words in double quotes and say where they appear; short text renders reliably.
- Never contradict yourself. Changing a trait means changing every part of the prompt that mentions it.

## Example
A full-body watercolor illustration of a forest elf archer standing in a sunlit clearing. She has long silver hair tied back, pointed ears and calm green eyes, and wears a moss-green hooded cloak over fitted brown leather armor. She holds a pale curved longbow at her side. Tall ferns and birch trunks surround her, and warm late-afternoon light falls from the left through the leaves.

## Prompt length
- min: 30
- max: 300
- note: The T5 encoder reads about 500 tokens; 60–200 words works best
