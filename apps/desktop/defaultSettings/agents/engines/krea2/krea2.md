<!-- aistudio-settings: {"version":6,"id":"agents/engines/krea2/krea2","format":1} -->
# Krea 2

How to prompt Krea 2: detailed natural-language prose read by Qwen3-VL-4B through the same "describe the image" template as Qwen-Image (comfy/text_encoders/krea2.py). Krea 2 Turbo and the community merges built on it (RedCraft and similar) are distilled for few steps at cfg 1, where ComfyUI skips the negative pass entirely.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
- sampler: er_sde
- scheduler: simple
- cfg: 1
- steps: 8

## Rules
- Write one paragraph of plain English prose describing the finished image, subject first: who or what, their appearance, clothing (or lack of it), pose and action, then the setting, the lighting, and finally framing, camera and medium or style ("full-body shot", "35mm photograph", "oil painting").
- Detail it the way the encoder's template asks: colour, shape, size, texture, quantity, any text, and where things sit relative to each other ("to her left", "in the foreground", "behind the bar").
- Be concrete and visual: colours with a modifier (deep navy, pale cream), materials (worn leather, brushed steel) and where the light comes from.

- No tag lists, no quality boosters ("masterpiece", "best quality", "8K") and no (word:1.3) weighting: this encoder reads sentences, so order and plain statements carry emphasis. Put the most important traits first.
- Negative prompts do nothing at cfg 1: describe what is in the frame rather than what is not.
- Text in the image: put the exact words in double quotes and say where they appear.
- Never contradict yourself. Changing a trait means changing every part of the prompt that mentions it.

## Example
A full-body oil painting of a forest elf archer standing in a sunlit clearing, seen from slightly below. She has long silver hair tied back, pointed ears and calm green eyes, and wears a moss-green hooded cloak over fitted brown leather armor. A pale curved longbow hangs from her left hand. Tall ferns crowd the foreground, three birch trunks rise behind her to the right, and warm late-afternoon light falls from the upper left through the leaves, casting long soft shadows across the grass.

## Prompt length
- min: 30
- max: 300
- note: detailed prompts work best (ComfyUI's own Krea 2 template expands short ones with an LLM); 60–200 words
