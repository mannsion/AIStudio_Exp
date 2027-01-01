<!-- aistudio-settings: {"version":4,"id":"agents/engines/minimax-h3-image/minimax-h3-image","format":1} -->
# MiniMax H3 Image

How to prompt MiniMax H3 Image: a detailed English description of the whole picture, read by H3's Qwen3-VL-32B text encoder. MiniMax's own service expands a short prompt into such a description before it draws; AIStudio sends the prompt as written, so the prompt must already be that full description.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
- sampler: euler
- scheduler: simple
- cfg: 1
- steps: 6

## Rules
<!-- Sources, read 2026-11-12: the MiniMax-H3-Image model card (huggingface.co/MiniMaxAI/MiniMax-H3-Image: "expects a detailed English description of the whole image", the prompt "Used as given, truncated to 4096 tokens", 6 steps and guidance 1 only, negative_prompt "Rejected", examples/revised_prompt.t2i.txt for the order) and Comfy-Org's image_minimax_h3_image_t2i template. -->
- Write the finished picture as one detailed paragraph of plain English, in declarative sentences; only quoted text keeps its own language.
- State the task first: the kind of picture and its medium and style ("an overhead photograph", "a flat vector poster"), before any detail.
- Then the layout: what is where in the frame, in frame-relative places (in the centre, at the upper left, in the foreground), before the details of each part.
- Then each subject in concrete terms: colours, materials, counts, clothing, pose and what it does, and where it sits relative to the others.
- Put every piece of text the picture must show in double quotes, exactly as written, and say where it appears and how it looks.
- Finish with the light and the atmosphere: where the light comes from, its colour and the shadows it casts.
- Decide everything the request leaves open as one concrete plan; never hedge, offer alternatives or judge quality.
- Describe what is in the picture, never how good or how real it is: no "realistic skin texture", "visible pores", "highly detailed", "ultra sharp", "8k" or other quality and realism words. The model already draws fine texture, and asking for it makes skin and surfaces coarse and gritty (reported by several users on the model's discussion pages, 2026-11-11 to 11-12).
- Never write a negative, a size, an aspect ratio or a pixel count: the model takes no negative prompt and the app sets the size.

## Example
An overhead photograph of a breakfast table laid for two on a pale oak tabletop with visible grain. In the centre stands a white ceramic teapot with a thin blue rim, steam rising from its spout. To its left, a round plate holds two slices of sourdough toast spread with butter and apricot jam, a silver knife resting across the edge. To its right, a matching plate carries a soft-boiled egg in a yellow egg cup beside a few slices of cucumber. At the upper left, a glass of orange juice catches the light; at the lower right, a folded linen napkin in sage green lies under a fork. A small folded card in the upper right reads "Good morning" in black handwritten letters. Soft morning light falls from the upper left, casting long, gentle shadows toward the lower right and warming the wood.

## Prompt length
- min: 120
- max: 700
- note: the card's own expanded prompts run about 250 words for a picture and about 500 for an edit; the encoder reads up to 4096 tokens
