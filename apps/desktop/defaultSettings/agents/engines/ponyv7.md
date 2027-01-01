<!-- aistudio-settings: {"version":1,"id":"agents/engines/ponyv7","format":1} -->
# Pony V7

The Pony V7 engine's text: how /config describes it, how its img2img edits work. How to write its prompts is in its preset (Pony V7 › Pony V7).

## Description
Pony V7: an AuraFlow model for characters in many styles and species, read by a Pile-T5 XL encoder. Its prompts mix special tags, a plain description and style words; natural sentences work too. Edits re-draw the image (img2img).

## Settings hint
At least 30 steps with euler and the simple scheduler, cfg 3.5 (the model card asks for at least 30 steps; its workflows use cfg 3.5). Sizes run from 768 to 1536 pixels a side. The negative prompt is empty by default: the model card's workflows send none.

## Prompt rules
<!-- Added after every preset's own rules. Pony V7 has one preset, which holds them. -->

## Edit usage
Edits re-draw the image from a complete prompt describing the result (img2img); they do not follow instructions. Start from the image's own prompt (its record shows it), rewrite what changes, and choose denoise by how much may change.

## Edit rules
- Write the full prompt for the result in the preset's template, not an instruction ("remove the hat"): describe the image as it should be and leave out what should go.
- denoise sets how much may change: about 0.3 keeps the composition and fixes details, 0.6 changes clothing, hair, expression or lighting, 0.8 allows a new pose. The default is 0.6.
- The result keeps the source image's size. There are no instruction edits, frame-locked edits or reference images with this engine.
