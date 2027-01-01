<!-- aistudio-settings: {"version":1,"id":"agents/engines/chroma","format":1} -->
# Chroma1-HD

The Chroma engine's text: how /config describes it, how its img2img edits work. How to write its prompts is in its preset (Chroma1-HD › Chroma1-HD).

## Description
Chroma1-HD: an open base model (Apache 2.0, 8.9B parameters, built on FLUX.1-schnell) read by a T5-XXL encoder. It takes long natural-language prose and a real negative prompt. Edits re-draw the image (img2img).

## Settings hint
About 26 steps with euler on a beta schedule (alpha and beta 0.45) at cfg 3.8, the settings of the model author's ComfyUI workflow. The schedule is part of the workflow, not a setting. The model card's diffusers example runs 40 steps at guidance 3.0.

## Prompt rules
<!-- Added after every preset's own rules. Chroma1-HD has one preset, which holds them. -->

## Edit usage
Edits re-draw the image from a complete prompt describing the result (img2img); they do not follow instructions. Start from the image's own prompt (its record shows it), rewrite what changes, and choose denoise by how much may change.

## Edit rules
- Write the full prose prompt for the result, not an instruction ("remove the hat").
- denoise sets how much may change: about 0.3 keeps the composition and fixes details, 0.6 changes clothing, hair, expression or lighting, 0.8 allows a new pose. The default is 0.6.
- The result keeps the source image's size. There are no instruction edits, frame-locked edits or reference images with this engine.
