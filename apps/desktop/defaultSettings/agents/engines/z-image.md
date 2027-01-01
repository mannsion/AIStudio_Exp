<!-- aistudio-settings: {"version":2,"id":"agents/engines/z-image","format":1} -->
# Z-Image

The Z-Image engine's text: how /config describes it, how its img2img edits work. How to write its prompts is in its preset (Z-Image › Z-Image).

## Description
Z-Image (Tongyi-MAI): a 6B single-stream diffusion transformer read by a Qwen3-4B text encoder, strong at photorealism and at English and Chinese text. Turbo, the default, is distilled to draw in 8 steps at cfg 1, so it runs no negative pass; the base model takes 28 to 50 steps and a negative prompt. Edits re-draw the image (img2img), and a Fun Union ControlNet steers a picture's pose, depth or canny edges.

## Settings hint
Turbo (the default): 8 steps, cfg 1, res_multistep, simple; a negative prompt does nothing at cfg 1. Base: 28 to 50 steps at cfg 3 to 5 with the same sampler and scheduler, where a negative prompt helps.

## Prompt rules
<!-- Added after every preset's own rules. Z-Image has one preset, which holds them. -->

## Edit usage
Edits re-draw the image from a complete prompt describing the result (img2img); they do not follow instructions. Start from the image's own prompt (its record shows it), rewrite what changes, and choose denoise by how much may change.

## Edit rules
- Write the full prompt for the result, every element the picture should have, not an instruction ("remove the hat"): leave out what should go.
- denoise 0.25 to 0.4: colours, small details and cleanup; composition and pose stay. 0.45 to 0.6: clothing, hair, expression or lighting change; the layout stays. 0.65 to 0.85: pose and larger elements may change and the composition loosens. For more than that, generate a new image.
- The result keeps the source image's size. There are no instruction edits, frame-locked edits or reference images with this engine.
- Negative prompts do nothing on Turbo at cfg 1: say what the result should show instead.

## Edit extend
<!-- Empty: img2img edits only crop to a new shape; they cannot fill space around a picture. -->

## Extract
<!-- Empty: Z-Image redraws from a prompt and follows no instruction, so it cannot take one thing out of a picture onto a plain background. Taking one thing out onto a plain background needs an instruction edit engine (Qwen-Image). -->
