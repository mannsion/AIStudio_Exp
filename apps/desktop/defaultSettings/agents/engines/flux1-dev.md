<!-- aistudio-settings: {"version":4,"id":"agents/engines/flux1-dev","format":1} -->
# FLUX.1 [dev]

The FLUX.1 [dev] engine's text: how /config describes it, how its img2img edits work. How to write its prompts is in its preset (FLUX.1 [dev] › FLUX.1 [dev]).

## Description
FLUX.1 [dev]: natural-language prompts with strong prompt following and legible short text; edits re-draw the image (img2img).

## Settings hint
About 20–30 steps is enough (28 is the reference). Guidance 3.5 suits most images: lower (2–3) looks more natural and photographic, higher follows the prompt more literally. There are no negative prompts.

## Prompt rules
<!-- Added after every preset's own rules. FLUX.1 [dev] has one preset, which holds them. -->

## Edit usage
Edits re-draw the image from a complete prompt describing the result (img2img); they do not follow instructions. Start from the image's own prompt (its record shows it), rewrite what changes, and choose denoise by how much may change.

## Edit rules
- Write the full prompt for the result, not an instruction ("remove the hat"): describe the image as it should be, leaving out what should go.
- denoise 0.3–0.45: colours, small details and cleanup; composition and pose stay. 0.5–0.65: clothing colour, hair, expression or lighting change; the layout stays. 0.7–0.85: adding or removing an object (something held, an accessory), changing the pose or larger elements; the composition loosens. Below 0.7 a new object rarely appears. For more than that, generate a new image with the updated prompt.
- The result keeps the source image's size. There are no instruction edits, frame-locked edits or reference images with this engine.
