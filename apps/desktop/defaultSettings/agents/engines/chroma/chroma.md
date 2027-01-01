<!-- aistudio-settings: {"version":3,"id":"agents/engines/chroma/chroma","format":1} -->
# Chroma1-HD

How to prompt Chroma1-HD: one paragraph of natural-language prose, read by its T5-XXL encoder. Every example in its model card is prose; its negative prompt is a list of tags.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
- sampler: euler
- cfg: 3.8
- steps: 26

## Negative tags

## Rules
<!-- Sources: lodestones/Chroma1-HD model card (its diffusers example and its ComfyUI workflow, ComfyUI_Chroma1-HD_T2I-workflow.json); Comfy-Org's image_chroma_text_to_image template. -->
- Describe the finished image in one paragraph of plain English sentences. The card's and the template's examples lead with the subject, then its look, its light and its setting.
- Be concrete: colours with a modifier, materials, where the light comes from, and where things sit relative to each other.
- Text in the image: put the exact words in double quotes and say where they appear (the template's example: a title that says "CHROMA1-HD" in large white 3D letters).
- End with the medium and the light in a few words, as the template's example does ("Amateur photography. Natural light. Subtle shadows.").
- The negative tags above are added to every negative prompt; add what must not appear to them, as tags.
- The workflow fixes the schedule (beta, alpha and beta 0.45, 26 steps); a prompt does not change it.
- Never contradict yourself. Changing a trait means changing every part of the prompt that mentions it.

## Example
A close-up photograph of a red fox sitting in fresh snow at the edge of a pine forest. Its thick winter coat is rust-coloured and its eyes are amber; it looks straight into the camera with its ears pricked forward. Soft morning light comes low from the left and throws long blue shadows across the snow. Amateur photography, natural light, shallow depth of field.

## Prompt length
- min: 40
- max: 120
- note: the card's example runs 52 words and the template's 62; a long, concrete paragraph works best
