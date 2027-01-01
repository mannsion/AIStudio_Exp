<!-- aistudio-settings: {"version":3,"id":"agents/engines/moss-image","format":1} -->
# MOSS-Image

The MOSS-Image engine's text: how /config describes it, how its edits work. How to write its prompts for a picture made from words is in its preset (MOSS-Image › MOSS-Image); how to edit is below.

## Description
MOSS-Image (OpenMOSS, Apache-2.0), the SFT checkpoint: a 5B single-stream DiT that reads long English prose, up to about 4,000 tokens, through its own Qwen3.5-9B encoder. Strong at text set in the picture and at placing several things. It draws best at 1 to 2 megapixels in multiples of 16, and samples with guidance, so its negative prompt works. Edits re-draw a picture from a full prompt; they do not follow instructions.

## Settings hint
The defaults are the model card's steps, guidance and sampler: 50 steps, guidance 3, euler, with the simple scheduler. Guidance 3 suits the long prompts this engine expects. A short request must be expanded into prose, not sent as a short prompt. The template's faster set (25 steps, guidance 2.5, er_sde) draws sooner but less exactly.

## Prompt rules
<!-- Added after the preset's own rules, to every MOSS-Image prompt. The engine has one preset, which holds most of them. -->
- MOSS-Image reads long prose, not labels. A short user request must be expanded into a complete visual description of one to three paragraphs before it is sent.
- Write in English: the model learned most from English. Chinese and other languages work too, and text in the picture keeps the language it was given.
- Layout boxes (`layout` on generate) place things: a list of elements, each a noun, a box [top, left, bottom, right] on a 0 to 1000 grid and a desc of what it is and looks like (never where it is). The prompt is then the caption of the whole picture and cites each element as {{0}}, {{1}} and so on, in list order. Edits take no layout.
- Negative prompts work on this engine: what must stay out goes in the negative prompt, never written into the description.

## Edit usage
Edits re-draw the source picture from a complete prompt that describes the result (img2img); they do not follow instructions. Start from the picture's own prompt (its record shows it), describe the whole result in the same prose style, and choose denoise by how much may change. The result keeps the source's size, and a new shape is cut from the middle of the picture.

## Edit rules
- Write the full description of the result, every element it should have, not an instruction ("remove the hat"): leave out what should go and describe what is there instead.
- A low denoise keeps the composition, colours and details, which suits clean-up and small corrections. A higher one lets clothing, hair, expression and lighting change. Near the top of the range the pose and layout loosen; for more than that, generate a new picture.
- Keep the medium, style and subjects the same in the description unless the edit is meant to change them.
- Quote visible text exactly and say where it sits, as the preset's rules say.
- Never write a size or resolution: the app sets it.

## Edit extend
<!-- Empty: an img2img edit cuts a new shape from the middle of the picture, so no space around it is filled. -->

## Extract
<!-- Empty: the engine cannot extract. Its edits re-draw the whole picture, so nothing can be taken out alone. -->
