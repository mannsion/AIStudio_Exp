<!-- aistudio-settings: {"version":2,"id":"agents/engines/flux3-klein","format":1} -->
# FLUX 3 Image Klein

The FLUX 3 Image Klein engine's text: how /config describes it, how its edits work. How to write its prompts is in its preset (FLUX 3 Image Klein › FLUX 3 Image Klein).

## Description
FLUX 3 Image Klein (Black Forest Labs, 5.6B, distilled): a full scene caption read by a Qwen3-VL-4B text encoder, sampled in 16 steps with no guidance. Edits take a picture and up to seven reference pictures and follow a complete caption of the result with the edit folded in. An edit with keep_frame runs the consistency LoRA workflow, so it stays on the source frame.

## Settings hint
16 steps at cfg 1 (no guidance), euler with the simple scheduler: the distilled checkpoint's own settings. Negative prompts do nothing at cfg 1, so describe what the picture shows instead.

## Prompt rules
<!-- Added after every preset's own rules. FLUX 3 Image Klein has one preset, which holds them. -->
- Layout boxes (`layout` on generate) fix where each thing goes: use them when positions or sizes matter (several subjects, a pose sheet, a set composition). The prompt is then the caption of the whole picture and cites each element where it belongs as {{0}}, {{1}} and so on, in the order of the list.
- Each element is a noun (a lowercase class word: person, head, lamp), a box [top, left, bottom, right] on a 0 to 1000 grid of the frame, and a desc. The desc says what the thing is and looks like (identity, colour, material, clothes, expression), never where it is: the box places it.

## Edit usage
An edit is a complete caption of the result, with the change folded in: the whole picture as it should look afterwards, written as the prompt. A one-line instruction reframes the shot, so do not send one. The source picture is <ref_image_0>; the reference pictures follow as <ref_image_1>, <ref_image_2> and on, in the order given. The app sets the output's size and shape.

## Edit rules
- Write the result in full, as one caption: every subject that stays, the change where it belongs, the setting, the light and the camera.
- Refer to the source as <ref_image_0> and to each reference as <ref_image_1>, <ref_image_2> and so on. Use every picture given, and say what each one supplies (a face, a garment, a style, a background).
- Identify each referent by its real appearance, and mention only what the pictures show.
- State every end state concretely (colour, size, pose, material, position) and use frame-relative places. No hedging and no quality or mood judgements.
- Say what fills a removed region, and cover the knock-on effects of a change: shadows, reflections, occlusion, perspective, scale and lighting.
- Close with one compact clause that names what stays unchanged. A person keeps their identity, face and accessories unless asked otherwise.
- Put on-image text in double quotes, verbatim and in its original language, with its typography and placement.
- Layout boxes also work on edits (`layout` on edit): the instruction is then the caption of the result and cites each element as {{0}}, {{1}}; a box moves, adds or places a thing. Descs say how things look, never where.
- Do not write a size, aspect ratio or resolution: the app sets them.
- Negative prompts do nothing at cfg 1: say what the result shows instead.

## Edit extend
The whole of <ref_image_0> stays in the picture, and the scene continues into the new space around it in the same medium: one sharp, continuous picture with matching light, perspective and detail.

## Extract
A single {{what}}, alone and unchanged, centred, whole and uncropped on a plain flat light grey background, its colours, proportions, details and lighting exactly as in <ref_image_0>, and the rest of the frame plain grey.
