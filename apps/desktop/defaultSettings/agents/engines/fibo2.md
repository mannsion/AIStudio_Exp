<!-- aistudio-settings: {"version":1,"id":"agents/engines/fibo2","format":1} -->
# Fibo 2.0

The Fibo 2.0 engine's text: how /config describes it, how its edits work. How to write its prompts is in its preset (Fibo 2.0 › Fibo 2.0).

## Description
Fibo 2.0 (Bria, 8B): one model that both draws and edits, read through a Qwen3-VL-4B text encoder and decoded with the FLUX.2 autoencoder. It reads plain prose or Bria's structured JSON caption, and an edit takes up to four pictures named in the prompt. It works at about 1 megapixel. It is trained on licensed data and draws no adult content.

## Settings hint
Drawing runs the dev checkpoint: 30 to 50 steps at cfg 5, euler with the simple scheduler. Edits run the edit turbo checkpoint: 4 steps at cfg 1. An empty negative prompt is the null caption the model was trained with.

## Prompt rules
<!-- Added after every preset's own rules. Fibo 2.0 has one preset, which holds them. -->

## Edit usage
An edit is an instruction, or a JSON caption of the result with an `edit_instruction` key. The source picture is <image_1>; the reference pictures follow as <image_2>, <image_3> and <image_4>, in the order given (at most four pictures in all). Name a picture the way the instruction uses it: "Put the coat from <image_2> on the woman in <image_1>." The picture is drawn at about 1 megapixel, in the source's shape; the app sets the size.

## Edit rules
- Write the change as one clear instruction: what changes, where, and into what, in concrete terms (colour, material, size, pose, position).
- Refer to the source as <image_1> and to each reference as <image_2>, <image_3> and <image_4>. Use every picture given and say what each supplies (a face, a garment, a style, a background).
- Name what must stay: "Keep her face, pose and the background unchanged."
- Use frame-relative places (left of the frame, in the foreground). Mention only what the pictures show.
- Put on-image text in double quotes, verbatim.
- Do not write a size, aspect ratio or resolution: the app sets them.
- Leave the negative prompt empty.

## Edit extend
The whole of <image_1> stays in the picture, and the scene continues into the new space around it in the same medium: one sharp, continuous picture with matching light, perspective and detail.

## Extract
A single {{what}}, alone and unchanged, centred, whole and uncropped on a plain flat light grey background, its colours, proportions, details and lighting exactly as in <image_1>, and the rest of the frame plain grey.
