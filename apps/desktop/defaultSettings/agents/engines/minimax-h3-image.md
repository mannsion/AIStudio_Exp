<!-- aistudio-settings: {"version":3,"id":"agents/engines/minimax-h3-image","format":1} -->
# MiniMax H3 Image

The MiniMax H3 Image engine's text: how /config describes it, how its edits work. How to write its prompts is in its preset (MiniMax H3 Image › MiniMax H3 Image).

## Description
MiniMax H3 Image (MiniMax, 2026-11-10): the MiniMax H3 transformer without its audio layers, 33B parameters, distilled to draw in 6 steps with no guidance. It reads the prompt through H3's own Qwen3-VL-32B text encoder and decodes with its own image VAE. One model both draws and edits: an edit takes the picture it changes and up to fifteen references. It works at about 4 to 20 megapixels and is best near 16; the app draws at 2048 × 2048 (4 megapixels) unless a size is chosen. Licence: the MiniMax-H3-Image Community License, whose territory excludes the United States, the European Union, the United Kingdom and South Korea.

## Settings hint
6 steps at cfg 1 with the euler sampler and the simple scheduler, its official recipe; it takes no negative prompt. Larger sizes up to about 16 megapixels draw more detail and take longer.

## Prompt rules
<!-- Added after every preset's own rules. MiniMax H3 Image has one preset, which holds them. -->

## Edit usage
An edit is a full description of the finished picture, not a one-line instruction. The picture it changes is <Picture 1>; the references follow as <Picture 2>, <Picture 3> and on to <Picture 16>, in the order given. Every picture reaches the model through its text encoder and as a reference image, and the prompt names each one by its tag. The app sets the size of the result.

## Edit rules
<!-- Sources, read 2026-11-12: the MiniMax-H3-Image model card (huggingface.co/MiniMaxAI/MiniMax-H3-Image: Request parameters, Full Workflow, examples/revised_prompt.edit.txt) and ComfyUI's MiniMaxH3ImageConditioning (comfy_extras/nodes_minimax_h3.py, v0.45.2). -->
- Open with the task in one or two sentences: what changes, where, and into what, in concrete terms.
- Then give every picture a role by its tag: "The woman in a red coat in <Picture 1> is the subject. The leather bag in <Picture 2> is what she now carries." Use every picture given.
- Then describe the finished picture as a whole, layout first and details after, and say for each subject what is kept ("her face, hair and coat stay as they are") and what changes.
- Put any text the picture must show in double quotes with where it sits, and say whether existing text is kept.
- Write it in English, in full: the model uses the prompt as given and expands nothing.
- No negative prompt and no size: the model takes no negative, and the app sets the size.

## Edit extend
The whole of <Picture 1> stays in the picture, unchanged, and the scene continues into the new space around it in the same medium: one sharp, continuous picture with matching light, perspective and detail.

## Extract
A single {{what}} from <Picture 1>, alone and unchanged, centred, whole and uncropped on a plain flat light grey background, its colours, proportions, details and lighting exactly as in <Picture 1>, and the rest of the frame plain grey.
