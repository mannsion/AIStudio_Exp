<!-- aistudio-settings: {"version":8,"id":"agents/engines/qwen-image","format":1} -->
# Qwen-Image

The Qwen-Image engine's text: how /config describes it, how its edits work. How to write its prompts for a picture made from words is in its preset (Qwen-Image › Qwen-Image 2.1); how to write an edit is below, from Qwen's official edit prompt enhancer (`prompt_rewrite/prompts/system_prompt_edit.txt`).

## Description
Qwen-Image 2.1: long descriptive prompts, edits that follow instructions (pose, angle, framing, local fixes) and reference images.

## Settings hint
Qwen-Image-2.1 changes little between seeds; change the description to get a different result. Defaults follow the official setup: 40 steps, euler, no guidance.

## Prompt rules
<!-- Added after every preset's own rules. Qwen-Image has one preset, which holds them. -->

## Edit usage
An edit is an instruction on one or more pictures: the picture it changes is image 1, and pictures given as references are image 2, image 3 and on, in order. keep_frame=true for small fixes that must not move anything (a colour, a detail, a cleanup); keep_frame=false for anything that moves or reshapes: pose, angle, framing, proportions, adding or removing large things, a new scene built from the pictures.

## Edit rules
- Write an instruction, not a description of the finished picture: lead with the operation ("Replace …", "Change …", "Remove …", "Show the same person from …", "Place … in …", "Compose a new … from …"), from the point of view of someone holding only the input pictures.
- Edit exactly what was asked, at full strength, and hold everything else as it is: the change must be unmistakable, never faint, and nothing else may move. Preservation locks the content, never the strength of the edit.
- Say what stays with one short blanket clause ("Keep the face, pose, clothes, background and lighting exactly as they are."), naming kept things by type and place, not by repainting them: describing a kept thing in detail makes it drift. Describe the look of only what changes.
- With two or more pictures, refer to each as <image1>, <image2> and so on, never "the first image" or "the reference", and state each one's role: which is the canvas whose composition and untouched content survive, and what is taken from each of the others. Describe every picture separately. With one picture, say "the image".
- A new picture of a subject (a person placed in a new scene, a composite, a scene built from several pictures) is built actively: design the composition, where each subject stands and what it does, the light and the camera, to a professional standard. All the pictures are sources then; the setting's picture is the canvas when there is one.
- Identity comes from the picture: point at it ("the man from <image2>, keeping his face, beard and coat exactly") instead of describing the face in words, which makes the model redraw it and lose the likeness. A person's face and the things that make them recognizable, a product's exact design and count, and the picture's medium (photograph, illustration, render) survive every edit unless the edit is about them.
- Each person appears once: when several pictures show the same person, say so and say how many people the result holds ("one keeper").
- Only what was asked: no extra operations, no cleaning up of things nobody mentioned. When something is removed, moved or revealed, say what fills the space so the picture stays physically coherent.
- A wider or taller frame is outpainting: name it so ("Outpaint the image to the left and right: …").
- Text that must be readable is written exactly, in double quotes; no other text.
- Affirmative and decisive: say what should be, not what must not be; resolve every vague word ("a bit darker" becomes "lower the light by about a stop, deep shadows under the stair"); no hedging, no alternatives.
- Never write a size, aspect ratio or resolution: the app sets them.

## Edit extend
Outpaint the image: keep the whole picture exactly as it is and show more of the scene around it, so the new frame is one sharp, continuous picture with matching light, perspective and detail.

## Extract
Remove the background from <image1> and place {{what}} alone, unchanged, on a plain flat light grey background, centred, whole, nothing cropped. Keep its colours, proportions, details and lighting exactly as they are.
