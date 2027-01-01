<!-- aistudio-settings: {"version":1,"id":"agents/engines/hidream-o1","format":1} -->
# HiDream-O1

The HiDream-O1 engine's text: how /config describes it, how its instruction edits work. How to write its prompts is in its preset (HiDream-O1 › HiDream-O1).

## Description
HiDream-O1-Image (HiDream-AI): an 8B model in one checkpoint that holds its diffusion transformer, a Qwen3-VL-8B text decoder and a pixel VAE, so no other encoder or VAE is loaded. It draws up to 2048 pixels a side from plain English prompts and edits by instruction on up to ten pictures, the one it changes and up to nine references. Full, the undistilled model, draws in 50 steps at guidance 5; Dev, the distilled model, draws in 28 steps with no guidance. Licence: MIT, so commercial use is allowed.

## Settings hint
Full: 50 steps at cfg 5 with uni_pc and normal (shift 3; shift 1 with two or more references); its card recommends it for edits. Dev: 28 steps at cfg 1 with lcm and normal; a negative prompt does nothing at cfg 1.

## Prompt rules
<!-- Added after every preset's own rules. HiDream-O1 has one preset, which holds them. -->

## Edit usage
An edit is an instruction on up to ten pictures: the picture it changes and up to nine references. The one checkpoint reads the references together with the instruction. With the picture alone, the instruction changes it; with references, each one defines a subject, and the instruction places them together in one new scene. The Dev file is the faster one; the Full file, for quality, is the one the model card recommends for edits.

## Edit rules
- Write the instruction as a short, direct sentence that names the change ("remove the earphones"), as the model card's edit examples do.
- With references, describe the new scene in full: where each subject stands, what it does, and the light and the setting.
- Say nothing about size: the result takes its source picture's size, floored to a multiple of 32.

## Edit extend
<!-- Written from the model card's instruction edits and Qwen-Image's instruction forms, not from a render (read 2026-10-19); the card documents no outpainting. -->
Extend the picture outwards: keep the whole picture exactly as it is and show more of the scene around it, so the new frame is one continuous picture with matching light, perspective and detail.

## Extract
<!-- Written from the model card's instruction edits and Qwen-Image's instruction forms, not from a render (read 2026-10-19); the card documents no background removal. -->
Remove the background from the provided picture and place {{what}} alone, unchanged, on a plain flat light grey background, centred, whole, nothing cropped. Keep its colours, proportions, details and lighting exactly as they are.
