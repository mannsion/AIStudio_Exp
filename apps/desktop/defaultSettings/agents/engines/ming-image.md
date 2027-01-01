<!-- aistudio-settings: {"version":1,"id":"agents/engines/ming-image","format":1} -->
# Ming-Image 0.2 Design

The Ming-Image 0.2 Design engine's text: how /config describes it and how its edits work.

## Description
Ming-Image 0.2 Design (InclusionAI / Ant Group, MIT, November 2026): a 6B DiT paired with a Ling-mini-2.0 MLLM encoder designed for high-resolution UI drafts, posters, e-commerce heroes, spatial renders, and crisp multilingual typography, with instruction editing via `TextEncodeMingImageEdit`.

## Settings hint
12 steps, euler sampler, simple scheduler, no CFG, sides in multiples of 16 (native 2048×2048 for dense typography and design compositions).

## Prompt rules
- Describe hierarchy, typography, layout bands, colour palette, and style notes explicitly.

## Edit usage
Pass the source image and optional reference images along with a clear edit instruction describing layout, text, or element changes.

## Edit rules
- Keep typography inside double quotes and describe alignment, contrast, and style when editing text or posters.
- State all changes and preserved elements positively; negative prompts are unused.

## Edit extend
Continue the design, background surface, borders, and lighting seamlessly into the extended canvas.

## Extract
Isolate {{what}} cleanly on a plain neutral background while keeping exact shapes, typography, colours, and details from image 1.
