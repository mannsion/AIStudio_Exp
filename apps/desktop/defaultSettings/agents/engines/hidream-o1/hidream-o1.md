<!-- aistudio-settings: {"version":1,"id":"agents/engines/hidream-o1/hidream-o1","format":1} -->
# HiDream-O1

How to prompt HiDream-O1: one detailed paragraph of plain English, read by its Qwen3-VL-8B text decoder. The model card's examples open with the shot and its framing, then describe each subject, so write it in that order.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
<!-- Empty on purpose: a preset's sampling overrides the declared defaults of both workflows. The generate workflow defaults to the Dev file (28 steps, cfg 1, lcm, normal) and the edit workflow to the Full file (50 steps, cfg 5, uni_pc, normal), and an empty section lets each run its own. A model's Weightroom recipe comes before either. -->

## Rules
<!-- Sources, read 2026-10-19. HiDream-O1-Image model card (huggingface.co/HiDream-ai/HiDream-O1-Image): the Full recipe (50 steps, guidance 5.0, shift 3.0) and Dev (28 steps, guidance 0.0, shift 1.0), shift 1 for two or more references (its multi-reference examples), the example prompts and their order, the Full recommendation for edits, the prompt agent and the MIT licence. Comfy-Org/HiDream-O1-Image for the packaged checkpoints. Plan section 4.5 for the nodes and sizes. -->
- Write one paragraph of plain English that says what the finished picture shows, in declarative sentences.
- Open with the shot and the framing ("a wide-angle photograph", "a medium shot at eye level"), then each subject in detail: who or what, what each wears or holds, what it is doing and where it stands in the frame. Finish with the setting, the light and the style.
- Name what is visible concretely: colours, materials, counts, and where things sit relative to each other.
- Put any text the picture must show in double quotes, exactly as written, and say where it appears.
- AIStudio sends the prompt as written and runs no prompt agent, so the detail belongs in the prompt itself.
- A negative prompt does nothing on Dev (cfg 1), and the model card documents none for Full: describe what the picture shows instead of what it lacks.
- Never write a size, an aspect ratio or a pixel count into the prompt: the app sets them.

## Example
Medium shot, eye-level, front view. A grey-haired potter sits at a wooden wheel in a sunlit studio, his forearms dusted with clay and his sleeves rolled to the elbow. He wears a faded blue apron over a white shirt, and his eyes stay fixed on the thin clay wall rising between his hands. Behind him, a row of unglazed bowls stands on a shelf in a neat line, and a small window on the left lets in warm, slanted light. The floor is pale boards scattered with shavings, and a hand-lettered card reading "Morning Kiln" hangs beside the door. The mood is quiet and absorbed, with soft natural light and an earthy palette of ochre, grey and blue.

## Prompt length
- min: 30
- max: 400
- note: no cap is documented; the card's examples run from about 10 to about 150 words, so 30 to 400 is this agent's own budget, not the model's limit
