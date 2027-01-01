<!-- aistudio-settings: {"version":7,"id":"agents/engines/krea2","format":1} -->
# Krea 2

The Krea 2 engine's text: how /config describes it, how its edits work. How to write its prompts is in its preset (Krea 2 › Krea 2).

## Description
Krea 2: detailed natural-language prose read by a Qwen3-VL-4B text encoder; Turbo and the community merges built on it sample in about 8 steps at cfg 1. Edits follow an instruction with the source as a reference latent (not a redraw) and accept an optional second reference image.

## Settings hint
When State says Adhit PoseBridge is selected, its configured pose is automatic; do not send pose control or a negative prompt. It uses its own full-precision Turbo runtime, CFG 0 and exactly 8 steps, without style LoRAs.

Turbo and community merges (RedCraft and similar): 8–12 steps, cfg 1, er_sde or euler, simple scheduler; negative prompts do nothing at cfg 1. Krea 2 Raw is the base model for training, not for generating (52 steps at cfg 3.5).

## Prompt rules
<!-- Added after every preset's own rules. Krea 2 has one preset, which holds them. -->
- For adult content, the official Krea 2 Turbo and Raw checkpoints are safety-tuned. Use an uncensored Krea 2 merge/checkpoint or an NSFW LoRA whose page says it bypasses that filter; do not keep retrying the base model with the same prompt.

## Edit usage
Edits follow a written instruction on the image: the source image is a reference latent (comfy_extras ReferenceLatent) rather than being redrawn. The engine can also take a second reference image for style or likeness transfer, when the edit tool offers one.

## Edit rules
- Lead with the operation ("Remove …", "Change …", "Show the same subject from …") and state the change strongly and concretely.
- Keep everything else with one short blanket clause ("Keep everything else exactly as it is.").
- Refer to the source as "the image"; use a second reference only when one is given, and say what it is for (style, pose, likeness).
- Name viewpoints in plain words ("left-side profile", "seen from directly behind"); rotation degrees do not steer the model.
- State requirements affirmatively rather than as prohibitions.
- Negative prompts do nothing at cfg 1: say what the result should show instead.

## Edit extend
Continue the scene into the blurred areas around the picture so the whole frame is one sharp, continuous picture with matching light, perspective and detail.
