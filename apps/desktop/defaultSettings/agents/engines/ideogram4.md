<!-- aistudio-settings: {"version":1,"id":"agents/engines/ideogram4","format":1} -->
# Ideogram 4

The Ideogram 4 engine's text: how /config describes it and why it cannot edit. How to write its prompts is in its preset (Ideogram 4 › Ideogram 4).

## Description
Ideogram 4.0 (Ideogram, June 2026): a 9.3B model that reads only a structured JSON caption, never plain text, and is strong at typography and layout: the words a picture shows, where each element sits in the frame and the colours it uses. It takes no picture and no instruction, so it cannot edit. Its unconditional twin, a second model loaded beside it, supplies the negative pass. Licence: the Ideogram Non-Commercial Model Agreement allows the model only for non-commercial purposes, so a picture made to go into or advertise a revenue-generating product or service is not covered.

## Settings hint
Default: 20 steps at cfg 7 with mu 0.0 and std 1.75. Quality: 48 steps with std 1.5; the prompting guide's examples use it. Turbo: 12 steps with mu 0.5, the fewest. Cfg drops to 3 for the last steps of every run. There is no negative prompt: the unconditional twin does that pass.

## Prompt rules
<!-- Added after every preset's own rules. Ideogram 4 has one preset, which holds them. -->

## Edit usage
Ideogram 4 cannot edit: it takes no picture and no instruction. A change is a new picture from a new JSON caption, so the caption describes the whole result again.

## Edit rules
<!-- Empty: Ideogram 4 has no edit path, so no edit rules apply. -->

## Edit extend
<!-- Empty: Ideogram 4 has no edit path, so nothing extends a picture. -->

## Extract
<!-- Empty: Ideogram 4 has no edit path, so it cannot take a thing out of a picture. -->
