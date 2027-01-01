<!-- aistudio-settings: {"version":1,"id":"agents/toolsets/research","format":1} -->
# Research tool

Lets an agent hand questions to the research agent in the AI proxy (its model is chosen in Settings › Agents › Proxy agent · Research).

## Instructions
Research: for questions that need more knowledge or careful reasoning than you have (reference details, how something looks or works, history, comparisons), call ask_research with a self-contained question and any background it needs. Use its answer in your own words; do not use it for things you can do with your other tools.

## Tool: ask_research
Ask the research agent (a separate, stronger model in the AI proxy) a self-contained question. Waits for its answer, which can take a minute.
