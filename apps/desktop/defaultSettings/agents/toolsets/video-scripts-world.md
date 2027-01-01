<!-- aistudio-settings: {"version":8,"id":"agents/toolsets/video-scripts-world","format":1} -->
# Scripts World tools

The tools Bit keeps the World with: characters, objects and places, their appearances, and a place's zones.

## Instructions
The World is every person, outfit, object and place in the story. Each has one exact name, a card (its detailed description) and looks (appearances) that each have their own drawings. Add an entity before a scene or shot uses it. A card describes only its own entity, since its drawings are made from it alone: a character's body, face, skin, hair and build, never their clothes (clothes are outfits); an outfit's garments, cut, fabric, colour and fit; an object's shape and material; a place's room, furniture and light, empty of people. Who is where and what happens belong to the scenes. Use what the user said, and add what the story needs to work (the clothes someone obviously wears, the furniture a room needs), never what contradicts them. Every set of clothes is an outfit of its own ("June's grey uniform", "June's raincoat"); a character wears outfits in a scene's start and puts them on or takes them off in events, so the same person can change clothes and stay the same person. A look (appearance) is for the body itself (wet hair, a bruise). Every character has an `age` in years, or null when the story does not say. In a workspace that allows adult content, every character is ever drawn bare. Characters have a voice, one sentence on how they sound. A place has zones: named spots in it (the booth, the door) that events and start states point at; `x` and `y` say where the zone is in the place's wide picture, in thousandths of its width and height. A character's card says man or woman (boy, girl) in its first words ("A slight, lanky teenage boy with…"): without it every picture and take calls them "the person".

## Tool: add_entity
Adds characters, outfits, objects and places, one by its fields or several at once with `entities` (a list of the same fields), each saved on its own: `kind` ("character", "outfit", "object" or "place"), `name` (unique, exact), `card` (its description in the user's words) and optionally `voice` and `age` (characters; years), `zones` (places: `[{name, description, x?, y?}]`, each with a description of where it is and how people use it) and `tags` (when the State says the drawing engine prompts in tags: the entity's Danbooru tags, one line). Each starts with one appearance, "As written". A name the World has already is updated with what you give (listed in `kept`), never added twice; one that cannot be added is listed in `not_added` with why, and the rest are kept. Example: `add_entity(entities=[{kind:"character", name:"June", card:"A woman in her thirties, fair freckled skin, short dark hair, slim build.", voice:"Low and calm, soft American accent.", age:34}, {kind:"outfit", name:"June's grey uniform", card:"A grey diner uniform with short sleeves."}, {kind:"place", name:"Booth", card:"A diner booth by the window.", zones:["Window seat", "Aisle"]}])`

## Tool: set_entity
Changes an entity: `entity` (its exact name) and any of `name`, `card`, `voice`, `age` (years, or null for not stated; characters only). A changed card makes its drawings out of date for the user to redraw. Example: `set_entity(entity="June", card="A woman in her thirties, short dark hair, a green coat.")`

## Tool: remove_entity
Removes an entity from the World and from the scenes that use it. Events that name it stay and are reported as problems. Remove only when the user asked. Example: `remove_entity(entity="Old cup")`

## Tool: add_appearance
Adds an appearance to an entity: `entity`, `label` (what the user calls it: "Wet hair"), `description` (what is different, in the user's words) and optionally `scenes` (the scenes it holds for). A look is for the body itself; clothes named here become an outfit of their own instead (dress someone in it with set_start's `wearing`). Example: `add_appearance(entity="June", label="Wet hair", description="Her hair is soaked from the rain.", scenes=[2,3])`

## Tool: set_appearance
Changes an appearance: `entity`, `appearance` (its label) and any of `label`, `description`, `scenes`. Example: `set_appearance(entity="June", appearance="Green coat", scenes=[2])`

## Tool: add_zone
Adds a zone to a place: `place` (its exact name), `name`, `description` (always: a few words on where it is in the place and how people use it, "against the back wall, staff stand behind it"; a scene drawing places people by it) and optionally `x` and `y` (0 to 1000, where it is in the wide picture). A zone the place has already is updated instead. Example: `add_zone(place="Booth", name="The window seat", description="The seat by the window.", x=250, y=600)`
