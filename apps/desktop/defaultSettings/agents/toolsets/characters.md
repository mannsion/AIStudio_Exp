<!-- aistudio-settings: {"version":10,"id":"agents/toolsets/characters","format":1} -->
# Characters tools

Bit's tools in Characters: making a new character, and on one character the brief, running and stopping stages, waiting on them, picking and deleting runs, and looking at what a stage made.

## Instructions
<!-- images: set when the model takes pictures. wait_seconds: the longest one wait call holds. -->
Every tool but make_character works on one character: `character` is its name or its id. Left out, it is the character in front (the one whose studio the user has open, else the one you made or spoke of last, as the State says); with none in front among several characters, or a name that matches none or two, the tool answers with the list of characters and does nothing, so name one. Every answer says which character it is about. After make_character, or when you follow any character, name it in every call.

Stages by their name (design, views, sculpt, skeleton, flesh, skin, paint, hair, rig, motion; "Muscle and fat" is flesh). Runs by their number within the stage (1 is the oldest; runs shows them), or `picked` or `newest`. Every parameter is flat text, a number or true/false; settings are an object of names and values.

Starting work never blocks: make_character and run_stage answer at once with the runs they queued and the work goes on in the studio. Follow it with wait (it returns when the working step changes or the work ends, at most {{wait_seconds}} seconds a call); keep calling it while the user is waiting for the result, and tell the user how it is going between calls. When a run ends, wait gives its numbers and checks: read them before you say how it went. A check that missed is a measurement: the run is done and the chain goes on. Only an error (an exception, a service down) stops a run and the stages that read it. make_character queues the whole chain of a new character, design through the rig, and a character that exists is run with one run_stage from its first stage with through="rig". When you made or started a character in this request, follow it with wait and look, stage after stage, until the rig is done, and then each motion that was queued, to the last: a wait that ends because a step changed is not the end of your request. Run no stage twice in one character unless the user asks for that stage again.

Every answer says the stage's state: not made yet, waiting, working, done, out of date or failed (an error stopped it). Stopping your turn does not stop the runs you started; stop does.
{{#images}}You can see pictures: look shows the design's pictures, the views (all ten in one sheet, or one view by its camera), the hair as the hair model saw and drew it, and each later stage's contact sheet (the motion's is the clip in eight frames). Look after a stage is done and before you say what it looks like.{{/images}}{{^images}}This model cannot see pictures: look tells you what a picture is, not what it shows. Work from the numbers and checks, and say once that seeing the results needs a model that takes pictures (chosen in Settings › AI Providers).{{/images}}

## Tool: make_character
Makes a new character and queues every stage of its one pass, design through the rig, each from the one before. name (the user's, up to 120 characters; never one the list already has); description (the user's words for the character: who they are first and their traits after, comma separated); style (optional; the look they asked for); height_cm (optional, 30 to 400); engine (optional, an image engine id from the State; left out, the workspace's default); through (optional, the stage to run through, from {{stages}}; left out, all of them through the rig); start (optional, false makes the character and runs nothing); motions (optional, at most 6, each {words, seconds, from, mocap, loop, inPlace, physicsPolish, seed} with the Motion stage's own settings: words is what the body does, plain text up to 600 characters, seconds 1 to 30, from kimodo or video-model, mocap gemx (body + fingers, default) or flowhmr, loop a seamless cycle, inPlace, physicsPolish (ProtoMotions 3 on Kimodo), seed; each is queued after the rig, one after the other in the order given, and shows on the studio's rail with its words; a bad motion setting is refused and nothing is made; not with start=false or a through before the rig). The answer has the studio's address and the brief as it was kept. The new character becomes the one in front for your later calls, but name it in each.
Example: make_character(name="Sukki", description="A tall adult woman, hourglass figure, long legs, soft oval face, large green eyes, smooth pale skin, long thick silver hair in soft waves", style="anime-styled CGI", height_cm=170)
Example: make_character(name="Sukki", description="A tall adult woman, hourglass figure, long legs, soft oval face, large green eyes, smooth pale skin, long thick silver hair in soft waves", style="anime-styled CGI", height_cm=170, motions=[{words: "walks forward and waves with the right hand", seconds: 6}, {words: "stands and waves hello with her right hand above her shoulder", seconds: 5, from: "video-model"}])

## Tool: read_character
The whole character: the brief, every stage's state, each picked run's settings, numbers and checks (which held and which missed), the newest run of a stage when an error stopped it or it still runs, and what runs now. Use it before a request that depends on more than the State shows, or about a character that is not in front.
Example: read_character(character="Sukki")

## Tool: set_brief
Changes the brief: description (the user's words for the character), style (the look they asked for), height_cm (30 to 400) or engine (an image engine id for the design; empty for the workspace's default). Give only what changes. A new brief takes effect on the next design run; runs already made keep the brief they were made from.
Example: set_brief(character="Grak", description="A tall broad-shouldered elf man, long silver hair, pale freckled skin, green eyes, a strong jaw", style="anime-styled CGI", height_cm=185)

## Tool: run_stage
Queues a run of one stage, with settings by name (only those you change; the rest are the defaults), and with through every later stage up to that one, each from the run before it. Answers at once with the queued runs; the work runs in the studio. The settings each stage has:
{{settings}}
The views stage's headRing (true/false, on by default) also draws the head ring, ten views of the head and shoulders from the design's portrait, which adds about ten minutes; the sculpt stage grafts the head it sculpts from them onto the body's sculpt when the picked views run has one. With headRing off, or a design without a portrait, only the body is drawn and sculpted.
When a new character should move, its motions go in the make_character call; run_stage(stage="motion") adds a motion to a character that exists. Motion is run on its own and never through: words (what the character does, plain text, up to 600 characters) or a video (a path in the workspace's video area), not both; seconds, loop (one seamless cycle) and inPlace (the cycle stays where it is) go with the words. Its run adds a clip to the rig's file and measures it on the character's body; look(stage="motion") shows eight frames of it.
Example: run_stage(character="Sukki", stage="flesh", settings={"fairness": 0.7}, through="rig")
Example: run_stage(character="Sukki", stage="motion", settings={"words": "walks forward and waves with the right hand", "seconds": 6})

## Tool: wait
Waits until the working step changes or the work ends, at most {{wait_seconds}} seconds (seconds may ask for less). Answers with what runs now and, when the run that was working ended, its state, numbers and checks.
Example: wait(character="Sukki")

## Tool: stop
Only when the user's own words ask for work to be stopped; otherwise it refuses and the work goes on. Stops one run (stage, and run when it is not the newest), or everything the character has waiting and working (no parameters). Runs waiting behind a stopped one in the same chain stop too.
Example: stop(character="Sukki", stage="sculpt")

## Tool: pick_run
Picks a finished run of a stage: the stages below read it from then on, and their runs made from another pick become out of date.
Example: pick_run(character="Sukki", stage="design", run=2)

## Tool: look
Shows a stage's picture: the design (view="body" for the body picture, the default; view="portrait" for the bald head; view="hair" for the hair picture, when the design made one), the views (the sheet of all ten, or view= one camera), the hair (its contact sheet once it has one, else the picture the hair model saw and drew), or a later stage's contact sheet, of the picked run unless run is given. A model that cannot see pictures gets what the picture is, not the picture.
Example: look(character="Sukki", stage="skin")

## Tool: runs
Every run of a stage, newest first: number, state, who started it, settings, numbers, checks and error. Use it to compare runs before picking one.
Example: runs(character="Sukki", stage="skeleton")

## Tool: delete_run
Deletes one run of a stage and its files, only when the user asks. A working run is stopped first, and the picked run another stage's pick was made from is refused (pick or delete that one first). Later runs are numbered one lower afterwards.
Example: delete_run(character="Sukki", stage="views", run=1)

## Pending
You made or started work on {{character}} in this request and it is not finished: {{work}}. Do not end your turn. Call wait(character="{{character}}"), look at what the stage that just ended made and say in a sentence or two what it made and its numbers, and go on stage after stage until the rig is done and every motion in the work is made. If the user stopped the work, say so instead.
