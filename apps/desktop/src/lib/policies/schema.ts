import * as v from 'valibot'
import type { SettingsDocument } from '../settings-engine/types'

const positive = v.pipe(v.number(), v.finite(), v.minValue(Number.MIN_VALUE))
const count = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(Number.MAX_SAFE_INTEGER))
const nonnegative = v.pipe(v.number(), v.finite(), v.minValue(0))
const range = v.pipe(v.strictObject({ min: nonnegative, max: positive }), v.check((value) => value.min <= value.max, 'The minimum cannot exceed the maximum.'))
const integerRange = v.pipe(v.strictObject({ min: count, max: count }), v.check((value) => value.min <= value.max, 'The minimum cannot exceed the maximum.'))

export const policiesSchema = v.strictObject({
  validation: v.strictObject({
    nameChars: count, labelChars: count, descriptionChars: count,
    longTextChars: count, promptChars: count, instructionChars: count, summaryChars: count, errorChars: count,
    modelChars: count, identifierChars: count, pathChars: count, queryChars: count, tagChars: count, tagCount: count,
    settingsTextChars: count, activityLabelChars: count, toolSummaryChars: count, imageSummaryPromptChars: count, researchBackgroundChars: count, providerParallel: integerRange, tabLimit: integerRange,
    loraStrength: v.pipe(v.strictObject({ min: nonnegative, max: positive, step: positive, default: nonnegative }), v.check((value) => value.min <= value.default && value.default <= value.max, 'The default strength must be inside its range.')),
    clipSkip: integerRange,
  }),
  agents: v.pipe(v.strictObject({
    attachments: count, activityEntries: count, activityKindChars: count, contextWindowFallback: count,
    charactersPerToken: positive, conversationMinTokens: count,
    conversationContextFraction: v.pipe(positive, v.maxValue(1)), contextWarningFraction: v.pipe(positive, v.maxValue(1)), recentMessages: count,
    responseChars: count, reasoningBufferChars: count, reasoningSavedChars: count, recentImages: count, recentImagePromptChars: count,
    searchDefault: count, searchMax: count, attachmentPromptExcerpt: count, turnAttempts: count, runtimeIdleMs: count,
    /** A turn with no progress (model output or tool result) for this long is stopped; one that keeps working runs until it ends or is stopped. */
    turnIdleMs: count,
    /**
     * How hard an agent's own steps think (the request's reasoning level for a reasoning model); null leaves the model's
     * default, which for a local model can mean minutes of thinking on one step.
     */
    turnReasoning: v.nullable(v.picklist(['low', 'medium', 'high'])),
    /**
     * The most tokens one model request of a turn may think, for a provider whose Conductor plugin takes a cap;
     * null leaves it to the model.
     */
    turnThinkingTokens: v.nullable(count),
    toolResultExcerptChars: count,
    /** Token estimate charged per attached picture, for a turn's context budgeting. */
    imageTokens: count,
    /** A turn's detailed log (turn dialog): entries kept, and characters kept of each text in it (tool input/output, model text, steering). */
    traceEntries: count, traceChars: count,
    /**
     * Characters of detailed logs one conversation keeps saved: when a finished turn's log would pass it, the oldest
     * turns' logs give up their thinking and long texts first, then the log itself (their actions and replies stay).
     */
    traceSavedChars: count,
    /** Pictures the user uploads into an image session: longest edge in pixels and file size in bytes. */
    imageUpload: v.strictObject({ maxEdge: count, maxBytes: count }),
    /** Pictures handed to a model (attachments, look/view tools, the rater, the picture judge): longest edge in pixels; a larger one is shrunk to it, as a JPEG of `jpegQuality` (src/server/agents/model-picture.ts). */
    modelPictures: v.strictObject({ maxEdge: count, jpegQuality: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)) }),
    /**
     * The live window: after the first model request of a turn, old assistant thinking is dropped (only the newest
     * kept), tool results from before the last `fullResults` tool-calling exchanges collapse to their `brief` (or
     * their first `briefChars` characters), and exchanges older than the last `keepExchanges` leave the request (the
     * State carries what they did), so a long loop's requests stay small; `nudges` bounds how many times in a row a
     * State refresh's `pending` note keeps the loop going after the model answers with no tool call.
     */
    window: v.pipe(v.strictObject({ fullResults: count, briefChars: count, nudges: count, keepExchanges: count }), v.check((value) => value.fullResults <= value.keepExchanges, 'The live window must keep at least the exchanges it shows in full.')),
  }), v.check((value) => value.searchDefault <= value.searchMax && value.reasoningSavedChars <= value.reasoningBufferChars, 'Agent defaults must fit their configured limits.')),
  history: v.strictObject({ messages: count, imageRunsRecentMs: count }),
  session: v.strictObject({ tabGraceMs: count }),
  images: v.strictObject({
    dimensions: v.pipe(v.strictObject({ min: count, max: count, multiple: count }), v.check((value) => value.min <= value.max && value.min % value.multiple === 0 && value.max % value.multiple === 0, 'Image bounds must be valid multiples of the configured size step.')),
    steps: integerRange,
    /** The second pass of engines that have one (src/lib/image-inference/refine.ts): the scale and the redraw strength a choice may set. */
    refine: v.strictObject({
      scale: v.pipe(range, v.check((value) => value.min > 1, 'A second pass enlarges: its minimum scale is above 1.')),
      strength: v.pipe(range, v.check((value) => value.max <= 1, 'A redraw strength is at most 1.')),
    }),
    /** The face pass of engines that have one (src/lib/image-inference/face.ts): the bounds a choice may set (redraw strength and detector confidence are at most 1; the size is a side in pixels, the padding a multiple of the face's width). */
    face: v.strictObject({
      strength: v.pipe(range, v.check((value) => value.max <= 1, 'A redraw strength is at most 1.')),
      size: range,
      padding: v.pipe(range, v.check((value) => value.min >= 1, 'A crop is at least as wide as the face: its minimum padding is 1.')),
      threshold: v.pipe(range, v.check((value) => value.max <= 1, 'A detector confidence is at most 1.')),
      feather: range,
    }),
    /** The detail pass of engines that have one (src/lib/image-inference/detail.ts): the redraw strength and ControlNet weight a run may ask for; absent: detail.ts's own bounds. */
    detail: v.optional(v.strictObject({
      strength: v.pipe(range, v.check((value) => value.max <= 1, 'A redraw strength is at most 1.')),
      controlStrength: range,
    })),
    pageDefault: count, pageMax: count, promptExcerptChars: count, lineageMax: count,
    allowedDeviceTypes: v.pipe(v.array(v.pipe(v.string(), v.minLength(1))), v.minLength(1)), stageLabels: v.record(v.string(), v.string()),
    /**
     * Stacks of more LoRAs than `experimental` are allowed (no cap) but experimental: the agent and /config warn; a model's companion LoRA is one its own example images used
     * in at least `companionShare` of them (of at least `companionExamples` read): the image agent keeps it first in the stack.
     */
    loras: v.strictObject({ experimental: count, companionShare: v.pipe(positive, v.maxValue(1)), companionExamples: count }),
    /** The most installed models and LoRAs one `models` listing shows per engine (a query narrows it; the rest is counted). */
    listModels: count,
    /**
     * The image agent's model scout: results per store search, the largest download it may start (bytes), how long a
     * download may make no progress before it gives up waiting; models per survey and how long any of its model-library
     * calls may wait, queued behind Weightroom's request gate; the example themes a surveyed page keeps and the characters
     * of its description (and of each note a notes search or a page shows); results per catalog search and the characters
     * of each one's description (and of each note a survey shows); notes per notes search.
     */
    scout: v.strictObject({
      searchLimit: count, downloadBytes: count, stallMs: count, surveyMax: count, researchMs: count, exampleTerms: count, descriptionChars: count,
      catalogLimit: count, aboutChars: count, notesLimit: count,
    }),
    /**
     * The image rater (rate, loop scoring, learn): characters per verdict text, the goal's length, and how hard it thinks.
     */
    judge: v.strictObject({ textChars: count, goalChars: count, reasoning: v.picklist(['low', 'medium', 'high']) }),
    /**
     * The image agent's learning (learn tasks and learning loops) and session knowledge: the total effective LoRA
     * strength applied knowledge is scaled to; how hard attribution and alignment think; the smallest score gain that
     * counts as better (`improvement`); after how many rated images without beating the best on one setup the agent is
     * told the scores stalled and shown models to switch to (`plateau`), and how many it is shown (`candidates`).
     */
    /** `phrases`, `causes`: the most prompt phrases (use, avoid) and causes one knowledge entry keeps, newest first. */
    knowledge: v.strictObject({ strengthBudget: positive, reasoning: v.picklist(['low', 'medium', 'high']), improvement: positive, plateau: count, candidates: count, phrases: count, causes: count }),
    /**
     * The image agent's LoRA search (try_loras): how many installed LoRAs it tries alone, the seeds every combination is
     * made with, the strength a LoRA is first tried at and the others it sweeps for the best ones, how many of the best go
     * on to strength sweeps and pairs, a merged pair's strength (times its members' best strength), and the shares a
     * leading pair is tried at.
     */
    loraSearch: v.strictObject({
      candidates: count, seeds: count, strength: positive, sweep: v.pipe(v.array(positive), v.minLength(1)), finalists: count, pairStrength: positive,
      shares: v.pipe(v.array(v.pipe(v.number(), v.minValue(0.05), v.maxValue(0.95))), v.minLength(1)),
    }),
  }),
  storage: v.strictObject({ sessionBytes: count, indexBytes: count, metadataBytes: count, scratchImageBytes: count, tabsBytes: count, workspaceDefinitionBytes: count }),
  models: v.strictObject({ listLimit: count, contextCacheMs: count,
    /**
     * Model pages for agents (src/server/image-inference/model-docs.ts): how long one is cached; how many of its example
     * prompts the engine guide shows for each model and LoRA in use (the guide goes with every request); how many a full
     * read lists (the `models` tool's detail, the scout's read_store_page). The page's text is never cut.
     */
    docsCacheMs: count, supportRecheckMs: count, guideExamples: count, pageExamples: count }),
  requests: v.strictObject({
    aiProxyMs: count, conductorSyncMs: count, modelListingMs: count, proxyAgentMs: count, weightroomMs: count, providerRefreshMs: count, providerRefreshEarlyMs: count,
    agentContextCacheMs: count,
  }),
  polling: v.strictObject({ agentIdleMs: count, elapsedMs: count }),
  /**
   * Image Edit: what an import may be (`import`: longest side and bytes of the PNG the browser makes, the thumbnail edge it
   * makes alongside, how many uploads at once), how many runs a workspace's queue keeps going at once, how many stacks a
   * board and versions a stack may hold, how many stacks one request may touch and shots one edit may make, enhancement
   * defaults (`strength` of the redraw after the model upscale, its `steps`, the largest picture in megapixels that is
   * redrawn at all — above it the model upscale alone —, the largest side), how long the agent's `wait` may wait, and how
   * many stacks the agent's State lists.
   */
  edit: v.strictObject({
    import: v.strictObject({ maxEdge: count, maxBytes: count, thumbEdge: count, concurrency: count }),
    concurrency: count,
    stacksMax: count,
    versionsMax: count,
    batchMax: count,
    shotsMax: count,
    enhance: v.strictObject({ strength: v.pipe(nonnegative, v.maxValue(1)), steps: count, refineMegapixels: positive, maxEdge: count }),
    waitMs: count,
    stateStacks: count,
  }),
  /**
   * Model Studio · LoRA Forge: the most LoRAs on a rack; the explore search (trial `budget`, `finalists` carried into the
   * strength sweep `strengths`; a mining run's `poolMax` LoRAs and `budgetMax` trials, and its forging: the push `coverage` shares to
   * try in order, the score `tolerance` the preview may fall short of the best render, the most `componentsMax` taken); dissect (features one render names, the SAM 3 mask `threshold`); tracing (step buckets
   * kept, the spatial grid side, the components ranked per feature, the largest trace file in bytes); hunts (renders
   * from `rendersMin` to `rendersMax`, held-out prompts for the causal check, permutations for p-values, the smallest
   * correlation a component needs); forging (the largest rank a forged LoRA may have, preview prompts per draft); how
   * many sessions a workspace and renders a session may hold, and how many runs a workspace's queue keeps going at once.
   */
  studio: v.strictObject({
    rackMax: count,
    explore: v.strictObject({
      budget: count, finalists: count, strengths: v.pipe(v.array(positive), v.minLength(1)), poolMax: count, budgetMax: count,
      mine: v.strictObject({ coverage: v.pipe(v.array(v.pipe(positive, v.maxValue(1))), v.minLength(1)), tolerance: v.pipe(v.number(), v.minValue(0)), componentsMax: count }),
    }),
    dissect: v.strictObject({ featuresMax: count, threshold: v.pipe(positive, v.maxValue(1)) }),
    trace: v.strictObject({ stepBuckets: count, grid: count, componentsTop: count, bytesMax: count }),
    hunt: v.strictObject({ rendersMin: count, rendersMax: count, heldOut: count, permutations: count, minCorrelation: v.pipe(positive, v.maxValue(1)) }),
    forge: v.strictObject({ rankMax: count, previewPrompts: count }),
    /**
     * Merge Exp: the ComfyUI worker the merge engine (RAM cache) lives on (`worker`), and the most a workspace keeps:
     * experiments, candidates per experiment, sources and LoRAs per recipe, candidates in one sweep, test prompts, renders
     * per experiment, the prompts a new experiment starts with (`testPrompts`) and the highest rank a LoRA bake or
     * extraction may use (`loraRankMax`). The lab: cells in one XY plot (`plotCellsMax`), candidates in one optimizer run
     * (`optimizeBudgetMax`), analyses per experiment (`analysesMax`; plots and optimizer runs share the cap), presets kept
     * (`presetsMax`), the share of each tensor an analysis reads unless asked otherwise (`analysisSample`, 0–1) and operations in
     * one recipe graph (`graphNodesMax`).
     */
    merge: v.strictObject({
      worker: v.picklist(['comfyui', 'comfyui-video']),
      experimentsMax: count, candidatesMax: count, sourcesMax: count, lorasMax: count, sweepMax: count,
      promptsMax: count, rendersMax: count, testPrompts: count, loraRankMax: count,
      plotCellsMax: count, optimizeBudgetMax: count, analysesMax: count, presetsMax: count, graphNodesMax: count,
      analysisSample: v.pipe(positive, v.maxValue(1)),
    }),
    sessionsMax: count,
    rendersMax: count,
    concurrency: count,
  }),
  /**
   * Bit, the avatar every plugin can plug in (src/components/bit/): how long a state change is held back for it to act out
   * (`holdMs`), how many actions may queue before the rest show at once (`queueMax`).
   */
  bit: v.strictObject({ holdMs: count, queueMax: count }),
  /** Characters: how long Bit's `wait` tool call may hold while a character's work runs (`waitMs`). */
  characters: v.strictObject({ waitMs: v.pipe(count, v.minValue(1000)) }),
  /** Sound › Make: bounds for TTS takes, multi-speaker dialogues, text/instruction lengths, uploads and library caps. */
  sound: v.optional(v.strictObject({
    maxTakes: v.pipe(count, v.maxValue(8)),
    maxDialogueLines: v.pipe(count, v.maxValue(64)),
    uploadMaxBytes: v.pipe(count, v.minValue(1024)),
    maxTextChars: v.pipe(count, v.minValue(100)),
    maxInstructChars: v.pipe(count, v.minValue(100)),
    sessionsMax: count,
    clipsMax: count,
    voicesMax: count,
  })),
  /**
   * Video › Scratch: Takes queued by one Render (`variationsMax`), pictures made by one Make picture (`picturesMax`), how long
   * a wait tool call may hold (`waitMs`), how long a finished run stays in the live list (`keepFinishedMs`), the most one
   * upload may weigh by kind (`mediaBytes`), and when a running take with no news turns amber (`heartbeat.warnMs`) and red
   * (`stallMs`). The Writer's script holds at most `script.rowsMax` rows, is written `script.batch` rows a `write_rows` call after
   * its plan, and a plan or a batch goes back to the Writer at most `script.tries` times while its checks find problems (then it
   * is kept with them). The judge's pass mark is `judge.passScore` (0-10).
   */
  video: v.strictObject({
    scratch: v.strictObject({
      variationsMax: count, picturesMax: count, waitMs: count, keepFinishedMs: count,
      mediaBytes: v.strictObject({ picture: count, video: count, audio: count }),
      heartbeat: v.strictObject({ warnMs: count, stallMs: count }),
      script: v.strictObject({ rowsMax: v.pipe(count, v.minValue(1), v.maxValue(200)), batch: v.pipe(count, v.minValue(1), v.maxValue(40)), tries: v.pipe(count, v.maxValue(10)) }),
    }),
    /**
     * Video › Scripts: `uploadBytes` is the most one upload may weigh by kind; `analysis` what a finished clip gets (a contact sheet
     * picture every `sheetEverySeconds`, `scrubFrames` frames for the hover scrub, and whether the picture judge reads its first,
     * middle and last frames).
     */
    scripts: v.strictObject({
      uploadBytes: v.strictObject({ picture: count, video: count, audio: count }),
      analysis: v.strictObject({
        sheetEverySeconds: v.pipe(v.number(), v.finite(), v.minValue(0.5), v.maxValue(60)),
        scrubFrames: v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(60)),
        judge: v.boolean(),
      }),
    }),
    judge: v.strictObject({ passScore: v.pipe(nonnegative, v.maxValue(10)) }),
  }),
  /**
   * Image › Import (the import queue): how many pictures it works on at once (`concurrency`), the
   * longest edge in pixels (`maxEdge`) and the most bytes (`maxBytes`) of a file it accepts, and how long the picture judge
   * may take on one picture (`judgeTimeoutMs`).
   */
  import: v.strictObject({
    concurrency: v.pipe(count, v.minValue(1), v.maxValue(8)),
    maxEdge: v.pipe(count, v.minValue(256)),
    maxBytes: v.pipe(count, v.minValue(1000)),
    judgeTimeoutMs: v.pipe(count, v.minValue(1000), v.maxValue(1800000)),
  }),
  /**
   * The picture judge (src/server/judging/picture.ts): how hard its model thinks (`reasoning`) and the most tokens it may
   * think before answering (`thinkingTokens`, where the provider declares a cap).
   */
  judge: v.strictObject({ reasoning: v.picklist(['low', 'medium', 'high']), thinkingTokens: v.pipe(count, v.minValue(1)) }),
  /**
   * Vision (the service that finds objects, people and body points in every picture, src/server/vision/): how long one
   * analysis may take (`analyzeTimeoutMs`), how long a picture waits for a starting service before it is kept as
   * unavailable (`readyWaitMs`), when a `pending` record counts as stale and is read as failed (`pendingStaleMs`), how often
   * the boot gate polls the service while it converts and warms up (`bootPollMs`), and how many analyses the app runs at
   * once (`concurrency`).
   */
  vision: v.strictObject({
    analyzeTimeoutMs: v.pipe(count, v.minValue(1000), v.maxValue(600000)),
    readyWaitMs: v.pipe(count, v.minValue(1000), v.maxValue(300000)),
    pendingStaleMs: v.pipe(count, v.minValue(10000), v.maxValue(3600000)),
    bootPollMs: v.pipe(count, v.minValue(200), v.maxValue(30000)),
    concurrency: v.pipe(count, v.maxValue(8)),
  }),
  ui: v.strictObject({
    tabsAutosaveMs: count, layoutAutosaveMs: count, workspaceChangeMs: count, clipboardFeedbackMs: count,
    queue: v.strictObject({ finishedRequests: count, finishedImages: count, badgeMax: count }), scroll: v.strictObject({ conversationFollowPx: count, reasoningFollowPx: count }),
    /** A running agent turn with no visible change for this long shows what it is waiting on and that it may be stuck. */
    stallNoticeMs: count,
    zoom: v.pipe(v.strictObject({ min: positive, max: positive, fitStep: positive, dragThreshold: positive, clickScale: positive, wheelBase: positive, stops: v.pipe(v.array(v.strictObject({ below: v.nullable(positive), step: positive })), v.minLength(1)) }), v.check((value) => value.min <= 1 && value.max >= 1 && value.wheelBase > 1 && value.stops.at(-1)?.below === null && value.stops.every((stop, index) => index === value.stops.length - 1 || (stop.below !== null && (index === 0 || (value.stops[index - 1].below !== null && stop.below > value.stops[index - 1].below!)))), 'Zoom bounds, wheel base and ordered stops must be valid.')),
    floating: v.strictObject({ width: count, height: count, minWidth: count, minHeight: count, headerVisible: count, headerHeight: count, cascadeOffset: count, maximizedInset: count, viewportWidth: count, viewportHeight: count }),
    windows: v.record(v.string(), v.strictObject({ width: count, height: count, minWidth: count, minHeight: count })),
    /**
     * Image galleries (image-edit/make image-grid.tsx): square tiles `sizes[].edge` px wide, `overscanRows` rows kept
     * mounted above and below the view, a page of images forgotten `pageCacheMs` after it leaves the view. Thumbnails
     * come at the smallest of `thumbnails.edges` that covers a tile at the screen's pixel ratio, as JPEG `quality`, and
     * the server keeps at most `cacheBytes` of them in memory.
     */
    gallery: v.strictObject({
      defaultSize: v.string(), sizes: v.pipe(v.array(v.strictObject({ label: v.string(), edge: count })), v.minLength(1)), overscanRows: count, pageCacheMs: count,
      thumbnails: v.strictObject({ edges: v.pipe(v.array(count), v.minLength(1)), quality: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)), cacheBytes: count }),
    }),
    flight: v.strictObject({ durationMs: count, targetTimeoutMs: count, arrivalMs: count, chipMs: count }),
    dock: v.strictObject({ sideMin: count, bottomMin: count }),
    // `entries` only on a document saved before app/policies 58, which removes it; nothing reads it
    remembered: v.strictObject({ keyChars: count, valueChars: count, entries: v.optional(count) }),
    viewPanels: v.strictObject({ count, idChars: count }), tree: v.strictObject({ indent: range, gap: range, control: range }), fontFamilyChars: count, typography: range,
  }),
})

export type AppPolicies = v.InferOutput<typeof policiesSchema>

export function parsePolicies(value: unknown): AppPolicies {
  const policies = v.parse(policiesSchema, value)
  for (const id of ['image', 'metadata', 'queue']) if (!Object.hasOwn(policies.ui.windows, id)) throw new Error(`Window policy is missing: ${id}.`)
  if (!policies.ui.gallery.sizes.some((size) => size.label === policies.ui.gallery.defaultSize)) throw new Error('The default gallery size must be configured.')
  if (new Set(policies.ui.gallery.sizes.map((size) => size.label)).size !== policies.ui.gallery.sizes.length) throw new Error('Gallery size labels must be unique.')
  if (policies.ui.gallery.thumbnails.edges.some((edge, index, edges) => index > 0 && edge <= edges[index - 1])) throw new Error('Gallery thumbnail edges must grow.')
  return policies
}

/** Validation reads the candidate tree, never recursively reads the live settings engine. */
export function policiesFromDocuments(documents: readonly SettingsDocument[]): AppPolicies {
  const document = documents.find((item) => item.id === 'app/policies')
  if (!document) throw new Error('Required settings document is missing: app/policies.')
  return parsePolicies(document.value)
}
