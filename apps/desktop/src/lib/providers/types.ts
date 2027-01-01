export type ProviderModel = {
  id: string
  label: string
  /** What the listing says about it (display name, context size, capabilities, llama-swap group/aliases), for pickers. */
  detail?: string
  contextWindow?: number
  maxOutput?: number
  /** Per-model concurrent request limit when reported by `/v1/models` metadata (e.g. llama-swap `concurrencyLimit` / `slots`). */
  maxParallel?: number
  vision?: boolean
  tools?: boolean
  reasoning?: boolean
  aliases?: string[]
  group?: string
}

/** The request shapes the app and the AI proxy speak (pi-ai API ids); 'anthropic-messages' is Anthropic's Messages API, 'google-generative-ai' is Google's own Gemini API. */
export type ProviderApi = 'openai-completions' | 'openai-responses' | 'openai-codex-responses' | 'anthropic-messages' | 'google-generative-ai'

/**
 * An account sign-in: a pi-ai OAuth flow run as a device-code login (works
 * headless: open the link anywhere, enter the code). Signed-in requests may go
 * to another endpoint in another API shape than API-key requests.
 */
export type ProviderSignIn = {
  flow: 'xai' | 'openai-codex'
  /** e.g. "Sign in with SuperGrok or X Premium" */
  label: string
  baseUrl?: string
  runtimeApi?: ProviderApi
  /** 'catalog': the endpoint has no model listing; use pi-ai's model catalog for the flow. */
  models?: 'listing' | 'catalog'
}

/** A sign-in in progress, as the settings page shows it. */
export type SignInLogin = {
  phase: 'starting' | 'waiting' | 'done' | 'failed' | 'cancelled'
  /** The code to enter at `verificationUri`. */
  userCode: string | null
  verificationUri: string | null
  /** When the code stops working. */
  expiresAt: number | null
  message: string | null
  error: string | null
  startedAt: number
}

export type SignInStatus = {
  signedIn: boolean
  /** The account's e-mail when the token says. */
  account: string | null
  /** When the current access token expires (it is renewed automatically). */
  expiresAt: number | null
  login: SignInLogin | null
}

/**
 * A decision provider: a model that answers typed questions about a state instead of writing text — TypeSafe's Jev and anything
 * that speaks its System One wire shape (`POST <baseUrl>/systemone`, a bearer key, `{ model, state, questions }` in and
 * `{ model, answers, usage }` out, every question answered in parallel against the same state) — or OpenAI's Decisions API
 * (`POST <baseUrl>/decisions`, GPT-6 Luna), which the app asks in the same vocabulary (`server/judges/decisions.ts` translates).
 *
 * It is deliberately not a `ProviderDefinition`: those are chat providers (`openai-completions` and friends), and a judge that
 * appeared in the app's model pickers would be offered as an agent's writer. Judges are asked through `server/judges`, batched one
 * call per scene or shot, and routed through Conductor like every other model call.
 *
 * `primitives` are the question types it answers: `choice` (one of a list, with a probability each), `score` (a rubric),
 * `noul` (the probability a statement is true, 0–1) and `box` (four edges as fractions of a picture's width and height).
 */
export type DecisionProviderDefinition = {
  id: string
  label: string
  /** short site/brand line shown under the label */
  description: string
  /** secret id in the secrets store holding the API key */
  secretId: string
  defaultBaseUrl: string
  /** the wire shape: TypeSafe's System One or OpenAI's Decisions API */
  runtimeApi: 'systemone' | 'openai-decisions'
  /** model ids assumed when the model list cannot be reached */
  fallbackModelIds: string[]
  /** what it will answer about: pictures only when it takes them */
  modalities: ('text' | 'image')[]
  primitives: ('choice' | 'score' | 'noul' | 'box')[]
  /** Whether an API key is required (default) or optional (a server you run). */
  apiKey?: 'required' | 'optional'
  /** Whether the user may point it at their own server (a self-hosted open-weight model speaking the same shape). */
  customBaseUrl?: boolean
  concurrency: { parallel: boolean; maxParallel: number; locked?: string }
}

/** The request shape a sound provider speaks; only ElevenLabs' REST API is implemented (`xi-api-key` auth, `GET /v1/models`, text-to-speech, dialogue, voice design, sound effects, music). */
export type SoundApi = 'elevenlabs'

/**
 * A sound provider: voices (design, cloning, directed speech, multi-speaker dialogue), sound effects and music. Deliberately not a
 * `ProviderDefinition` (those are chat providers and would be offered as an agent's writer) and not a judge. Asked through
 * Conductor like every model call.
 */
export type SoundProviderDefinition = {
  id: string
  label: string
  description: string
  /** secret id in the secrets store holding the API key: `sound.<id>.apiKey` */
  secretId: string
  defaultBaseUrl: string
  runtimeApi: SoundApi
  /** model ids assumed when the model list cannot be reached (the first is the default speech model) */
  fallbackModelIds: string[]
  capabilities: ('speech' | 'dialogue' | 'voice-design' | 'sound-effects' | 'music')[]
  apiKey?: 'required' | 'optional'
  customBaseUrl?: boolean
  concurrency: { parallel: boolean; maxParallel: number; locked?: string }
}

export type ProviderDefinition = {
  id: string
  label: string
  /** short site/brand line shown under the label */
  description: string
  /** secret id in the secrets store holding the API key */
  secretId: string
  defaultBaseUrl: string
  /** model ids assumed when the model list can't be reached */
  fallbackModelIds: string[]
  /** Native OpenAI agents use Responses for model families without chat tool calling. */
  runtimeApi: ProviderApi
  /** Models whose supported adapter should enable reasoning (used for a model pi-ai's catalog does not know). */
  reasoningModelPattern?: string
  /** The speeds (service tiers) its API takes beside the standard one: OpenAI's flex and priority. */
  serviceTiers?: import('../agents/tuning').AgentSpeed[]
  /** Sign in with the provider account instead of an API key (Settings › AI Providers chooses which). */
  signIn?: ProviderSignIn
  /** A pi-ai built-in catalog name (`src/server/providers/models.ts`): the image-input fallback when a model listing stays silent. */
  modelCatalog?: string
  /** Whether an API key is required (default) or optional (a server that may run without one; a saved key is always sent). */
  apiKey?: 'required' | 'optional'
  /**
   * How many requests the provider serves at once; the AI proxy
   * (infrastructure/conductor) enforces it per provider lane. `locked` means the
   * server itself cannot do more (or manages concurrency per model when `mode: 'model'`),
   * so no global concurrency slider applies.
   */
  concurrency: { parallel: boolean; maxParallel: number; locked?: string; mode?: 'provider' | 'model' }
}
