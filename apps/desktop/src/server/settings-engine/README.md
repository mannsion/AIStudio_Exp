# Settings engine

The one runtime settings authority (`src/server/settings-engine/`, shared rules in `src/lib/settings-engine/`). It stores
documents in the storage service's global store and in each workspace's folder; there is no vault.

## One settings source and one runtime engine

Shipped seed settings live only in `apps/desktop/defaultSettings/`:

```text
defaultSettings/
  app/
    catalog.json         providers, agent profiles/toolsets, image engines
    conductor.json       model proxy, agent and queue policy
    plugins.json         installed plugins' enabled choices
    policies.json        validation, limits, timing and UI/runtime policies
    services.json        runtime backend, service connections, library home, model provenance, devices
    settings.json        providers, agent models/tools, ComfyUI, default tabs
    startup.json         infrastructure roles and requirements
    ui.json              theme and layout preferences
  workspace/
    settings.json        content, tree, typography and image inference
    creation.json        new session defaults and instruction-edit fallback
  agents/
    session.md
    profiles/*.md
    toolsets/*.md
    engines/*.md
    engines/<engine>/*.md
```

The app imports this tree into the global store (`<storage root>/global/`, apps/desktop/src/server/storage). Production readers use the settings engine, not the seed files. `AISTUDIO_DEFAULT_SETTINGS_DIR` can select a seed directory for packaged deployments or isolated fixtures. Infrastructure boot configuration and model/workflow manifests remain service-owned; they are not editable app preferences.

| Data | Owner | Workspace override | Settings export |
|---|---|---|---|
| `app/**` settings | Global store | No | Yes |
| `workspace/**`, `agents/**` defaults | Global store | Yes, in each workspace | Complete effective values |
| API keys and OAuth credentials | Global `private/secrets.json` (plain, mode 0600) | Never | Never |
| Last workspace and remembered UI state | Global `state/**` | Not settings | Never |
| Images, sessions and conversations | The workspace's folders | Not defaults | Never |

Runtime documents are stored at `settings/<relative path>`. Reconciliation baselines, conflicts and propagation state are separate records under `settings-meta/`. The global store is not restricted to these directories; future global features can use their own concern paths without changing the settings engine.

No active `aistudio.settings.json`, `aistudio.secrets.json`, `aistudio.ui.json`, `aistudio.workspaces.json` or browser-local settings store is used. New asset defaults affect creation only; changing defaults never rewrites existing heroes, sessions, recorded runs or assets.

## Deterministic versions and upgrades

Every JSON settings file has this envelope:

```json
{
  "$schema": "aistudio.settings/v1",
  "id": "app/ui",
  "version": 1,
  "value": { "theme": "dark" }
}
```

Every Markdown settings file starts with one machine-readable line, followed by its ordinary Markdown body:

```markdown
<!-- aistudio-settings: {"format":1,"id":"agents/session","version":1} -->
### Agent session (example)
```

The id must match the relative path without its extension. Versions are positive integers. JSON object keys and Markdown line endings are normalized deterministically; content hashes detect changes that reuse the same version. Template placeholders remain source text in storage and exports.

At app initialization, and again whenever the global settings are listed (Settings › Global), the engine compares each shipped document with its previous baseline and the current saved value. It uses the same comparison between global defaults and workspace overrides:

- New documents and non-conflicting fields upgrade automatically.
- JSON merges by field; arrays are atomic values. Markdown merges by named section and preserves template syntax and inherited missing sections.
- When a saved customization and an incoming default change the same value differently, the customization is retained and a conflict is recorded.
- Same-version disk edits, version downgrades and removed source documents require an explicit decision. Removed documents are retained until their retirement is accepted.
- **Keep current values**, **Use incoming defaults**, or the explicit restore actions resolve the decision. Accepting incoming conflicts changes only those conflicting values, preserving unrelated customizations.
- Invalid headers, unsupported scopes, invalid module values and broken agent/preset relationships are rejected before storage changes.
- An upgrade never leaves a document its new contract rejects. A kept customization of a section or field the new default removed is dropped first; if the document still fails, the shipped version replaces it and the replaced source stays in a source-version conflict for review. One stale customization never blocks settings from loading.

Interactive source saves carry the baseline opened by the editor. A stale editor cannot overwrite another editor's change or a newer inherited version. Programmatic mutations use serialized read-modify-write operations.

## Restore, promote and apply defaults

**App Settings › Global settings** contains global-only configuration and the global defaults available to workspaces: agent content and workspace defaults first, the application's `app/*` documents under a collapsed **Advanced** that opens them read-only until the user chooses to edit. Agent document section contracts are code, not settings (`app/catalog` v5 dropped `agentDocuments`/`presetDocument`). Dedicated provider controls keep keys and account sign-in out of the generic document editor. **Settings › Workspace settings** contains only workspace-configurable documents.

- **Restore shipped defaults** imports the current `defaultSettings` files from disk. It can restore one global document or the complete settings tree. This is the explicit way to accept a deliberate local seed edit even without a version increment. Credentials, runtime state and other global data are preserved.
- Recovery does not require damaged current settings to load. If initialization fails, the startup screen offers **Restore shipped defaults** with confirmation. A complete restore validates the disk tree first, then atomically replaces only `settings/` and `settings-meta/`; private credentials and runtime state remain untouched. A targeted document reset preserves other customizations and succeeds only when every remaining document and the resulting complete set validate. Invalid shipped sources must be repaired before restoration can succeed.
- **Restore global defaults** removes a workspace override, or all of that workspace's overrides. It never changes workspace content.
- **Promote to global** copies selected effective workspace settings into the global defaults. Global-only settings and credentials cannot be promoted.
- **Apply defaults to all workspaces** records a durable per-document reset generation. The open workspace updates immediately; other workspaces consume it the next time they open. A global-store epoch distinguishes a recreated global store from old propagation acknowledgments.

Changing a global default normally updates inheriting fields while preserving workspace customizations. Applying to all workspaces is the explicit action that replaces those overrides.

## Editor and export

The shared editor supports structured JSON controls, source-only, preview-only, stacked split and resizable side-by-side views. Markdown uses `react-markdown` with GFM, highlighted placeholders and preview-only sample values. HTML execution and remote image loading are disabled. The editor shows scope, version, inheritance, pending changes and upgrade conflicts, with a default comparison view.

**Export settings** downloads `aistudio-settings.zip` through a native HTTP attachment. Global export contains the complete global settings tree. Workspace export overlays the selected workspace's effective settings on that tree. Both include inherited documents and version headers, using exactly the paths accepted under `defaultSettings/`; extracting a ZIP as that directory requires no conversion or manual reconstruction. The archive has no export-only manifest or extra wrapper directory.

The ZIP is unencrypted and includes configured text and endpoints as written. API keys, OAuth tokens, engine metadata, remembered runtime values and workspace content are excluded. Unsaved drafts are excluded. Exports require usable storage; workspace exports also require the same open workspace throughout preparation.

## Storage and cache consistency

The settings engine is `apps/desktop/src/server/settings-engine/`, with shared contracts, parsing and merge rules in `src/lib/settings-engine/`. Consumers use that API with explicit global/workspace scope. Global-only paths cannot be written through workspace methods.

Parsed settings are cached in memory by physical store identity, incarnation and store revision. Each read checks the revision before accepting a cache hit, and returns cloned values. Writes, external edits (the global folder is watched), restore and propagation invalidate cached state. Recreating the global store changes its incarnation and triggers app initialization again. UI preferences use baseline-aware synchronization so a stale layout cannot overwrite a global editor change or restore.

Atomic batches (`FileStore.apply`) write every file to a temporary name, record a journal, rename them under the store's write lock, then bump the revision once and report one change; a journal left by a crash is replayed on the next open. A settings document and its baseline/conflict records commit together. Settings document/tree bounds come from `infrastructure/configuration/bootstrap/desktop.json` (128 settings documents / 8 MiB of source).

## Adding a settings module

Add a versioned source document under `app/` for global-only values or `workspace/` for inheritable values, register its value validator in `src/server/settings-engine/validate.ts`, and have its consumer use the engine API with the intended scope. Required bootstrap modules also belong in complete-set validation. The generic editor and export discover registered documents from the source tree; features must not add parallel disk settings, caches or inheritance implementations. Keep credentials in the private store and ephemeral navigation/runtime data under `state/`.

Increment a document's source version when shipping new defaults. The document version tracks the shipped contract; runtime mutations have store revisions and baselines. A new storage-envelope format requires an explicit format migration rather than reinterpreting an unknown header. Tests for a new module should cover inheritance, validation, conflicts, reset and the export-to-defaults round-trip.

Tests: `bun run test` from `apps/desktop` covers reconciliation, storage integration (temporary folders), export round-trips,
editor behaviour and app regressions. Never use a real workspace or the real global store to make a test pass.
