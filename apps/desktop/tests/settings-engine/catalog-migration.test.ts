import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { decodeSettingsDocument, encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'
import { parseCatalog } from '../../src/lib/catalog/schema.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('a real v5 catalog document upgrades to v6 with each provider\'s modelCatalog added, preserving a saved customization', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-catalog-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  const catalog = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  const v5Value = structuredClone(catalog.value) as { providers: Record<string, unknown>[] }
  for (const provider of v5Value.providers) delete provider.modelCatalog
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalog, version: 5, value: v5Value })
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    // A real saved v5 vault: the user edited something unrelated inside the (atomic) providers array through the engine.
    const before = (await engine.list('global')).find((document) => document.id === 'app/catalog')!
    const saved = structuredClone(before.value) as { providers: Record<string, unknown>[] }
    saved.providers.find((provider) => provider.id === 'openai')!.description = 'platform.openai.com (customized)'
    await engine.save('global', 'app/catalog', encodeSettingsDocument({ ...before, value: saved }))
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const migrated = (await engine.list('global')).find((document) => document.id === 'app/catalog')!
    const value = migrated.value as { providers: { id: string; modelCatalog?: string; description: string; label?: string; apiKey?: string }[] }
    const byId = (id: string) => value.providers.find((provider) => provider.id === id)!
    assert(byId('openai').modelCatalog === 'openai')
    assert(byId('xai').modelCatalog === 'xai')
    assert(byId('openrouter').modelCatalog === 'openrouter')
    assert(byId('deepseek').modelCatalog === 'deepseek')
    assert(byId('cerebras').modelCatalog === 'cerebras')
    assert(byId('meta').modelCatalog === 'meta')
    assert(byId('llm-gate').defaultBaseUrl === 'https://llm.mannsion.me/v1')
    assert(byId('venice').modelCatalog === undefined, 'Venice has no catalog fallback: its listing reports image input.')
    assert(byId('openai').description === 'platform.openai.com (customized)', 'the user\'s own saved edit inside the atomic providers array survives the migration')
    // The document validates as a catalog once migrated.
    parseCatalog(value)
    await engine.synchronizeGlobal()
    assert((await engine.list('global')).find((document) => document.id === 'app/catalog')!.source === migrated.source, 'migration is idempotent')
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('a real v10 catalog document upgrades to v11: imageEngines becomes engines (roles)', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-catalog-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  const catalog = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  const v10Value = structuredClone(catalog.value) as { engines: unknown[]; imageEngines?: unknown[] }
  // Simulate the pre-engine-core shape: `imageEngines` (model/lora/vae), no `engines`.
  v10Value.imageEngines = [{
    id: 'sdxl', label: 'SDXL', target: 'comfyui/sdxl-illustrious',
    model: { kind: 'checkpoint', folder: 'checkpoints', label: 'Checkpoint', required: true },
    lora: { kind: 'lora', folder: 'loras' },
    vae: { kind: 'vae', folder: 'vae', standardStage: 'sdxl' },
    clipSkip: { max: 12 }, preferredFamily: 'illustrious',
    workflows: { generate: 'sdxl-generate', edit: 'sdxl-edit' },
    editing: { mode: 'img2img', denoise: { min: 0.2, max: 0.85, default: 0.55 } }, guidance: true,
  }]
  delete v10Value.engines
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalog, version: 10, value: v10Value })
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const migrated = (await engine.list('global')).find((document) => document.id === 'app/catalog')!
    const value = migrated.value as { engines: { id: string; runtime: string; roles: { role: string }[] }[]; imageEngines?: unknown[] }
    assert(value.imageEngines === undefined, 'the retired key is gone')
    const sdxl = value.engines.find((entry) => entry.id === 'sdxl')!
    assert(sdxl.runtime === 'comfyui-image' && sdxl.roles.some((role) => role.role === 'model') && sdxl.roles.some((role) => role.role === 'lora') && sdxl.roles.some((role) => role.role === 'vae'))
    // app/catalog 12: saved shipped engines take the shipped roles.
    const shippedEngines = (catalog.value as { engines: { id: string; roles: unknown }[] }).engines
    for (const id of ['sdxl']) {
      assert(JSON.stringify(value.engines.find((entry) => entry.id === id)!.roles) === JSON.stringify(shippedEngines.find((entry) => entry.id === id)!.roles), `${id} takes the shipped roles`)
    }
    // The document validates as a catalog once migrated.
    parseCatalog(value)
    await engine.synchronizeGlobal()
    assert((await engine.list('global')).find((document) => document.id === 'app/catalog')!.source === migrated.source, 'migration is idempotent')
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('app/catalog 13: a tool an update adds to a shipped toolset reaches a saved catalog; tools the user turned off stay off', () => {
  const catalog = (version: number, tools: Record<string, boolean>) => ({ id: 'app/catalog', version, value: { engines: [], toolsets: [{ id: 'image-session', tools }, { id: 'custom', tools: { mine: true } }] } }) as never
  const result = migrateRuntimeSettings([catalog(12, { generate_image: true, promote_rule: false })], [catalog(13, { generate_image: true, promote_rule: true, pin: true })], [catalog(12, { generate_image: true, promote_rule: true })])
  const change = result.changes.find((item) => item.id === 'app/catalog') as { value: { toolsets: { id: string; tools: Record<string, boolean> }[] }; resolvedConflictPaths?: string[] } | undefined
  assert(change && JSON.stringify(change.value.toolsets[0].tools) === '{"generate_image":true,"promote_rule":false,"pin":true}', JSON.stringify(change))
  assert(JSON.stringify(change.value.toolsets[1].tools) === '{"mine":true}' && change.resolvedConflictPaths?.includes('/toolsets'))
  const again = migrateRuntimeSettings([catalog(13, { generate_image: true, promote_rule: false, pin: true })], [catalog(13, { generate_image: true, promote_rule: true, pin: true })], [catalog(13, { generate_image: true, promote_rule: true, pin: true })])
  assert(!again.changes.some((item) => item.id === 'app/catalog'), 'nothing to add, nothing changes')
})

test('an agent and toolset an update adds reach a catalog whose toolsets were kept through a conflict, and engines take the shipped workflows', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-catalog-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  const catalog = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  // The catalog before Image Edit and Model Studio: no edit or forge agent, no image-edit or lora-forge toolset, Qwen-Image without its enhance workflow.
  const before = structuredClone(catalog.value) as { agentProfiles: { id: string }[]; toolsets: { id: string; description: string }[]; engines: { id: string; workflows: Record<string, string> }[] }
  before.agentProfiles = before.agentProfiles.filter((profile) => profile.id !== 'image-edit' && profile.id !== 'lora-forge')
  before.toolsets = before.toolsets.filter((toolset) => toolset.id !== 'image-edit' && toolset.id !== 'lora-forge')
  delete before.engines.find((engine) => engine.id === 'qwen-image')!.workflows.enhance
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalog, version: catalog.version - 1, value: before })
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    // a saved vault whose (atomic) toolsets list differs from its baseline: the update's new toolsets list conflicts with it
    const saved = (await engine.list('global')).find((document) => document.id === 'app/catalog')!
    const value = structuredClone(saved.value) as typeof before
    value.toolsets.find((toolset) => toolset.id === 'image-session')!.description = 'My own words.'
    await engine.save('global', 'app/catalog', encodeSettingsDocument({ ...saved, value }))
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const migrated = (await engine.list('global')).find((document) => document.id === 'app/catalog')!
    const after = migrated.value as typeof before & { agentProfiles: { id: string; subjectImageSetup?: boolean }[] }
    assert(after.agentProfiles.some((profile) => profile.id === 'image-edit' && profile.subjectImageSetup), 'the new agent arrives')
    assert(after.toolsets.some((toolset) => toolset.id === 'image-edit'), 'and the toolset it requires, added to the kept list')
    assert(after.agentProfiles.some((profile) => profile.id === 'lora-forge' && profile.subjectImageSetup), 'the forge agent arrives too')
    assert(after.toolsets.some((toolset) => toolset.id === 'lora-forge'), 'with its toolset')
    assert(after.toolsets.find((toolset) => toolset.id === 'image-session')!.description === 'My own words.', 'the kept customization stays')
    assert(after.engines.find((engine) => engine.id === 'qwen-image')!.workflows.enhance === 'qwen-image-enhance', 'workflows are engine facts')
    parseCatalog(after)
    await engine.synchronizeGlobal()
    assert((await engine.list('global')).find((document) => document.id === 'app/catalog')!.source === migrated.source, 'migration is idempotent')
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('app/catalog 42: Scratch\'s pictures, judge and music toolsets retire from saved settings and the video-scratch toolset takes the string\'s tools', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-catalog-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  type Catalog = { agentProfiles: { id: string; required: string[]; optional: { id: string; on: boolean }[] }[]; toolsets: { id: string; description: string; tools: Record<string, boolean> }[] }
  const catalog = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  // the catalog of Scratch's page agent: the old flat tools, and the pictures, judge and music toolsets as optional ones
  const before = structuredClone(catalog.value) as Catalog
  const scratch = before.toolsets.find((toolset) => toolset.id === 'video-scratch')!
  scratch.tools = { read_scratch: true, set_clip: true, place: true, render: true, scout_models: true }
  const profile = before.agentProfiles.find((item) => item.id === 'video-scratch')!
  profile.optional.unshift({ id: 'video-pictures', on: true }, { id: 'video-judge', on: true }, { id: 'video-music', on: true })
  for (const [id, tools] of [['video-pictures', ['make_picture']], ['video-judge', ['judge_take']], ['video-music', ['make_music']]] as const) {
    before.toolsets.push({ id, label: id, description: id, subjects: ['video-session'], tools: Object.fromEntries(tools.map((tool) => [tool, true])) } as unknown as Catalog['toolsets'][number])
  }
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalog, version: 41, value: before })
  const doc = (id: string) => `<!-- aistudio-settings: {"version":1,"id":"agents/${id}","format":1} -->\n# Old\n\n## Instructions\nOld words.\n`
  for (const id of ['video-pictures', 'video-judge', 'video-music', 'video-scout']) legacy[`agents/toolsets/${id}.md`] = doc(`toolsets/${id}`)
  const settings = decodeSettingsDocument('app/settings.json', shipped['app/settings.json'])
  const oldSettings = structuredClone(settings.value) as { agents: Record<string, { provider: string; toolsets: Record<string, boolean> }> }
  oldSettings.agents['video-scratch']!.toolsets = { 'video-pictures': true, 'video-judge': false, 'video-music': true, research: true }
  legacy['app/settings.json'] = encodeSettingsDocument({ ...settings, version: 12, value: oldSettings })
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    const listed = async () => await engine.list('global')
    const saved = (id: string) => listed().then((all) => all.find((document) => document.id === id)!)
    // the user's own changes in each document, so each is migrated rather than replaced
    const savedCatalog = await saved('app/catalog')
    const catalogValue = structuredClone(savedCatalog.value) as Catalog
    catalogValue.toolsets.find((toolset) => toolset.id === 'image-session')!.description = 'My own words.'
    await engine.save('global', 'app/catalog', encodeSettingsDocument({ ...savedCatalog, value: catalogValue }))
    const savedSettings = await saved('app/settings')
    const settingsValue = structuredClone(savedSettings.value) as { agents: Record<string, { provider: string }> }
    settingsValue.agents['video-scratch']!.provider = 'xai'
    await engine.save('global', 'app/settings', encodeSettingsDocument({ ...savedSettings, value: settingsValue }))
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const after = (await saved('app/catalog')).value as Catalog
    assert(!after.toolsets.some((toolset) => ['video-pictures', 'video-judge', 'video-music'].includes(toolset.id)), 'the retired toolsets are gone')
    const profileAfter = after.agentProfiles.find((item) => item.id === 'video-scratch')!
    assert(profileAfter.required.join() === 'video-scratch' && profileAfter.optional.map((entry) => entry.id).join() === 'research', JSON.stringify(profileAfter))
    const tools = Object.keys(after.toolsets.find((toolset) => toolset.id === 'video-scratch')!.tools).sort().join()
    assert(tools === Object.keys((catalog.value as Catalog).toolsets.find((toolset) => toolset.id === 'video-scratch')!.tools).sort().join() && !tools.includes('set_clip'), tools)
    assert(after.toolsets.find((toolset) => toolset.id === 'image-session')!.description === 'My own words.', 'the kept customization stays')
    parseCatalog(after)
    const ids = new Set((await listed()).map((document) => document.id))
    for (const id of ['video-pictures', 'video-judge', 'video-music', 'video-scout']) assert(!ids.has(`agents/toolsets/${id}`), `${id} document retired`)
    const agent = ((await saved('app/settings')).value as { agents: Record<string, { provider: string; toolsets: Record<string, boolean> }> }).agents['video-scratch']!
    assert(agent.provider === 'xai' && Object.keys(agent.toolsets).join() === 'research', JSON.stringify(agent))
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('app/catalog 47 and app/policies 47: a saved SDXL engine gains its default second pass and face pass (the first shipped art upscaler becomes automatic), saved policies the bounds', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-catalog-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  const catalog = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  const policies = decodeSettingsDocument('app/policies.json', shipped['app/policies.json'])
  // before the second pass: SDXL declares none and the policies have no bounds for it
  const before = structuredClone(catalog.value) as { engines: { id: string; label: string; refine?: { scale: number; upscaler?: string }; face?: { size: number } }[] }
  delete before.engines.find((engine) => engine.id === 'sdxl')!.refine
  delete before.engines.find((engine) => engine.id === 'sdxl')!.face
  const oldPolicies = structuredClone(policies.value) as { images: Record<string, unknown> }
  delete oldPolicies.images.refine
  delete oldPolicies.images.face
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalog, version: catalog.version - 1, value: before })
  legacy['app/policies.json'] = encodeSettingsDocument({ ...policies, version: policies.version - 1, value: oldPolicies })
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    const saved = async (id: string) => (await engine.list('global')).find((document) => document.id === id)!
    // the user's own changes to the (atomic) engines list and to the images block, so both are migrated rather than replaced
    const savedCatalog = await saved('app/catalog')
    const catalogValue = structuredClone(savedCatalog.value) as typeof before
    catalogValue.engines.find((item) => item.id === 'sdxl')!.label = 'SDXL (mine)'
    await engine.save('global', 'app/catalog', encodeSettingsDocument({ ...savedCatalog, value: catalogValue }))
    const savedPolicies = await saved('app/policies')
    const policiesValue = structuredClone(savedPolicies.value) as typeof oldPolicies
    policiesValue.images.pageDefault = 60
    await engine.save('global', 'app/policies', encodeSettingsDocument({ ...savedPolicies, value: policiesValue }))
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const migrated = await saved('app/catalog')
    const sdxl = (migrated.value as typeof before).engines.find((item) => item.id === 'sdxl')!
    assert(sdxl.refine?.scale === 1.5 && sdxl.refine.upscaler === 'auto' && sdxl.face?.size === 1024 && sdxl.label === 'SDXL (mine)', 'the default second pass and face pass arrive, the user\'s own edit stays')
    parseCatalog(migrated.value)
    const images = ((await saved('app/policies')).value as typeof oldPolicies).images as { refine?: { scale: { min: number } }; face?: { size: { max: number } }; pageDefault: number }
    assert(images.refine?.scale.min === 1.1 && images.face?.size.max === 2048 && images.pageDefault === 60, 'the bounds arrive, the user\'s own edit stays')
    await engine.synchronizeGlobal()
    assert((await saved('app/catalog')).source === migrated.source, 'migration is idempotent')
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('app/catalog 61: the image engines hidream-o1 and ideogram4 reach a saved catalog that lacks them, as shipped', async () => {
  const shipped = decodeSettingsDocument('app/catalog.json', (await readDefaultSettings(defaultSettingsDirectory()))['app/catalog.json'])
  type Toolset = { id: string; tools: Record<string, boolean> } & Record<string, unknown>
  const saved = structuredClone(shipped.value) as unknown as { engines: { id: string }[]; toolsets: Toolset[] }
  saved.engines = saved.engines.filter((engine) => engine.id !== 'hidream-o1' && engine.id !== 'ideogram4')
  const savedDocument = { ...shipped, version: 60, value: saved } as never
  const result = migrateRuntimeSettings([savedDocument], [shipped], [savedDocument])
  const change = result.changes.find((item) => item.id === 'app/catalog') as unknown as { value: { engines: { id: string }[]; toolsets: Toolset[] } } | undefined
  assert(change, 'a saved 60 catalog without the new entries changes')
  assert(['hidream-o1', 'ideogram4'].every((id) => change.value.engines.some((engine) => engine.id === id)), 'both image engines arrive')
})

test('app/catalog 150: the image engine minimax-h3-image reaches a saved catalog that lacks it, as shipped', async () => {
  const shipped = decodeSettingsDocument('app/catalog.json', (await readDefaultSettings(defaultSettingsDirectory()))['app/catalog.json'])
  const saved = structuredClone(shipped.value) as unknown as { engines: { id: string }[] }
  saved.engines = saved.engines.filter((engine) => engine.id !== 'minimax-h3-image')
  const savedDocument = { ...shipped, version: 149, value: saved } as never
  const result = migrateRuntimeSettings([savedDocument], [shipped], [savedDocument])
  const change = result.changes.find((item) => item.id === 'app/catalog') as unknown as { value: { engines: { id: string }[] } } | undefined
  assert(change, 'a saved 149 catalog without the engine changes')
  const shippedEngine = (shipped.value as unknown as { engines: { id: string }[] }).engines.find((engine) => engine.id === 'minimax-h3-image')
  assert(JSON.stringify(change.value.engines.find((engine) => engine.id === 'minimax-h3-image')) === JSON.stringify(shippedEngine), 'the engine arrives as shipped')
})

test('app/catalog 154: a saved MiniMax H3 Image engine takes H3 video LoRAs as compatible, once, keeping its own edits', async () => {
  const shipped = decodeSettingsDocument('app/catalog.json', (await readDefaultSettings(defaultSettingsDirectory()))['app/catalog.json'])
  type Family = { is?: string; within?: string; fit?: string }
  type Engine = { id: string; label: string; roles: { role: string; families: Family[] }[] }
  const h3Image = (engines: Engine[]) => engines.find((engine) => engine.id === 'minimax-h3-image')!
  const loraRole = (engines: Engine[]) => h3Image(engines).roles.find((role) => role.role === 'lora')!
  const saved = structuredClone(shipped.value) as unknown as { engines: Engine[] }
  h3Image(saved.engines).label = 'H3 Image (mine)'
  loraRole(saved.engines).families = loraRole(saved.engines).families.filter((family) => family.within !== 'minimax-h3')
  const savedDocument = { ...shipped, version: 153, value: saved } as never
  type Change = { value: { engines: Engine[] }; resolvedConflictPaths?: string[] }
  const change = migrateRuntimeSettings([savedDocument], [shipped], [savedDocument]).changes.find((item) => item.id === 'app/catalog') as unknown as Change | undefined
  assert(change, 'a saved 153 catalog whose H3 Image LoRA role lacks the family changes')
  const families = loraRole(change.value.engines).families
  assert(families.some((family) => family.within === 'minimax-h3-image' && family.fit === 'native'), JSON.stringify(families))
  assert(families.some((family) => family.within === 'minimax-h3' && family.fit === 'compatible'), JSON.stringify(families))
  assert(h3Image(change.value.engines).label === 'H3 Image (mine)', 'the user\'s own edit stays')
  assert(change.resolvedConflictPaths?.includes('/engines'), 'the engines conflict is resolved')
  const later = { ...shipped, version: 154, value: saved } as never
  const again = migrateRuntimeSettings([later], [shipped], [later]).changes.find((item) => item.id === 'app/catalog') as unknown as Change | undefined
  assert(!again || !loraRole(again.value.engines).families.some((family) => family.within === 'minimax-h3'), 'a family removed after the upgrade stays removed')
})

test('app/catalog 63: the Scripts assistant profile and its six toolsets reach a saved catalog that lacks them, as shipped', async () => {
  const shipped = decodeSettingsDocument('app/catalog.json', (await readDefaultSettings(defaultSettingsDirectory()))['app/catalog.json'])
  type Toolset = { id: string; tools: Record<string, boolean> } & Record<string, unknown>
  type Profile = { id: string; required: string[] } & Record<string, unknown>
  const saved = structuredClone(shipped.value) as unknown as { agentProfiles: Profile[]; toolsets: Toolset[] }
  saved.agentProfiles = saved.agentProfiles.filter((profile) => profile.id !== 'video-scripts')
  saved.toolsets = saved.toolsets.filter((toolset) => !toolset.id.startsWith('video-scripts-'))
  const savedDocument = { ...shipped, version: 62, value: saved } as never
  const result = migrateRuntimeSettings([savedDocument], [shipped], [savedDocument])
  const change = result.changes.find((item) => item.id === 'app/catalog') as unknown as { value: { agentProfiles: Profile[]; toolsets: Toolset[] } } | undefined
  assert(change, 'a saved 62 catalog without the Scripts agent changes')
  const profile = change.value.agentProfiles.find((item) => item.id === 'video-scripts')
  assert(profile && profile.subject === 'scripts-session', 'the profile arrives')
  for (const id of profile.required) assert(change.value.toolsets.some((toolset) => toolset.id === id), `toolset ${id} arrives`)
  assert(profile.required.length === 6, 'all six toolsets are required')
})

test('app/catalog 100: saved engines gain their layout and FLUX 3 Image\'s keep-frame edit; Character Studio\'s view judge words retire', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-catalog-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  type Engine = { id: string; layout?: unknown; editing: { mode: string; keepFrameWorkflow?: string } }
  type Catalog = { engines: Engine[]; toolsets: { id: string; description: string }[] }
  const catalog = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  const shippedEngines = (catalog.value as Catalog).engines
  // before layouts: no engine declares one and FLUX 3 Image has no frame-keeping edit
  const before = structuredClone(catalog.value) as Catalog
  for (const engine of before.engines) {
    delete engine.layout
    if (engine.id === 'flux3-klein') delete engine.editing.keepFrameWorkflow
  }
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalog, version: 99, value: before })
  legacy['agents/judges/character-view.md'] = '<!-- aistudio-settings: {"version":2,"id":"agents/judges/character-view","format":1} -->\n# Old\n\n## Instructions\nOld words.\n\n## Request\nOld request.\n'
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    const listed = async () => await engine.list('global')
    const saved = (id: string) => listed().then((all) => all.find((document) => document.id === id)!)
    // the user's own change, so the catalog is migrated rather than replaced
    const savedCatalog = await saved('app/catalog')
    const value = structuredClone(savedCatalog.value) as Catalog
    value.toolsets.find((toolset) => toolset.id === 'image-session')!.description = 'My own words.'
    await engine.save('global', 'app/catalog', encodeSettingsDocument({ ...savedCatalog, value }))
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const after = (await saved('app/catalog')).value as Catalog
    const byId = (list: Engine[], id: string) => list.find((item) => item.id === id)!
    for (const id of ['flux3-klein', 'moss-image', 'qwen-image']) {
      assert(JSON.stringify(byId(after.engines, id).layout) === JSON.stringify(byId(shippedEngines, id).layout), `${id} takes the shipped layout`)
    }
    assert(byId(after.engines, 'flux3-klein').layout !== undefined, 'the shipped catalog declares one')
    assert(byId(after.engines, 'flux3-klein').editing.keepFrameWorkflow === 'flux3-klein-edit-consistency', 'FLUX 3 Image keeps an edit on its frame')
    assert(after.toolsets.find((toolset) => toolset.id === 'image-session')!.description === 'My own words.', 'the kept customization stays')
    parseCatalog(after)
    assert(!(await listed()).some((document) => document.id === 'agents/judges/character-view'), 'the view judge document retired')
    await engine.synchronizeGlobal()
    assert(JSON.stringify((await saved('app/catalog')).value) === JSON.stringify(after), 'migration is idempotent')
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('app/catalog 160: arrives with ideogram46, ming-image, sensenova-u1.6 and removes sources restriction on ideogram4', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-catalog-160-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const catalog = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  type Role = { role: string; sources?: string[] }
  type Engine = { id: string; roles: Role[] }
  type Catalog = { engines: Engine[] }
  const before = structuredClone(catalog.value) as Catalog
  before.engines = before.engines.filter((engine) => !['ideogram46', 'ming-image', 'sensenova-u16'].includes(engine.id))
  const ideogram4 = before.engines.find((engine) => engine.id === 'ideogram4')!
  for (const role of ideogram4.roles) {
    if (role.role === 'model' || role.role === 'uncond' || role.role === 'lora') role.sources = ['hf']
  }
  const legacy = { ...shipped, 'app/catalog.json': encodeSettingsDocument({ ...catalog, version: 159, value: before }) }
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    const saved = async () => (await engine.list('global')).find((document) => document.id === 'app/catalog')!
    const custom = structuredClone((await saved()).value) as Catalog
    await engine.save('global', 'app/catalog', encodeSettingsDocument({ ...(await saved()), value: custom }))
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const after = (await saved()).value as Catalog
    for (const id of ['ideogram46', 'ming-image', 'sensenova-u16']) {
      assert(after.engines.some((item) => item.id === id), `${id} arrives`)
    }
    const migrated4 = after.engines.find((item) => item.id === 'ideogram4')!
    assert(migrated4.roles.every((role) => role.sources === undefined), 'ideogram4 roles drop hf-only restriction')
    parseCatalog(after)
    await engine.synchronizeGlobal()
    assert(JSON.stringify((await saved()).value) === JSON.stringify(after), 'migration 160 is idempotent')
  } finally { await rm(root, { recursive: true, force: true }) }
})
