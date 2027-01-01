import { readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { createEngineRegistry, type EngineDeclaration } from '../../src/lib/engines/registry.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { configurationRevision, engineUses, stageUses, weightroomConfiguration, type ManifestStages } from '../../src/lib/engines/weightroom.ts'
import { TEST_CATALOG } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const coreEngine: EngineDeclaration = {
  id: 'fake-image', label: 'Fake image', short: 'Fake', target: 'comfyui/fake', runtime: 'comfyui-image',
  preferredFamily: null, workflows: { generate: 'fake-generate', edit: 'fake-edit' },
  editing: { mode: 'instruction', keepFrameWorkflow: null, references: false }, guidance: true,
  roles: [
    { role: 'model', label: 'Checkpoint', kinds: ['checkpoint'], families: [{ is: 'sdxl', fit: 'native' }] },
    { role: 'lora', label: 'LoRA', kinds: ['lora'], families: [{ is: 'sdxl', fit: 'native' }] },
  ],
}

const pluginEngine: EngineDeclaration = {
  id: 'fake-plugin-image', label: 'Fake plugin image', short: 'Fake plugin', target: 'comfyui/fake-plugin', runtime: 'comfyui-image',
  preferredFamily: null, workflows: { generate: 'fake-plugin-generate', edit: 'fake-plugin-edit' },
  editing: { mode: 'instruction', keepFrameWorkflow: null, references: false }, guidance: true,
  roles: [
    ...coreEngine.roles,
    { role: 'vae', label: 'VAE', kinds: ['vae'], families: [{ within: 'sdxl', fit: 'compatible' }] },
  ],
}

test('weightroomConfiguration sends one rule per engine role (core and plugin), sorted, and marks `by: AIStudio`', () => {
  const registry = createEngineRegistry({ core: [coreEngine], plugins: [{ plugin: 'demo-plugin', engines: [pluginEngine] }] })
  const config = weightroomConfiguration(registry, { allowed: false })
  assert(config.by === 'AIStudio')
  assert(JSON.stringify(config.rules) === JSON.stringify([
    { kinds: ['checkpoint'], families: [{ is: 'sdxl' }] },
    { kinds: ['lora'], families: [{ is: 'sdxl' }] },
    { kinds: ['vae'], families: [{ within: 'sdxl' }] },
  ]), JSON.stringify(config.rules))
  assert(config.nsfw?.allowed === false)
})

test('weightroomConfiguration is deterministic: same registry + nsfw always produce byte-identical output and the same revision', () => {
  const registry = createEngineRegistry({ core: [coreEngine], plugins: [{ plugin: 'demo-plugin', engines: [pluginEngine] }] })
  const a = weightroomConfiguration(registry, { allowed: true })
  const b = weightroomConfiguration(registry, { allowed: true })
  assert(JSON.stringify(a) === JSON.stringify(b))
  assert(configurationRevision(a) === configurationRevision(b))
})

test('configurationRevision changes when the configuration changes, and is stable under rule order', () => {
  const registry = createEngineRegistry({ core: [coreEngine], plugins: [{ plugin: 'demo-plugin', engines: [pluginEngine] }] })
  const allowed = weightroomConfiguration(registry, { allowed: true })
  const notAllowed = weightroomConfiguration(registry, { allowed: false })
  assert(configurationRevision(allowed) !== configurationRevision(notAllowed), 'nsfw.allowed must affect the revision')
  const reordered = { ...allowed, rules: [...(allowed.rules ?? [])].reverse() }
  assert(configurationRevision(allowed) === configurationRevision(reordered), 'the revision must not depend on incoming rule order')
  const coreOnly = weightroomConfiguration(createEngineRegistry({ core: [coreEngine], plugins: [] }), { allowed: true })
  assert(configurationRevision(allowed) !== configurationRevision(coreOnly), 'a plugin engine changes the revision')
})

test('the shipped catalog keeps each family to the kinds and sources that use it: the Qwen-Image VAE family only for VAEs, no edit or Kontext families, each new engine family only for checkpoints and LoRAs', () => {
  const rules = weightroomConfiguration(engineRegistry(TEST_CATALOG), { allowed: true }).rules ?? []
  assert(rules.length > 0)
  const families = (rule: (typeof rules)[number]) => rule.families.map((family) => 'is' in family ? family.is : family.within)
  for (const rule of rules) {
    assert(!rule.kinds.some((kind) => kind.startsWith('llm')), JSON.stringify(rule))
    assert(!families(rule).some((family) => /edit|kontext/.test(family)), JSON.stringify(rule))
    assert(!rule.families.some((family) => 'within' in family && (family.within === 'qwen-image' || family.within === 'flux1')), `${JSON.stringify(rule)} would take edit/Kontext/Chroma descendants`)
  }
  // Chroma and the other engines with families of their own are checkpoint and LoRA rules: each family is named, and only in those.
  const MODEL_KINDS = ['checkpoint', 'diffusion-model', 'lora']
  for (const family of ['chroma', 'flux3-klein', 'moss-image', 'anima', 'z-image', 'pony-v7', 'hidream-o1', 'ideogram4']) {
    const holding = rules.filter((rule) => families(rule).includes(family))
    assert(holding.length > 0, `${family} has its checkpoint and LoRA rules`)
    assert(holding.every((rule) => rule.kinds.every((kind) => MODEL_KINDS.includes(kind))), `${family} is named only in checkpoint and LoRA rules: ${JSON.stringify(holding)}`)
  }
  // MiniMax H3 Image's own VAE is a family of its own too: its family is named in its model, LoRA and VAE rules only
  const h3Image = rules.filter((rule) => families(rule).includes('minimax-h3-image'))
  assert(h3Image.length > 0 && h3Image.every((rule) => rule.kinds.every((kind) => [...MODEL_KINDS, 'vae'].includes(kind))), JSON.stringify(h3Image))
  const qwenImageVae = rules.filter((rule) => rule.families.some((family) => 'is' in family && family.is === 'qwen-image') && rule.kinds.includes('vae'))
  assert(qwenImageVae.length === 1 && qwenImageVae[0]!.kinds.join() === 'vae')
})

const SHA = 'a'.repeat(64)
const stages: ManifestStages = {
  image: [{ as: 'diffusion_models/fake.safetensors', sha256: SHA }, { as: 'loras/qwen-2.1/angles.safetensors' }],
  'fake-support': [{ as: 'text_encoders/te.safetensors', sha256: 'not a hash' }],
  loose: [{ as: 'nofolder.bin' }],
}
const usingEngine: EngineDeclaration = { ...coreEngine, id: 'uses-image', label: 'Uses Image', support: 'fake-support', control: { model: 'fake.safetensors' } } as EngineDeclaration

test('every manifest stage file is a pinned use named by its stage, placed by the first folder of `as`', () => {
  const uses = stageUses(stages)
  assert(uses.length === 3, JSON.stringify(uses))
  const fake = uses.find((use) => use.link?.name === 'fake.safetensors')
  assert(fake && fake.pinned && fake.by === 'AIStudio · image stage' && fake.sha256 === SHA && fake.link?.view === 'comfyui' && fake.link.folder === 'diffusion_models')
  assert(uses.find((use) => use.link?.name === 'qwen-2.1/angles.safetensors')?.link?.folder === 'loras', 'the rest of `as` after the first folder is the name')
  assert(uses.find((use) => use.link?.name === 'te.safetensors')?.sha256 === undefined, 'a malformed hash is left out')
})

test('engine uses name only files an engine declaration reads and the manifest places, never pinned', () => {
  const registry = createEngineRegistry({ core: [usingEngine], plugins: [] })
  const uses = engineUses(registry, stages, [{ by: 'AIStudio · Extra', names: ['qwen-2.1/angles.safetensors', 'missing.safetensors'] }])
  const names = uses.map((use) => `${use.by} | ${use.link?.folder}/${use.link?.name}`).sort()
  assert(JSON.stringify(names) === JSON.stringify([
    'AIStudio · Extra | loras/qwen-2.1/angles.safetensors',
    'AIStudio · Uses Image | diffusion_models/fake.safetensors',
    'AIStudio · Uses Image | text_encoders/te.safetensors',
  ]), JSON.stringify(names))
  assert(uses.every((use) => !use.pinned))
})

test('uses are pushed only with a manifest, and the revision changes with them and not with their order', () => {
  const registry = createEngineRegistry({ core: [usingEngine], plugins: [] })
  const without = weightroomConfiguration(registry, { allowed: true })
  assert(without.uses === undefined)
  const withUses = weightroomConfiguration(registry, { allowed: true }, { stages })
  assert(withUses.uses && withUses.uses.length >= 3)
  assert(configurationRevision(withUses) !== configurationRevision(without))
  const other = weightroomConfiguration(registry, { allowed: true }, { stages: { ...stages, image: [...stages.image!, { as: 'vae/extra.safetensors' }] } })
  assert(configurationRevision(other) !== configurationRevision(withUses), 'a new manifest file changes the revision')
  const reversed = { ...withUses, uses: [...withUses.uses!].reverse() }
  assert(configurationRevision(reversed) === configurationRevision(withUses))
  const unpinned = { ...withUses, uses: withUses.uses!.map((use, index) => index === 0 ? { ...use, pinned: !use.pinned } : use) }
  assert(configurationRevision(unpinned) !== configurationRevision(withUses))
})

test('the real models/comfyui.json yields only valid uses within Weightroom\'s bound', async () => {
  const manifest = JSON.parse(await readFile(new URL('../../../../infrastructure/configuration/models/comfyui.json', import.meta.url), 'utf8')) as { stages: ManifestStages }
  const uses = stageUses(manifest.stages)
  assert(uses.length > 0 && uses.length <= 20000)
  assert(uses.every((use) => use.by.length <= 200 && (use.sha256 || use.link)))
})
