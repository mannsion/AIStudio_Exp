import { test } from 'bun:test'
import {
  BUILT_IN, emptyLibrary, engineOf, folderDescendants, folderMoveProblem, folderPath, inferenceConfigOf, levelsAbove, mergeLevels, ownOverrides, scopeRules, scopeSetup, setupLevelOf,
} from '../../src/plugins/image-edit/make/domain/scopes.ts'
import type { ImageFolder, ImageLibrary } from '../../src/plugins/image-edit/make/contracts/types.ts'
import type { SetupLevel } from '../../src/lib/picture-setup/types.ts'

/** Scopes: a session's setup and rules come down from the workspace's presets through every folder it sits in; the engine is a setup field. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const folder = (id: string, parent: string | null, patch: Partial<ImageFolder> = {}): ImageFolder => ({
  id, name: id, description: '', parent, config: {}, rules: [], hiddenRules: [], createdAt: 1, updatedAt: 1, ...patch,
})

function library(): ImageLibrary {
  return {
    ...emptyLibrary(),
    folders: [
      folder('elves', null, {
        config: { engine: 'sdxl', model: 'sdxl/nova.safetensors', steps: 28, size: { width: 832, height: 1216 }, modelCard: 'short', loras: [{ kind: 'base', name: 'sdxl/elf.safetensors', strength: 0.8 }] },
        rules: [{ id: 'r-elves', text: 'pointed ears' }],
      }),
      folder('rangers', 'elves', { config: { loraCards: 'off', params: { seed_offset: 3 } }, rules: [{ id: 'r-rangers', text: 'full body, a longbow' }] }),
      folder('plain', null),
    ],
  }
}

const noWorkspace: SetupLevel[] = []

function setupOf(lib: ImageLibrary, at: string | null, own = {}, workspace: SetupLevel[] = noWorkspace, engine?: string) {
  const above = levelsAbove(lib, at)
  const inheritedEngine = engineOf([...workspace, ...above.map(setupLevelOf)], BUILT_IN.engine)
  return scopeSetup({ above, own, workspace, inheritedEngine, ...engine ? { engine } : {} })
}

test('the engine comes from the nearest level that sets it, else the inherited one, else the built-in engine', () => {
  const lib = library()
  const nested = setupOf(lib, 'rangers')
  assert(nested.engine === 'sdxl' && nested.inheritedEngine === 'sdxl' && nested.effective.engine === 'sdxl' && nested.inherited.engine === 'sdxl')
  assert(nested.sources.engine?.id === 'elves', 'the folder that set the engine is its source')
  assert(setupOf(lib, 'rangers', { engine: 'qwen-image' }).engine === 'qwen-image', 'the session\'s own engine wins')
  const plain = setupOf(lib, 'plain')
  assert(plain.engine === BUILT_IN.engine && plain.sources.engine === undefined, 'no level sets it: the built-in engine, no source')
  const workspace: SetupLevel[] = [{ ref: { kind: 'workspace', id: 'all', label: 'the workspace' }, set: { engine: 'flux1-dev' } }]
  assert(setupOf(lib, 'plain', {}, workspace).engine === 'flux1-dev' && setupOf(lib, 'rangers', {}, workspace).engine === 'sdxl', 'a folder\'s engine is nearer than the workspace\'s')
})

test('a setup field comes from the nearest level that sets it, else the built-in value', () => {
  const above = levelsAbove(library(), 'rangers')
  assert(above.map((level) => level.ref.label).join(' / ') === 'elves / rangers')
  const setup = setupOf(library(), 'rangers', { steps: 20 })
  assert(setup.inherited.model === 'sdxl/nova.safetensors' && setup.sources.model?.id === 'elves')
  assert(setup.inherited.loras[0]?.kind === 'base' && setup.sources.loras?.id === 'elves')
  assert(setup.inherited.size?.width === 832 && setup.inherited.loraCards === 'off' && setup.sources.loraCards?.id === 'rangers')
  assert(setup.inherited.steps === 28 && setup.effective.steps === 20, 'the scope\'s own value wins')
  assert(setup.inherited.vae === BUILT_IN.vae && setup.sources.vae === undefined, 'no level sets the VAE: the built-in value, no source')
  const config = inferenceConfigOf(setup.effective, 'sdxl/other.safetensors')
  assert(config.engine === 'sdxl' && config.model === 'sdxl/other.safetensors' && config.steps === 20)
})

test('a session on another engine than its folder resets the folder\'s engine-bound fields and keeps the rest', () => {
  const setup = setupOf(library(), 'rangers', {}, noWorkspace, 'qwen-image')
  assert(setup.engine === 'qwen-image' && setup.inheritedEngine === 'sdxl' && setup.effective.engine === 'qwen-image')
  assert(setup.effective.model === BUILT_IN.model && setup.effective.steps === BUILT_IN.steps && setup.effective.loras.length === 0, 'model, steps and LoRAs are SDXL\'s')
  assert(setup.effective.size?.width === 832 && setup.effective.modelCard === 'short', 'size and the agent\'s cards stay')
  assert(setup.effective.loraCards === 'off', 'a folder below sets an agent field, which carries')
  const sameEngine = setupOf(library(), 'rangers', {}, noWorkspace, 'sdxl')
  assert(sameEngine.effective.model === 'sdxl/nova.safetensors', 'the folder\'s own engine keeps its model')
  // a folder that sets no engine inherits its parent\'s: its model is that engine\'s too
  const lib = library()
  lib.folders[1] = { ...lib.folders[1]!, config: { model: 'sdxl/rangers.safetensors', edit: { use: 'generation' } } }
  const nested = setupOf(lib, 'rangers', {}, noWorkspace, 'qwen-image')
  assert(nested.effective.model === BUILT_IN.model, 'a model set under an SDXL folder is SDXL\'s')
})

test('a scope keeps only its engine when it differs from the inherited one, and only the fields that differ', () => {
  const setup = setupOf(library(), 'elves')
  assert(Object.keys(ownOverrides(setup.inherited, setup)).length === 0)
  const draft = { ...setup.inherited, steps: 12 }
  assert(Object.keys(ownOverrides(draft, setup)).join() === 'steps')
  const moved = setupOf(library(), 'elves', {}, noWorkspace, 'qwen-image')
  const own = ownOverrides({ ...moved.inherited, engine: 'qwen-image' }, moved)
  assert(JSON.stringify(own) === '{"engine":"qwen-image"}', JSON.stringify(own))
  const back = ownOverrides({ ...moved.inherited, engine: 'sdxl', steps: 28 }, setup)
  assert(!('engine' in back), 'the inherited engine is not stored')
})

test('the workspace\'s levels for the engine sit under the folders and above the built-in values', () => {
  const workspace: SetupLevel[] = [
    { ref: { kind: 'workspace', id: 'all', label: 'the workspace' }, set: { steps: 35, modelCard: 'full', loraPolicy: 'keep' } },
    { ref: { kind: 'workspace', id: 'sdxl', label: 'the workspace (SDXL)' }, set: { vae: 'sdxl/vae.safetensors', model: 'sdxl/ws.safetensors' } },
  ]
  const setup = setupOf(library(), 'rangers', { steps: 20 }, workspace)
  assert(setup.inherited.steps === 28 && setup.sources.steps?.kind === 'folder', 'a folder overrides the workspace')
  assert(setup.inherited.loraPolicy === 'keep' && setup.sources.loraPolicy?.kind === 'workspace', 'a workspace level the folders leave alone comes down')
  assert(setup.inherited.vae === 'sdxl/vae.safetensors' && setup.sources.vae?.id === 'sdxl', 'the engine\'s workspace level comes down')
  assert(setup.inherited.model === 'sdxl/nova.safetensors', 'the folder\'s model beats the workspace\'s')
  assert(setup.effective.steps === 20 && setup.effective.loraPolicy === 'keep')
  assert(setup.chain.map((ref) => ref.kind).join() === 'workspace,workspace,folder,folder', JSON.stringify(setup.chain))
  assert(Object.keys(ownOverrides(setup.inherited, setup)).length === 0, 'the workspace\'s values are inherited, never stored by a scope')
})

test('rules add up from the outermost folder down; a level turns off inherited rules for everything below it', () => {
  const lib = library()
  lib.folders.unshift(folder('top', null, { rules: [{ id: 'r-top', text: 'no text in the image' }] }))
  lib.folders[1] = { ...lib.folders[1]!, parent: 'top', hiddenRules: ['r-top'] }
  const above = levelsAbove(lib, 'rangers')
  const rules = scopeRules(above, [{ id: 'r-own', text: 'night' }], ['r-elves'])
  assert(rules.inherited.map((rule) => rule.id).join() === 'r-rangers,r-elves', JSON.stringify(rules.inherited))
  assert(rules.inherited.find((rule) => rule.id === 'r-elves')?.hidden === true && rules.hidden.join() === 'r-elves')
  assert(rules.effective.map((rule) => rule.id).join() === 'r-own,r-rangers', 'own first, then the nearest level')
  assert(rules.effective[0].from === null && rules.effective[1].from?.id === 'rangers')
})

test('folders nest, never into themselves; any folder or the root takes a folder', () => {
  const lib = library()
  assert(folderPath(lib, 'rangers').map((item) => item.id).join() === 'elves,rangers')
  assert(folderDescendants(lib, 'elves').map((item) => item.id).join() === 'rangers')
  assert(folderMoveProblem(lib, 'elves', 'rangers')?.includes('itself'), 'a folder cannot move into one inside it')
  assert(folderMoveProblem(lib, 'rangers', 'plain') === null && folderMoveProblem(lib, 'rangers', null) === null)
})

test('a second pass is a setup field: the nearest level wins, none follows the engine, an equal value is not stored', () => {
  const lib = library()
  lib.folders[0] = { ...lib.folders[0]!, config: { ...lib.folders[0]!.config, refine: { mode: 'on', scale: 2, strength: 0.4, upscaler: 'latent', steps: null } } }
  const inherits = setupOf(lib, 'rangers')
  assert(inherits.effective.refine?.mode === 'on' && inherits.sources.refine?.id === 'elves')
  const off = setupOf(lib, 'rangers', { refine: { mode: 'off' } })
  assert(off.effective.refine?.mode === 'off' && off.inherited.refine?.mode === 'on', 'a session can turn it off')
  assert(BUILT_IN.refine === null && setupOf(library(), 'elves').effective.refine === null, 'no level sets it: the engine\'s default')
  assert(JSON.stringify(ownOverrides({ ...inherits.inherited, refine: { mode: 'off' } }, inherits)) === '{"refine":{"mode":"off"}}')
  assert(inferenceConfigOf(off.effective).refine?.mode === 'off', 'runs read it from the resolved setup')
})

test('the agent\'s fields and workflow parameters inherit like the other fields and reach the image guide', () => {
  const setup = setupOf(library(), 'rangers', { loraPolicy: 'none', cardPrompting: 'short sentences only' })
  assert(setup.effective.params.seed_offset === 3 && setup.sources.params?.id === 'rangers')
  const config = inferenceConfigOf(setup.effective)
  assert(config.agent?.loraPolicy === 'none' && config.agent.loraCards === 'off' && config.agent.cardPrompting === 'short sentences only')
  const merged = mergeLevels(levelsAbove(library(), 'rangers'))
  assert(merged.value.params.seed_offset === 3 && merged.value.loraCards === 'off')
  assert(JSON.stringify(ownOverrides({ ...setup.inherited, params: { seed_offset: 4 } }, setup)) === '{"params":{"seed_offset":4}}')
})
