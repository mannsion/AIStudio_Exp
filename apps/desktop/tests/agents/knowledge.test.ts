import { test } from 'bun:test'
import { materialChanges, parseVerdict } from '../../src/plugins/image-edit/make/server/agent/judge.ts'
import { verdictText, wantsLearning, wantsRating, wantsSetupKept } from '../../src/plugins/image-edit/make/server/agent/rate.ts'
import { applicable, appliedKnowledge, attribute, mergedPhrases, scopeFits, upsertLesson, type Lesson } from '../../src/plugins/image-edit/make/server/agent/knowledge.ts'
import type { KnowledgeEntry, SessionKnowledge } from '../../src/plugins/image-edit/make/contracts/types.ts'
import { flattenLoras } from '../../src/lib/image-inference/loras.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'
import { testDocs } from '../support/agent-docs.ts'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'

/** The image agent's rating gate, and session knowledge: which entries apply to a request and how their setups merge. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const entry = (skill: string, score: number, patch: Partial<KnowledgeEntry> = {}): KnowledgeEntry => ({
  id: skill, skill, scope: { engine: 'krea2', families: [], subjects: [] }, setup: null, prompt: { use: [], avoid: [] }, causes: [],
  evidence: { score, target: 8, attempts: 3, image: null, note: null }, status: 'learned', updatedAt: 1, ...patch,
})

test('rating runs only when the message asks for it and does not say not to', () => {
  assert(wantsRating('make 4 of her and rate each one'))
  assert(wantsRating('/rate does this look right?'))
  assert(wantsRating('Score it out of 10'))
  assert(!wantsRating('make a lighthouse'))
  assert(!wantsRating('no judge, just make 5'))
  assert(!wantsRating("don't rate these, make 3"))
  assert(!wantsRating('make 6 without scoring them'))
})

test('a verdict is the first JSON object in the answer, its score clamped', () => {
  const verdict = parseVerdict('Sure: {"score": 12, "verdict": "Close.", "strengths": ["skin"], "problems": "hands"}', TEST_POLICIES.images.judge)
  assert(verdict.score === 10 && verdict.problems.join() === 'hands', JSON.stringify(verdict))
})

test('an entry applies when its engine, families and subjects fit; subjects match the request\'s words', () => {
  const scope = { engine: 'krea2', families: [], subjects: ['person'] }
  assert(scopeFits(scope, { engine: 'krea2', families: [], subjects: ['Person'] }))
  assert(scopeFits(scope, { engine: 'krea2', families: [], subjects: [], text: 'A person on a train platform' }))
  assert(!scopeFits(scope, { engine: 'krea2', families: [], subjects: [], text: 'a mech in the rain' }))
  assert(!scopeFits(scope, { engine: 'sdxl', families: [], subjects: ['person'] }))
  const knowledge: SessionKnowledge = { entries: [entry('skin', 6), entry('hands', 8)], revision: 1, alignedAt: null, previous: null }
  assert(applicable(knowledge, { engine: 'krea2', families: [], subjects: [] }).map((item) => item.skill).join() === 'hands,skin', 'best evidence first')
})

test('applied knowledge: the best entry leads, others follow, phrases merge and total strength stays in budget', () => {
  const skin = entry('skin', 9, { setup: { model: 'krea2/a.safetensors', loras: [{ kind: 'base', name: 'skin', strength: 1 }] }, prompt: { use: ['visible pores'], avoid: ['airbrushed'] } })
  const suit = entry('suit', 7, { setup: { model: 'krea2/b.safetensors', loras: [{ kind: 'base', name: 'suit', strength: 1 }, { kind: 'group', strength: 1, members: [{ name: 'mech', share: 0.5 }, { name: 'panel', share: 0.5 }] }] }, prompt: { use: ['Visible pores', 'panel lines'], avoid: [] } })
  const applied = appliedKnowledge([suit, skin], null, TEST_POLICIES)
  assert(applied.setup?.model === 'krea2/a.safetensors', 'the best-scoring entry picks the model')
  assert(applied.setup!.loras[0].kind === 'base' && applied.setup!.loras[0].name === 'skin', 'its base LoRA leads')
  const total = flattenLoras(applied.setup!.loras).reduce((sum, lora) => sum + lora.strength, 0)
  assert(total <= TEST_POLICIES.images.knowledge.strengthBudget + 0.05, `total ${total}`)
  assert(applied.use.join('|') === 'visible pores|panel lines' && applied.avoid.join() === 'airbrushed', JSON.stringify(applied))
})

/** A turn context with only what attribution reads: policies, docs, the catalog and a scripted model. */
function askContext(answer: () => string | Promise<string>) {
  const option = (name: string) => ({ id: name, name, title: name, family: null, familyLabel: null, lineage: [], triggerWords: [], tags: [], nsfw: false })
  const asked: { system: string; prompt: string }[] = []
  const context = {
    policies: TEST_POLICIES, catalog: TEST_CATALOG, docs: testDocs, signal: new AbortController().signal,
    services: { imageCatalog: async () => ({ models: [option('krea2/a.safetensors')], loras: [option('skin'), option('suit')], vaes: [], defaultModel: null, blocked: [] }) },
    ask: async (question: { system: string; prompt: string }) => { asked.push(question); return await answer() },
  } as unknown as ToolsetContext
  return { context, asked }
}

const lesson = (skill: string, score: number, setup: KnowledgeEntry['setup']): Lesson => ({
  skill, scope: { engine: 'krea2', families: [], subjects: ['person'] }, setup, prompt: { use: ['visible pores'], avoid: [] }, causes: ['adding "visible pores" raised it 5 → 7'],
  evidence: { score, target: 8, attempts: 2, image: null, note: null }, status: 'learning',
})

test('a lesson folds into its own entry in code (same skill and scope), keeping the set before it for undo', () => {
  const current: SessionKnowledge = { entries: [{ ...entry('hands', 7), id: 'h1' }], revision: 3, alignedAt: null, previous: null }
  const first = upsertLesson(current, lesson('Realistic skin', 6, null))
  assert(first.knowledge.entries.length === 2 && first.knowledge.revision === 4 && first.knowledge.previous?.length === 1, 'a new skill is added, the earlier set kept')
  const again = upsertLesson(first.knowledge, { ...lesson('realistic skin', 8, null), status: 'learned' })
  assert(again.knowledge.entries.length === 2 && again.entry.id === first.entry.id && again.entry.status === 'learned', 'the same skill and scope updates its entry, keeping its id')
  assert(again.knowledge.entries.find((item) => item.id === 'h1')?.causes.length === 0, 'another lesson is never rewritten')
})

test('inside a lesson the newest evidence wins a phrase; between lessons the better one decides where it goes', () => {
  const merged = mergedPhrases({ use: ['visible pores'], avoid: ['soft light'] }, { use: ['soft light', 'film grain'], avoid: ['visible pores', 'airbrushed'] })
  assert(merged.use.join('|') === 'visible pores|film grain', merged.use.join('|'))
  assert(merged.avoid.join('|') === 'soft light|airbrushed', merged.avoid.join('|'))
  // the better-scoring lesson's avoid never comes back as a weaker one's use
  const strong = entry('skin', 9, { prompt: { use: ['visible pores'], avoid: ['heavy makeup'] } })
  const weak = entry('glam', 5, { prompt: { use: ['heavy makeup', 'gloss'], avoid: ['visible pores'] } })
  const applied = appliedKnowledge([weak, strong], null, TEST_POLICIES)
  assert(applied.use.join('|') === 'visible pores|gloss' && applied.avoid.join('|') === 'heavy makeup', JSON.stringify(applied))
})

test('keeping the setup is read from the user\'s words, not from every mention of a model', () => {
  for (const said of [
    'use the existing model/lora config and engine and keep learning',
    'keep the LoRAs, make 8 and learn from each',
    'keep my current setup',
    "don't switch models",
    'do not change the loras while you learn',
    'stick with these LoRAs',
    'make it with the same model',
  ]) assert(wantsSetupKept(said), said)
  for (const said of [
    'keep generating portraits and learn from each one, switch models when the scores stop improving',
    'use the model scout to find a better LoRA',
    'the current model is bad, try another',
    'keep the current pose and make 4',
    'make 5 dragons',
  ]) assert(!wantsSetupKept(said), said)
})

test('a loop rates and learns when the user asks to learn from the images, never on the model\'s word alone', () => {
  assert(wantsLearning('keep generating and learn from your previous generations'))
  assert(wantsLearning('make cyberpunk samurai, get better each time'))
  assert(wantsLearning('Learn how to make realistic skin, target 8'))
  assert(!wantsLearning('keep going, don\'t learn anything'))
  assert(!wantsLearning('make 5 dragons'))
  // a condition about the scores is not a "don't learn"
  assert(wantsLearning('Keep generating portraits and learn from each one. Make 8, and switch models when the scores stop improving.'))
  assert(wantsRating('switch models when the scores stall'))
  assert(!wantsRating('keep going, no need to score them'))
})

test('only material changes explain a score move; the seed alone is noise', () => {
  assert(!materialChanges({ vs: 'a', score: '6 → 7', settings: { seed: '1 → 2' } }))
  assert(materialChanges({ vs: 'a', score: '6 → 7', prompt_added: ['visible pores'] }))
  assert(materialChanges({ vs: 'a', score: '6 → 7', settings: { model: 'a → b', seed: '1 → 2' } }))
})

test('a verdict reads as one paragraph with its problems and fixes', () => {
  const text = verdictText({ verdict: 'Close.', problems: ['six fingers'], fixes: ['add "five fingers"'] })
  assert(text === 'Close. Problems: six fingers. Fixes: add "five fingers".', text)
})

test('attribution reads causes and phrases from the model, and fails loudly on an answer it cannot read', async () => {
  const { context } = askContext(() => '{"causes": ["adding \\"visible pores\\" raised skin 5 → 7"], "use": ["visible pores"], "avoid": ["airbrushed"]}')
  const found = await attribute(context, { skill: 'realistic skin', score: 7, previous: 5, verdict: 'skin reads real now', changes: { prompt_added: ['visible pores'] } })
  assert(found.causes.length === 1 && found.use.join() === 'visible pores' && found.avoid.join() === 'airbrushed', JSON.stringify(found))
  const broken = askContext(() => 'no idea')
  let failed = false
  try { await attribute(broken.context, { skill: 'skin', score: 6, previous: 5, verdict: '', changes: {} }) } catch { failed = true }
  assert(failed, 'an unreadable answer throws for the caller to report')
})

test('applied knowledge keeps a LoRA two entries share once, where the better entry put it', () => {
  const a = entry('skin', 9, { setup: { model: null, loras: [{ kind: 'base', name: 'style', strength: 0.7 }, { kind: 'base', name: 'skin', strength: 0.5 }] } })
  const b = entry('visor', 5, { setup: { model: null, loras: [{ kind: 'base', name: 'style', strength: 0.4 }, { kind: 'group', strength: 0.6, members: [{ name: 'skin', share: 0.5 }, { name: 'chrome', share: 0.5 }] }] } })
  const applied = appliedKnowledge([b, a], null, TEST_POLICIES)
  const names = applied.setup!.loras.flatMap((step) => step.kind === 'base' ? [step.name] : step.members.map((member) => member.name))
  assert(names.join() === 'style,skin,chrome', names.join())
})
