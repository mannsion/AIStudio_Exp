import { test } from 'bun:test'
import { decisionQuestion, decisionsAnswers, decisionsInput, decisionsRequest, DECISIONS_LIMITS } from '../../src/server/judges/decisions.ts'
import { askJudge } from '../../src/server/judges/ask.ts'
import type { SystemOneQuestion } from '../../src/server/judges/contract.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const same = (a: unknown, b: unknown, message: string) => assert(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} !== ${JSON.stringify(b)}`)

const questions: Record<string, SystemOneQuestion> = {
  umbrella: { type: 'noul', instructions: 'Is the umbrella open?', criteria: { true: 'Open and held up', false: 'Folded or down' } },
  weather: { type: 'choice', instructions: 'What is the weather?', criteria: { rain: 'It is raining', sun: '' } },
  wet: { type: 'score', instructions: 'How wet is she?', criteria: ['Dry', 'Damp', 'Soaked'] },
}

test('System One questions become Decisions questions named by their ids, in order', () => {
  const request = decisionsRequest({ model: 'gpt-6-luna', state: 'A woman in the rain.', questions })
  assert(request.ok)
  same(request.body.questions, [
    { type: 'predicate', name: 'umbrella', instructions: 'Is the umbrella open?\nTrue means: Open and held up\nFalse means: Folded or down' },
    { type: 'choice', name: 'weather', instructions: 'What is the weather?', choices: [{ value: 'rain', description: 'It is raining' }, { value: 'sun' }] },
    { type: 'score', name: 'wet', instructions: 'How wet is she?', levels: [{ label: 'Dry' }, { label: 'Damp' }, { label: 'Soaked' }] },
  ], 'questions')
  same(request.body.input, 'A woman in the rain.', 'text state stays text')
  same(decisionQuestion('plain', { type: 'noul', instructions: 'Is it day?' }), { type: 'predicate', name: 'plain', instructions: 'Is it day?' }, 'a noul without criteria')
})

test('Decisions refuses what it cannot ask before anything is sent', () => {
  assert('error' in decisionQuestion('where', { type: 'box', instructions: 'Where is the umbrella?' }), 'no box')
  assert('error' in decisionQuestion('one', { type: 'choice', instructions: 'Pick', criteria: { only: 'the one' } }), 'a choice needs two options')
  assert('error' in decisionQuestion('flat', { type: 'score', instructions: 'Rate', criteria: ['only'] }), 'a score needs two levels')
  assert('error' in decisionQuestion('tall', { type: 'score', instructions: 'Rate', criteria: Array.from({ length: 11 }, (_, i) => `L${i}`) }), 'at most ten levels')
  const many = Object.fromEntries(Array.from({ length: DECISIONS_LIMITS.questions + 1 }, (_, i) => [`q${i}`, { type: 'noul', instructions: 'Yes?' } as SystemOneQuestion]))
  assert(!decisionsRequest({ model: 'm', state: '', questions: many }).ok, 'at most 400 questions')
  assert(!decisionsRequest({ model: 'm', state: '', questions: {} }).ok, 'at least one question')
})

test('a structured state goes as input_json while it fits, else as its JSON text', () => {
  same(decisionsInput({ scene: 1, people: ['Mara'] }), [{ role: 'user', content: [{ type: 'input_json', data: { scene: 1, people: ['Mara'] } }] }], 'an object')
  same(decisionsInput([{ a: 1 }, { b: 2 }]), [{ role: 'user', content: [{ type: 'input_json', data: [{ a: 1 }, { b: 2 }] }] }], 'a list of objects')
  same(decisionsInput([1, 2]), '[1,2]', 'a list of numbers')
  same(decisionsInput(null), 'null', 'nothing')
  let deep: Record<string, unknown> = { leaf: true }
  for (let i = 0; i < DECISIONS_LIMITS.json.depth + 1; i++) deep = { deep }
  assert(typeof decisionsInput(deep) === 'string', 'too deep for input_json')
  assert(typeof decisionsInput({ big: 'x'.repeat(DECISIONS_LIMITS.json.bytes) }) === 'string', 'too big for input_json')
})

test('Decisions answers come back as System One answers keyed by question id', () => {
  const result = decisionsAnswers({
    model: 'gpt-6-luna',
    answers: [
      { type: 'predicate', name: 'umbrella', probability: 0.95 },
      { type: 'choice', name: 'weather', choice: 'rain', confidence: 0.9, probabilities: [{ value: 'rain', probability: 0.9 }, { value: 'sun', probability: 0.1 }] },
      { type: 'score', name: null, score: 1.6, confidence: 0.7, probabilities: [{ value: 0, label: 'Dry', probability: 0.1 }] },
    ],
    usage: { input_tokens: 42, output_tokens: 0, total_tokens: 42 },
  }, questions)
  assert(result.ok, JSON.stringify(result))
  same(result.answers.umbrella, { type: 'noul', noul: 0.95 }, 'a predicate is a noul')
  assert(result.answers.weather.type === 'choice' && result.answers.weather.choice === 'rain' && result.answers.weather.confidence === 0.9, 'choice')
  assert(result.answers.wet.type === 'score' && result.answers.wet.score === 1.6, 'an unnamed answer is matched by its position')
  same((result.answers.wet as { legend: unknown }).legend, ['Dry', 'Damp', 'Soaked'], 'a score\'s legend is its levels')
  same(result.usage, { input: 42, output: 0 }, 'usage')
})

test('a refused or missing answer fails the call by name; a malformed reply fails with its shape', () => {
  const refused = decisionsAnswers({ model: 'm', answers: [{ type: 'refusal', name: 'umbrella' }, { type: 'choice', name: 'weather', choice: 'sun', confidence: 1 }, { type: 'score', name: 'wet', score: 0, confidence: 1 }] }, questions)
  assert(!refused.ok && refused.error.includes('refused') && refused.error.includes('umbrella'), 'refusal')
  const missing = decisionsAnswers({ model: 'm', answers: [{ type: 'predicate', name: 'umbrella', probability: 1 }] }, questions)
  assert(!missing.ok && missing.error.includes('weather') && missing.error.includes('wet'), 'missing')
  assert(!decisionsAnswers({ answers: 'nope' }, questions).ok, 'malformed')
})

test('askJudge refuses a question type the judge does not answer before sending anything', async () => {
  const result = await askJudge({
    judge: { id: 'openai-decisions', label: 'OpenAI Decisions (Luna)', runtimeApi: 'openai-decisions', primitives: ['choice', 'score', 'noul'] },
    model: 'gpt-6-luna', state: 'x', label: 'test', timeoutMs: 1000,
    questions: { where: { type: 'box', instructions: 'Where?' } },
  })
  assert(!result.ok && result.error.includes('box') && result.error.includes('where'), JSON.stringify(result))
})
