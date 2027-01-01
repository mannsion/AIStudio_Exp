import { test } from 'bun:test'
import { judgePicture, type JudgeDeps } from '../../src/server/judging/picture.ts'
import { pictureForModel } from '../../src/server/agents/model-picture.ts'
import { parseJudgeAnswer } from '../../src/server/judging/answer.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { testDocs } from '../support/agent-docs.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'
import type { AppSettings } from '../../src/lib/app-settings.ts'
import type { AppPolicies } from '../../src/lib/policies/schema.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

const png = (width: number, height: number) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(120) })
const READY = { caption: 'A red fox in snow.', tags: ['Fox', 'snow', 'fox'], subjects: ['red fox, centre'], style: 'photograph', quality: { score: 8.26, problems: ['slight blur'] }, text: null, nsfw: false }

const settings = (judge: AppSettings['judge'], enabled = true) => ({
  judge,
  providers: {},
  customProviders: [{
    id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
    apiKey: 'optional', models: 'typed', modelIds: ['vision-model'], enabled, parallel: true, maxParallel: 2,
  }],
}) as unknown as AppSettings
function deps(over: Partial<JudgeDeps> & { judge?: AppSettings['judge']; enabled?: boolean; policies?: Partial<AppPolicies['import']> } = {}): JudgeDeps {
  const { judge = { provider: 'custom-local', model: 'vision-model' }, enabled = true, policies, ...rest } = over
  return {
    settings: async () => settings(judge, enabled), catalog: async () => TEST_CATALOG,
    policies: async () => ({ ...TEST_POLICIES, import: { ...TEST_POLICIES.import, ...policies } }),
    docs: async () => testDocs, credential: async () => ({ ok: true, apiKey: null }), ready: async () => {},
    ask: async () => JSON.stringify(READY), now: () => 1000, ...rest,
  }
}

test('the judge answer is read tolerantly: the last object wins, the score is clamped, tags and subjects are capped', () => {
  const noisy = `Let me think {not json}. First try: {"caption": "old"}\n\`\`\`json\n${JSON.stringify({ ...READY, quality: { score: 14, problems: [] }, tags: Array.from({ length: 20 }, (_, i) => `Tag ${i}`), subjects: Array.from({ length: 12 }, (_, i) => `s${i}`) })}\n\`\`\``
  const record = parseJudgeAnswer(noisy, 'custom-local / m', 5)
  assert(record.state === 'ready', JSON.stringify(record))
  assert(record.caption === 'A red fox in snow.' && record.quality.score === 10 && record.tags.length === 12 && record.tags[0] === 'tag 0' && record.subjects.length === 8)
  const plain = parseJudgeAnswer(JSON.stringify({ ...READY, quality: { score: -3 }, text: 'STOP', nsfw: 'true' }), 'm', 5)
  assert(plain.state === 'ready' && plain.quality.score === 0 && plain.text === 'STOP' && plain.nsfw && plain.tags.join() === 'fox,snow', JSON.stringify(plain))
  const rounded = parseJudgeAnswer(JSON.stringify(READY), 'm', 5)
  assert(rounded.state === 'ready' && rounded.quality.score === 8.3 && rounded.text === null)
})

test('a bad judge answer is a failed record with a sentence', () => {
  for (const answer of ['', 'I cannot help with that.', '{"tags": ["a"]}', '{"caption": "x"}', '{"caption": "x", "quality": {"score": "high"}}']) {
    const record = parseJudgeAnswer(answer, 'm', 5)
    assert(record.state === 'failed' && record.error.endsWith('.'), `${answer}: ${JSON.stringify(record)}`)
  }
})

test('the judge is unavailable, with a sentence, without a setting, with its provider off or without its key', async () => {
  let asked = 0
  const ask = async () => { asked++; return '{}' }
  for (const case_ of [deps({ judge: null, ask }), deps({ enabled: false, ask }), deps({ credential: async () => ({ ok: false, error: 'Local Server needs an API key.' }), ask })]) {
    const record = await judgePicture(png(8, 8), { workspaceId: 'w' }, case_)
    assert(record.state === 'unavailable' && record.reason.length > 10, JSON.stringify(record))
  }
  assert(asked === 0, 'nothing is asked when the judge is unavailable')
})

test('the judge asks the chosen model with the doc\'s words, the picture, the policy\'s reasoning and thinking cap', async () => {
  let sent: Parameters<JudgeDeps['ask']>[0] | null = null
  const record = await judgePicture(png(16, 8), { workspaceId: 'w1' }, deps({ ask: async (input) => { sent = input; return `Here: ${JSON.stringify(READY)}` } }))
  assert(record.state === 'ready' && record.model === 'custom-local / vision-model' && record.at === 1000, JSON.stringify(record))
  assert(sent !== null)
  const ask = sent as Parameters<JudgeDeps['ask']>[0]
  assert(ask.workspaceId === 'w1' && ask.provider === 'custom-local' && ask.model === 'vision-model')
  assert(ask.system.includes('JSON object') && ask.prompt.includes('16×8'), ask.prompt)
  assert(ask.reasoning === TEST_POLICIES.judge.reasoning && ask.thinkingTokens === TEST_POLICIES.judge.thinkingTokens)
  assert(ask.images?.length === 1 && ask.images[0].mimeType === 'image/png')
})

test('a picture for a model is shrunk past the policy edge; a small one, or one that is not a PNG, goes as it is', () => {
  const limits = TEST_POLICIES.agents.modelPictures
  const small = pictureForModel(png(64, 32), limits)
  assert(small.mimeType === 'image/png')
  const big = pictureForModel(png(3000, 40), limits)
  assert(big.mimeType === 'image/jpeg' && big.data.length > 0)
  const jpeg = pictureForModel(new Uint8Array([255, 216, 255, 0]), limits, 'image/jpeg')
  assert(jpeg.mimeType === 'image/jpeg' && jpeg.data === '/9j/AA==')
})

test('the judge gives up with a failed record at the policy timeout, but a stop from the caller is thrown', async () => {
  const hang: JudgeDeps['ask'] = (_input, signal) => new Promise((_, reject) => signal?.addEventListener('abort', () => reject(signal.reason)))
  const timed = await judgePicture(png(8, 8), { workspaceId: 'w' }, deps({ ask: hang, policies: { judgeTimeoutMs: 30 } }))
  assert(timed.state === 'failed' && timed.error.includes('did not answer'), JSON.stringify(timed))
  const controller = new AbortController()
  const pending = judgePicture(png(8, 8), { workspaceId: 'w', signal: controller.signal }, deps({ ask: hang }))
  controller.abort(new Error('stopped'))
  let thrown = false
  try { await pending } catch { thrown = true }
  assert(thrown, 'a caller\'s stop is not a failed picture')
  const broken = await judgePicture(png(8, 8), { workspaceId: 'w' }, deps({ ask: async () => { throw new Error('Conductor is not reachable.') } }))
  assert(broken.state === 'failed' && broken.error === 'Conductor is not reachable.')
})
