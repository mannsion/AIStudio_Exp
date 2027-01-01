/**
 * Testing a judge's connection: one real question, asked the way the engine will ask it, so a green tick means the key, the
 * address and the model all work and not merely that something answered.
 *
 * It goes through the shared judge client (`askJudge`, in the judge's own wire shape) and Conductor's relay, so a judge that passes here is reachable by exactly the code the gates use.
 */

import { readCatalog } from '~/server/catalog/store'
import { readSecret } from '~/lib/secrets-store'
import { readSettings } from '~/server/settings-store'
import { askJudge } from './ask'

export type JudgeTestResult = { ok: true; model: string; ms: number } | { ok: false; error: string }

/** How long a test waits before it gives up: long enough for a cold start, short enough that the button is not a hang. */
const TEST_TIMEOUT_MS = 20_000

/**
 * Asks the judge one trivial question with a known answer. A model that is working says yes with high confidence; anything else
 * is reported as it came back, because the message is the whole point of a test button.
 */
export async function testJudgeConnection(judgeId: string): Promise<JudgeTestResult> {
  const [catalog, settings] = await Promise.all([readCatalog(), readSettings()])
  const definition = (catalog.decisionProviders ?? []).find((judge) => judge.id === judgeId)
  if (!definition) return { ok: false, error: 'There is no such judge.' }
  const entry = settings.judges?.[judgeId]
  if (!entry?.enabled) return { ok: false, error: `Turn ${definition.label} on and save before testing it.` }

  if (!(entry.baseUrl || definition.defaultBaseUrl).trim()) return { ok: false, error: 'Give it an address first.' }
  const key = (await readSecret(definition.secretId)) ?? null
  if (!key && definition.apiKey !== 'optional') return { ok: false, error: `${definition.label} needs an API key.` }

  const model = entry.model || definition.fallbackModelIds[0] || ''
  if (!model) return { ok: false, error: 'Name the model to ask.' }

  const started = Date.now()
  const answered = await askJudge({
    judge: definition, model, timeoutMs: TEST_TIMEOUT_MS, label: `Testing ${definition.label}`,
    // a statement that is plainly true: a working judge answers near 1, so a confident "no" means the model is not judging
    state: 'A woman stands in heavy rain. She is holding an open umbrella above her head.',
    questions: {
      umbrella: {
        type: 'noul',
        instructions: 'Is the woman holding an open umbrella?',
        criteria: { true: 'An umbrella is open and held up', false: 'No umbrella, or it is folded or down' },
      },
    },
  })
  if (!answered.ok) return { ok: false, error: answered.error }

  const answer = answered.answers.umbrella
  if (!answer || answer.type !== 'noul') return { ok: false, error: 'It answered, but not with the yes/no value the engine reads.' }
  if (answer.noul < 0.5) return { ok: false, error: `It answered, but got a plain question wrong (${Math.round(answer.noul * 100)}% yes for something plainly true). Check the model id.` }
  return { ok: true, model: answered.model, ms: Date.now() - started }
}
