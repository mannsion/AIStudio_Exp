/**
 * Asking a judge: every caller asks in System One's question vocabulary and gets System One answers back, whatever the judge's
 * wire shape (`runtimeApi`). A question of a type the judge does not answer is refused before anything is sent.
 */
import type { DecisionProviderDefinition } from '../../lib/providers/types'
import { askDecisions } from './decisions'
import { askSystemOne, type AskSystemOneInput, type AskSystemOneResult } from './systemone'

export type AskJudgeInput = Omit<AskSystemOneInput, 'provider'> & {
  judge: Pick<DecisionProviderDefinition, 'id' | 'label' | 'runtimeApi' | 'primitives'>
}

export function askJudge({ judge, ...input }: AskJudgeInput): Promise<AskSystemOneResult> {
  const unsupported = Object.entries(input.questions).filter(([, question]) => !judge.primitives.includes(question.type))
  if (unsupported.length) {
    const types = [...new Set(unsupported.map(([, question]) => question.type))].join(', ')
    return Promise.resolve({ ok: false, error: `${judge.label} does not answer ${types} questions (${unsupported.slice(0, 3).map(([id]) => id).join(', ')}).` })
  }
  const ask = judge.runtimeApi === 'openai-decisions' ? askDecisions : askSystemOne
  return ask({ ...input, provider: judge.id })
}
