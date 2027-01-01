import { test } from 'bun:test'
import { createEditValidation, createDetailValidation } from '../../src/plugins/image-edit/contracts/validation.ts'
import { defaultLabel } from '../../src/plugins/image-edit/domain/detail.ts'
import { TEST_POLICIES } from '../support/settings.ts'
import * as v from 'valibot'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('image-edit contracts accept kandinsky upscaler and detail decompose requests', () => {
  const edit = createEditValidation(TEST_POLICIES)
  const detail = createDetailValidation(TEST_POLICIES)

  const enhanceEdit = v.parse(edit.requestSchema, { operation: 'enhance', size: '2x', fit: 'contain', strength: 0.5, upscaler: 'kandinsky' })
  assert(enhanceEdit.operation === 'enhance' && enhanceEdit.upscaler === 'kandinsky')

  const enhanceDetail = v.parse(detail.requestSchema, { operation: 'enhance', size: '2x', strength: 0.75, upscaler: 'kandinsky' })
  assert(enhanceDetail.operation === 'enhance' && enhanceDetail.upscaler === 'kandinsky')

  const decompose = v.parse(detail.requestSchema, { operation: 'decompose', layers: 4, prompt: 'foreground and background' })
  assert(decompose.operation === 'decompose' && decompose.layers === 4)
  assert(defaultLabel(decompose) === 'Split into 4 RGBA layers')
})
