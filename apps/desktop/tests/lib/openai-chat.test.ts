import { test } from 'bun:test'
import { assertEquals } from '../support/assert.ts'
import {
  concurrencyOf,
  contextWindowOf,
  describeModel,
  findListedModel,
  formatContextLength,
  imageInputOf,
  llamaSwapMetaOf,
  maxOutputOf,
  reasoningInfoOf,
  toolsSupportOf,
  type OpenAIChatModel,
} from '../../src/lib/openai-chat.ts'

test('llm-gate / llama-swap metadata: context, max output, vision, tools, reasoning, aliases, and group', () => {
  const model: OpenAIChatModel = {
    id: 'deepseek-v4.1-flash-1214-unc',
    context_length: 1048576,
    max_tokens: 32768,
    capabilities: { vision: true, tools: true, reasoning: true, reasoning_efforts: ['low', 'medium', 'high'] },
    meta: {
      n_ctx_train: 131072,
      llamaswap: {
        name: 'DeepSeek V4.1 Flash',
        aliases: ['ds', 'fast'],
        group: 'primary-gpu',
      },
    },
  }

  assertEquals(contextWindowOf(model), 1048576)
  assertEquals(maxOutputOf(model), 32768)
  assertEquals(imageInputOf(model), true)
  assertEquals(toolsSupportOf(model), true)
  assertEquals(reasoningInfoOf(model), { thinks: true, efforts: ['low', 'medium', 'high'] })
  assertEquals(llamaSwapMetaOf(model), {
    name: 'DeepSeek V4.1 Flash',
    aliases: ['ds', 'fast'],
    group: 'primary-gpu',
  })
  assertEquals(formatContextLength(1048576), '1M')
  assertEquals(formatContextLength(131072), '131k')
  assertEquals(formatContextLength(512), '512')
  assertEquals(
    describeModel(model),
    'DeepSeek V4.1 Flash · 1M context · vision · reasoning · group: primary-gpu · aliases: ds, fast',
  )
})

test('fallback metadata aliases: array capabilities/modalities, llamaswap overrides, and negative flags', () => {
  const arrayCaps: OpenAIChatModel = {
    id: 'vision-chat',
    meta: { n_ctx: 262144, llamaswap: { max_output_tokens: 16384 } },
    modalities: ['text', 'image'],
    capabilities: ['tools', 'reasoning'],
  }
  assertEquals(contextWindowOf(arrayCaps), 262144)
  assertEquals(maxOutputOf(arrayCaps), 16384)
  assertEquals(imageInputOf(arrayCaps), true)
  assertEquals(toolsSupportOf(arrayCaps), true)
  assertEquals(reasoningInfoOf(arrayCaps), { thinks: true })

  const textOnly: OpenAIChatModel = {
    id: 'plain-text',
    meta: { llamaswap: { context_length: 65536, vision: false, tools: false, reasoning: false } },
  }
  assertEquals(contextWindowOf(textOnly), 65536)
  assertEquals(imageInputOf(textOnly), false)
  assertEquals(toolsSupportOf(textOnly), false)
  assertEquals(reasoningInfoOf(textOnly), { thinks: false })
  assertEquals(describeModel(textOnly), '66k context · no tool calling')

  assertEquals(contextWindowOf({ id: 'bare', meta: { n_ctx_train: 32768 } }), 32768)
  assertEquals(contextWindowOf({ id: 'bare-max', max_context_length: 131072 }), 131072)
  assertEquals(toolsSupportOf({ id: 'bare-tools', supports_tools: true }), true)
  assertEquals(imageInputOf({ id: 'bare-vision', meta: { vision: true } }), true)
})

test('per-model concurrency metadata, llama-swap aliases, and architecture/supported_parameters parsing', () => {
  assertEquals(concurrencyOf({ id: 'a', meta: { llamaswap: { concurrencyLimit: 3 } } }), 3)
  assertEquals(concurrencyOf({ id: 'b', meta: { llamaswap: { slots: 2 } } }), 2)
  assertEquals(concurrencyOf({ id: 'c', meta: { llamaswap: { parallel: false } } }), 1)
  assertEquals(concurrencyOf({ id: 'd', meta: { max_concurrent_requests: 4 } }), 4)
  assertEquals(concurrencyOf({ id: 'e', limits: { concurrency: 5 } }), 5)
  assertEquals(concurrencyOf({ id: 'f', capabilities: { max_parallel: 6 } }), 6)
  assertEquals(concurrencyOf({ id: 'g', n_parallel: 2 }), 2)
  assertEquals(concurrencyOf({ id: 'h', meta: { llamaswap: { concurrencyLimit: 0 } } }), undefined)
  assertEquals(concurrencyOf({ id: 'i' }), undefined)

  const rich: OpenAIChatModel = {
    id: 'qwen-vl-next',
    meta: {
      llamaswap: {
        name: 'Qwen VL Next',
        aliases: ['qvl', 'vision'],
        concurrencyLimit: 1,
        architecture: { modality: 'text+image->text', input_modalities: ['text', 'image'] },
        supported_parameters: ['tools', 'reasoning'],
      },
    },
  }
  assertEquals(imageInputOf(rich), true)
  assertEquals(toolsSupportOf(rich), true)
  assertEquals(reasoningInfoOf(rich), { thinks: true })
  assertEquals(describeModel(rich), 'Qwen VL Next · 1 at a time · vision · reasoning · aliases: qvl, vision')

  const multiSlot: OpenAIChatModel = {
    id: 'fast-coder',
    context_length: 131072,
    meta: { llamaswap: { concurrencyLimit: 4 } },
  }
  assertEquals(describeModel(multiSlot), '131k context · 4 concurrent')

  const list = [rich, multiSlot, { id: 'plain-alias', aliases: ['pa'] }]
  assertEquals(findListedModel(list, 'qwen-vl-next')?.id, 'qwen-vl-next')
  assertEquals(findListedModel(list, 'qvl')?.id, 'qwen-vl-next')
  assertEquals(findListedModel(list, 'pa')?.id, 'plain-alias')
  assertEquals(findListedModel(list, 'missing'), undefined)
})
