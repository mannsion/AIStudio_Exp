import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import type { Family } from '../../core/src/types.ts'
import { buildFamilyLineage } from '../src/lib/family-lineage.ts'

const families: Family[] = [
  { id: 'sdxl', label: 'SDXL', modality: 'image', aliases: {} },
  { id: 'illustrious', label: 'Illustrious XL', parent: 'sdxl', modality: 'image', aliases: {} },
  { id: 'noobai', label: 'NoobAI', parent: 'illustrious', modality: 'image', aliases: {} },
]

test('buildFamilyLineage walks parent to root, root-first', () => {
  assertEquals(buildFamilyLineage('noobai', families), [
    { id: 'sdxl', label: 'SDXL' },
    { id: 'illustrious', label: 'Illustrious XL' },
    { id: 'noobai', label: 'NoobAI' },
  ])
})

test('buildFamilyLineage on a root family is just itself', () => {
  assertEquals(buildFamilyLineage('sdxl', families), [{ id: 'sdxl', label: 'SDXL' }])
})

test('buildFamilyLineage on an unknown id returns an empty chain', () => {
  assertEquals(buildFamilyLineage('unknown-family', families), [])
})

test('buildFamilyLineage tolerates a cyclic parent chain instead of looping forever', () => {
  const cyclic: Family[] = [
    { id: 'a', label: 'A', parent: 'b', modality: 'image', aliases: {} },
    { id: 'b', label: 'B', parent: 'a', modality: 'image', aliases: {} },
  ]
  const result = buildFamilyLineage('a', cyclic)
  assertEquals(result.length, 2)
})
