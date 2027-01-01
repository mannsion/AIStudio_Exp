import { test } from 'bun:test'
import { decodeTrace, f32ToF16 } from '../../src/plugins/model-studio/domain/trace.ts'
import { pickCoverage, rankWhole } from '../../src/plugins/model-studio/domain/attribution.ts'
import { asksToStop, keepBest, phaseOf } from '../../src/plugins/model-studio/domain/explore.ts'
import type { ExploreBest, TraceHeader } from '../../src/plugins/model-studio/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** 1 LoRA, 1 module of rank 3, 1 bucket, 1 whole-image feature with an empty mask (inside 0), everything outside. Component 1 pushes most, 2 is silent. */
function wholeTrace(insideValues: number[], outsideValues: number[]) {
  const header: TraceHeader = {
    version: 1, steps: 2, buckets: [0], grid: [1, 1], features: ['f'],
    arrays: [
      { name: 'inside', dtype: 'f16', shape: [1, 1, 3, 1, 1], offset: 0 },
      { name: 'outside', dtype: 'f16', shape: [1, 1, 3, 1], offset: 6 },
    ],
    loras: [{ sha256: 'aa', name: 'A', strength: 1, modules: [{ name: 'attn.to_q', block: 5, rank: 3 }] }],
  }
  const bytes = new Uint8Array(12)
  const view = new DataView(bytes.buffer)
  const write = (offset: number, values: number[]) => values.forEach((value, i) => view.setUint16(offset + i * 2, f32ToF16(value), true))
  write(0, insideValues); write(6, outsideValues)
  return decodeTrace(header, bytes)
}

test('rankWhole sums outside and inside push per component, best first, with shares', () => {
  const ranked = rankWhole(wholeTrace([1, 1, 0], [0.5, 1, 0]))
  assert(ranked.length === 2, 'the silent component is left out')
  assert(ranked[0].ref.k === 1 && ranked[1].ref.k === 0)
  assert(Math.abs(ranked[0].push - 2) < 1e-3 && Math.abs(ranked[1].push - 1.5) < 1e-3)
  assert(Math.abs(ranked.reduce((sum, item) => sum + item.share, 0) - 1) < 1e-9)
  assert(ranked[0].ref.sha256 === 'aa' && ranked[0].ref.block === 5 && ranked[0].ref.module === 'attn.to_q')
})

test('a trace with an empty feature mask ranks by its outside push alone', () => {
  const ranked = rankWhole(wholeTrace([0, 0, 0], [0.25, 1, 0.5]))
  assert(ranked.map((item) => item.ref.k).join() === '1,2,0')
})

test('pickCoverage takes components until their shares reach the coverage, within the cap', () => {
  const ranked = rankWhole(wholeTrace([0, 0, 0], [0.5, 1, 0.5]))
  assert(pickCoverage(ranked, 0.4, 10).length === 1)
  assert(pickCoverage(ranked, 0.9, 10).length === 3)
  assert(pickCoverage(ranked, 1, 2).length === 2)
  assert(pickCoverage([], 0.9, 10).length === 0)
})

test('phaseOf reads the search phase from the trial shape', () => {
  const strengths = [0.5, 0.8, 1.1]
  assert(phaseOf({ rack: [] }, strengths) === 'solo')
  assert(phaseOf({ rack: [{ strength: 0.5 }] } as never, strengths) === 'solo')
  assert(phaseOf({ rack: [{ strength: 1.1 }] } as never, strengths) === 'strengths')
  assert(phaseOf({ rack: [{ strength: 0.8 }, { strength: 0.8 }] } as never, strengths) === 'pairs')
  assert(phaseOf({ rack: [{ strength: 0.7 }] } as never, strengths) === 'climb')
  assert(phaseOf({ rack: [{ strength: 0.5 }, { strength: 0.5 }, { strength: 0.5 }] } as never, strengths) === 'climb')
})

test('keepBest keeps the best render and only a strictly better one replaces it', () => {
  const make = (score: number): ExploreBest => ({ render: `r${score}`, score, trial: 't', rack: [], seed: 1, at: 0 })
  assert(keepBest(null, null).best === null && !keepBest(null, null).isNew)
  assert(keepBest(undefined, make(5)).isNew && keepBest(undefined, make(5)).best!.render === 'r5')
  assert(!keepBest(make(7), make(7)).isNew && keepBest(make(7), make(6)).best!.render === 'r7')
  assert(keepBest(make(7), make(8)).isNew && keepBest(make(7), make(8)).best!.render === 'r8')
  assert(keepBest(make(7), null).best!.render === 'r7')
})

test('a mining run is stopped early only when the request asks for it', () => {
  assert(!asksToStop('Mine the rack’s LoRAs for the concept: render and judge each, keep the best, then forge the best rack into a new LoRA'))
  assert(asksToStop('mine these and stop after ten trials') && asksToStop("that's enough, end the search") && asksToStop('Stop now'))
  assert(!asksToStop("don't stop until every LoRA is tried") && !asksToStop('never stop early'))
})
