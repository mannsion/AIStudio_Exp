import { test } from 'bun:test'
import { cursorTarget, firstImageOfRow, gridFit, pagesFor, rowOfImage, thumbnailEdge } from '../../src/lib/gallery/window.ts'

/** A gallery window's arithmetic (image-grid.tsx): columns, pages in view, the cursor's keys, thumbnail sizes. */

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('a row is filled with the same gap between its tiles and at both ends, the tiles near the size asked', () => {
  // 3 tiles of 200 and 4 gaps of 8 fill 632 px exactly
  const exact = gridFit(632, 200)
  assert(exact.columns === 3 && exact.edge === 200, JSON.stringify(exact))
  // a little wider: the same 3 tiles grow; much wider: a 4th comes in and they shrink, never leaving a gutter
  assert(gridFit(700, 200).columns === 3 && gridFit(700, 200).edge === 222, JSON.stringify(gridFit(700, 200)))
  assert(gridFit(800, 200).columns === 4 && gridFit(800, 200).edge === 190, JSON.stringify(gridFit(800, 200)))
  assert(gridFit(50, 200).columns === 1 && gridFit(50, 200).edge === 34, 'never none')
})

test('the pages a view needs: those holding its images, never past the list', () => {
  assert(pagesFor(0, 47, 48, 1000).join() === '0')
  assert(pagesFor(40, 100, 48, 1000).join() === '0,1,2')
  assert(pagesFor(90, 200, 48, 100).join() === '1,2' && pagesFor(100, 200, 48, 100).length === 0, 'clamped to the last image')
  assert(pagesFor(-5, 3, 48, 0).length === 0, 'an empty list needs none')
})

test('rows count the lead cell before the images', () => {
  assert(rowOfImage(0, 1, 4) === 0 && rowOfImage(3, 1, 4) === 1 && rowOfImage(3, 0, 4) === 0)
  assert(firstImageOfRow(0, 1, 4) === 0 && firstImageOfRow(1, 1, 4) === 3 && firstImageOfRow(2, 0, 4) === 8)
})

test('the cursor keys: one image, one row, a view, the ends; a shorter last row takes its last image', () => {
  // 10 images, 4 a row: rows 0–3, 4–7, 8–9
  assert(cursorTarget('ArrowRight', 3, 10, 4, 2) === 4 && cursorTarget('ArrowLeft', 0, 10, 4, 2) === null)
  assert(cursorTarget('ArrowDown', 1, 10, 4, 2) === 5 && cursorTarget('ArrowUp', 1, 10, 4, 2) === null)
  assert(cursorTarget('ArrowDown', 6, 10, 4, 2) === 9, 'onto the shorter last row')
  assert(cursorTarget('ArrowDown', 9, 10, 4, 2) === null, 'nowhere below the last row')
  assert(cursorTarget('PageDown', 1, 10, 4, 2) === 9 && cursorTarget('PageUp', 9, 10, 4, 2) === 1, 'a view of rows, clamped to the ends')
  assert(cursorTarget('Home', 7, 10, 4, 2) === 0 && cursorTarget('End', 0, 10, 4, 2) === 9 && cursorTarget('x', 0, 10, 4, 2) === null)
})

test('a thumbnail is the smallest size covering the tile at the screen\'s pixel ratio', () => {
  assert(thumbnailEdge(200, 1, [256, 512, 768]) === 256 && thumbnailEdge(200, 2, [256, 512, 768]) === 512 && thumbnailEdge(300, 3, [256, 512, 768]) === 768)
})
